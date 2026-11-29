"""Reconstruct two demonstrated dances and score their observed next-token targets on CPU."""
import ast
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from easydict import EasyDict
import numpy as np
from scipy.signal import correlate
from scipy.spatial.transform import Rotation
import soundfile as sf
import torch
import torch.nn.functional as F

from scripts import smoke_infer as smoke
from scripts.beat_metrics import exported_positions
from scripts.midpoint_actor_critic import conditions
from scripts.render_midpoint_beat_clips import render_panel
from scripts.preflight_smoke_inputs import sha256_file

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/bc_exploration'
REPORT = ROOT / 'reports/bc_exploration'
OUTPUT = ROOT / 'runs/bc_exploration'
CFG = json.loads((ROOT / 'configs/smoke_batch01.json').read_text())


def waveform(path):
    decoded = subprocess.check_output(['ffmpeg', '-loglevel', 'error', '-i', str(path),
                                       '-vn', '-ac', '1', '-ar', '8000', '-f', 'f32le', '-'])
    return np.frombuffer(decoded, dtype='<f4').astype(float)


def camera_alignment(video, song, starts=(0.25, 1.5, 3.0, 5.0), verify_origin=True):
    """Match individual AAC excerpts against all positions in the original WAV."""
    recording, reference = waveform(video), waveform(song)
    sums = np.r_[0., np.cumsum(reference)]
    squares = np.r_[0., np.cumsum(reference ** 2)]
    # Subtracting cumulative sums loses precision near the silent tail of a full song.
    # Scale the roundoff bound with the length and energy of the input.
    noise_floor = 8 * len(reference) * np.finfo(float).eps * squares[-1]
    rows = []
    for start in starts:
        begin = round(start * 8000)
        query = recording[begin:begin + 12000].copy()
        query -= query.mean()
        length = len(query)
        energy = squares[length:] - squares[:-length] - (sums[length:] - sums[:-length])**2 / length
        usable = energy > noise_floor
        query_norm = np.linalg.norm(query)
        if length != 12000 or query_norm**2 <= noise_floor or not usable.any():
            raise ValueError('Too little audio signal for waveform alignment')
        scores = np.full(energy.shape, -np.inf)
        scores[usable] = correlate(reference, query, mode='valid')[usable] / (
            np.sqrt(energy[usable]) * query_norm)
        if np.abs(scores[usable]).max() > 1.00001:
            raise ValueError('Waveform correlation exceeds its mathematical bound')
        peak = int(np.argmax(scores))
        rows.append(dict(start_s=start, offset_samples_at_8khz=peak-begin, correlation=float(scores[peak]),
                         zero_offset_correlation=float(scores[begin]) if begin < len(scores) and usable[begin] else None))
    if verify_origin and any(r['correlation'] < .95 or abs(r['offset_samples_at_8khz']) > 66 for r in rows):
        raise ValueError(f'Frame-zero audio alignment failed: {rows}')
    return rows


def finedance_positions(path):
    """Retarget shared body rotations to the public EDGE SMPL-24 template (Y up)."""
    assignments = {n.targets[0].id: n.value for n in ast.parse((DATA/'edge_vis.py').read_text()).body
                   if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
    parents = ast.literal_eval(assignments['smpl_parents'])
    offsets = np.asarray(ast.literal_eval(assignments['smpl_offsets']))
    with np.load(path, allow_pickle=False) as d:
        assert int(d['mocap_framerate']) == 30 and str(d['smpl_type']) == 'smplh'
        root = d['trans'].copy()
        rotations = d['poses'].reshape(len(root), 52, 3)[:, :22]
    matrices = Rotation.from_rotvec(rotations.reshape(-1, 3)).as_matrix().reshape(-1, 22, 3, 3)
    points = np.zeros((len(root), 24, 3))
    points[:, 0] = root
    for j, parent in enumerate(parents[1:], 1):
        points[:, j] = points[:, parent] + matrices[:, parent] @ offsets[j]
        if j < 22:
            matrices[:, j] = matrices[:, parent] @ matrices[:, j]
    # Interpolate Cartesian midpoints only between observed frames. Drop the unsupported last half-frame.
    output = np.empty((2 * len(root) - 1, 24, 3), dtype=np.float32)
    output[::2] = points
    output[1::2] = (points[:-1] + points[1:]) / 2
    np.testing.assert_allclose(output[::2], points, atol=1e-6)
    if np.median(output[:, 15, 1] - output[:, 7, 1]) < 1.0:
        raise ValueError('Head/ankle vertical axis or scale inconsistent with a standing dancer')
    return output


def load_model(models, name, section, config_key):
    info = CFG[config_key]
    path = ROOT / info['path']
    smoke.require_hash(path, info['sha256'])
    checkpoint = smoke.torch_load(path)
    model = getattr(models, name)(EasyDict(checkpoint['config'][section])).eval()
    state, _ = smoke.strip_module_prefix(checkpoint['model'])
    model.load_state_dict(state, strict=True)
    return model


def teacher_forcing(policy, tokens, music):
    stride, padding = policy.music_sample_size, policy.padding_size
    # Same left/right musical context and initial-code offset as the released sampler.
    cond = np.pad(music[:, :55], ((padding*stride, padding*stride), (0, 0)))[stride:]
    cond = torch.from_numpy(cond).unsqueeze(0).float()
    samples = torch.from_numpy(tokens).long()
    nll, correct = [], []
    for k, (left, span) in enumerate(conditions(policy.get_block_size()-1, len(tokens)*stride, stride, padding)):
        prefix = samples[None, left:k+1]
        window = cond[:, span]
        assert window.shape[1] == (prefix.shape[1]+2*padding)*stride
        logits, _ = policy((prefix[..., 0], prefix[..., 1]), window)
        pair = torch.stack([head[0, -1] for head in logits])
        target = samples[k+1]
        losses = F.cross_entropy(pair, target, reduction='none')
        np.testing.assert_allclose(losses.numpy(), -pair.log_softmax(-1)[torch.arange(2), target].numpy(), atol=1e-5)

        if k in (0, policy.get_block_size()-1, len(tokens)-2):
            # The released supervised forward averages over every target in its context.
            # Independently pair the original token stream one step forward across that context.
            shifted = samples[None, left+1:k+2]
            targets = tuple(shifted[..., branch].contiguous() for branch in (0, 1))
            _, released_loss = policy((prefix[...,0], prefix[...,1]), window, targets)
            explicit_loss = sum(F.cross_entropy(head[0], labels[0]) for head, labels in zip(logits, targets))
            torch.testing.assert_close(released_loss, explicit_loss)
        nll.append(losses.numpy())
        correct.append(pair.argmax(-1).eq(target).numpy())
    return dict(target_pairs=len(nll), mean_nll_upper_lower=np.mean(nll, axis=0).tolist(),
                top1_upper_lower=np.mean(correct, axis=0).tolist(), first_prefix=tokens[0].tolist(),
                first_target=tokens[1].tolist(), last_target=tokens[-1].tolist())


def examine(name, xyz, music, audio, decoder, policy):
    frames = len(xyz)
    if not (np.isfinite(xyz).all() and np.isfinite(music).all() and len(music) >= frames
            and sf.info(audio).duration + 1e-6 >= frames/60):
        raise ValueError('Unusable audio/motion overlap')
    pose = xyz - xyz[:, :1]
    pose[:, 0] = xyz[:, 0]
    pose = np.pad(pose, ((0, 8-frames%8), (0, 0), (0, 0)), mode='edge')
    zs = decoder.encode(torch.from_numpy(pose.reshape(1, -1, 72)).float())
    raw = decoder.decode(zs)[0, :frames].numpy()
    codes = np.stack([z[0][0].numpy() for z in zs], axis=1)
    if name == 'mHO5':
        with np.load(ROOT/'data/batch01/reward_audit/inputs.npz') as old:
            np.testing.assert_array_equal(codes, np.stack([old['real_upper'], old['real_lower']], axis=1))
    valid = codes[:frames//8]
    predicted = exported_positions(raw)
    reference = xyz - xyz[0, 0]
    delta = predicted - reference
    world = np.linalg.norm(delta, axis=-1)
    local = np.linalg.norm(delta - delta[:, :1], axis=-1)
    source_raw = xyz - xyz[:, :1]
    source_raw[:-1, 0] = np.diff(xyz[:, 0], axis=0)
    np.testing.assert_allclose(exported_positions(source_raw), reference, atol=2e-5)
    render_panel([source_raw, raw], ['Demonstration', 'VQ reconstruction'], audio, 0, OUTPUT/f'{name}.mp4')
    np.savez_compressed(OUTPUT/f'{name}.npz', valid_codes=valid, source=reference, reconstruction=predicted)
    return dict(frames=frames, seconds=frames/60, complete_tokens=len(valid),
                bc=teacher_forcing(policy, valid, music), root_mean_m=float(world[:, 0].mean()),
                root_final_m=float(world[-1, 0]), global_mpjpe_m=float(world.mean()),
                pelvis_relative_mpjpe_m=float(local.mean()),
                relative_wrists_m=float(local[:, [20,21]].mean()), relative_ankles_m=float(local[:, [7,8]].mean()))


def plot_errors():
    import matplotlib.pyplot as plt

    fig,axes=plt.subplots(1,2,figsize=(8,3.2),sharey=True,layout='constrained')
    for ax,name,title in zip(axes,['mHO5','FineDance_001'],['AIST++ · House','FineDance · Street Jazz']):
        with np.load(ROOT/'runs/bc_exploration'/f'{name}.npz') as pair:
            d=pair['reconstruction']-pair['source']
        t=np.arange(len(d))/60
        ax.plot(t,100*np.linalg.norm(d[:,0],axis=1),color='#344c93',label='Pelvis displacement error')
        ax.plot(t,100*np.linalg.norm(d-d[:,:1],axis=2).mean(1),color='#bf5c23',label='Pelvis-relative joint error')
        ax.set(title=title,xlabel='Time (s)',xlim=(0,t[-1]))
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Position error (cm)')
    axes[1].legend(frameon=False,fontsize=8)
    fig.savefig(ROOT/'reports/bc_exploration/reconstruction_error.png',dpi=150)


@torch.inference_mode()
def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    sources = {name:sha256_file(DATA/name) for name in
               ['001_slice_0.npz','001_slice_0.wav','edge_vis.py','gHO_sBM_c02_d20_mHO5_ch01.mp4']}
    if sources['001_slice_0.npz'] != '9fee8d87f61b3a78f4418a5b544e083f458e62132f96eea051b39c4a9a70c72f' or sources['001_slice_0.wav'] != '573b896b27f7f0e920c8edc2e680e0b1bc637d24cbd95bac080cebf02cd8e7b3':
        raise ValueError('FineDance sample differs from the selected release')
    torch.set_num_threads(3)
    smoke.use_cpu_placeholders()
    with TemporaryDirectory() as tmp:
        models = smoke.import_models(Path(tmp), ROOT/'third_party/Bailando')
        decoder = load_model(models, 'SepVQVAER', 'structure', 'position_decoder')
        policy = load_model(models, 'CrossCondGPT2MW', 'structure_generate', 'policy')
        original = json.loads((ROOT/CFG['motion_record']).read_text())
        song = ROOT/CFG['audio']
        result = dict(input_sha256=sources, camera_matches=camera_alignment(DATA/'gHO_sBM_c02_d20_mHO5_ch01.mp4', song))
        result['mHO5'] = examine('mHO5', np.asarray(original['dance_array'], np.float32).reshape(-1,24,3),
                                 np.asarray(original['music_array'], np.float32), song, decoder, policy)
        result['FineDance_001'] = examine('FineDance_001', finedance_positions(DATA/'001_slice_0.npz'),
                                          np.load(DATA/'001_features.npy'), DATA/'001_slice_0.wav', decoder, policy)
    plot_errors()
    (REPORT/'reconstruction.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
