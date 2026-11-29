"""One paired, disposable bin-RL / bin-RL+BC update on a reserved adaptation record."""
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
import yaml

from scripts import benchmark_cycle_gpu as runtime
from scripts import smoke_infer as smoke
from scripts.beat_metrics import score_motion
from scripts.midpoint_actor_critic import collect, conditions, update
from scripts.run_midpoint_beats_gpu import check_optimizers, save_json

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT/'reports/bc_exploration'
TARGETS = 256
BC_WEIGHT = 0.01


def load_local_models(work):
    cfg = json.loads((ROOT/'configs/smoke_batch01.json').read_text())
    for key, folder in [('position_decoder', 'decoder'), ('policy', 'policy')]:
        source = ROOT/cfg[key]['path']
        dest = work/'assets'/folder/source.name
        dest.parent.mkdir(parents=True)
        dest.symlink_to(source)
    config = yaml.safe_load((runtime.SOURCE/'configs/actor_critic_music_trans_400.yaml').read_text())
    # The project CPU shim redirects upstream unconditional CUDA allocations to CPU.
    smoke.use_cpu_placeholders()
    policy, decoder, _, hashes = runtime.load_models(work, work/'assets', config)
    return policy, decoder, hashes


def demonstration_batches(policy, music, codes, indices, microbatch=4):
    """Group exact-length next-token contexts so batches need no attention mask."""
    stride, padding = policy.music_sample_size, policy.padding_size
    cond = music[stride:]
    windows = list(conditions(policy.get_block_size()-1, len(codes)*stride, stride, padding))
    grouped = defaultdict(list)
    for idx in indices:
        left, span = windows[idx-1]
        grouped[idx-left].append((left, idx, span))
    for members in grouped.values():
        for start in range(0, len(members), microbatch):
            rows = members[start:start+microbatch]
            with torch.no_grad():
                prefix = torch.stack([codes[left:idx] for left, idx, _ in rows])
                audio = torch.stack([cond[span] for _, _, span in rows])
                targets = torch.stack([codes[idx] for _, idx, _ in rows])
                state = policy.gpt_base(prefix[..., 0], prefix[..., 1], policy.music_trans(audio))
            yield state, targets


@torch.no_grad()
def adaptation_inputs(policy, decoder):
    manifest = json.loads((REPORTS/'adaptation_record.json').read_text())
    record = manifest['record']
    split = json.loads((ROOT/'configs/bc_exploration_split.json').read_text())['records_by_song']
    song = record.split('_')[4]
    if record not in split['adaptation'][song] or any(song in split[k] for k in ('validation','reserved_test')):
        raise ValueError('Expected an adaptation-only recording')
    path = ROOT/'data/bc_exploration'/f'{record}.json'
    smoke.require_hash(path, manifest['sha256'])
    data = json.loads(path.read_text())
    xyz = np.asarray(data['dance_array'], np.float32).reshape(-1,24,3)
    native = np.asarray(data['music_array'], np.float32)[:, :55]
    stride = policy.music_sample_size
    pose = xyz - xyz[:, :1]
    pose[:, 0] = xyz[:, 0]
    pose = np.pad(pose, ((0, stride-len(xyz)%stride), (0,0), (0,0)), mode='edge')
    encoded = decoder.encode(torch.from_numpy(pose.reshape(1,-1,72)))
    codes = torch.stack([branch[0][0] for branch in encoded], dim=-1)[:len(xyz)//stride]
    pad = policy.padding_size*stride
    music = np.pad(np.concatenate([native, native[-1:]]), ((pad,pad),(0,0)))
    return manifest, torch.from_numpy(music), native[:, 53], codes


def run(work):
    protocol = json.loads((ROOT/'configs/midpoint_beat_frozen.json').read_text())
    torch.set_num_threads(4)
    torch.manual_seed(protocol['critic_initialization_seed'])
    policy, decoder, hashes = load_local_models(work)
    policy.eval().requires_grad_(False)
    decoder.eval().requires_grad_(False)
    actor, critic = policy.gpt_head, policy.critic_net
    original_actor = deepcopy(actor)
    initial_critic = deepcopy(critic.state_dict())
    actor.requires_grad_(True)
    critic.requires_grad_(True)
    frozen = (policy.music_trans, policy.gpt_base, decoder, original_actor)
    frozen_before = [runtime.fingerprint(m) for m in frozen]
    manifest, music, beats, codes = adaptation_inputs(policy, decoder)
    stride, batch = policy.music_sample_size, protocol['batch']
    steps = protocol['scored_frames']//stride
    # First paired demonstration code supplies the shared initialization. Draws vary by sampling.
    initial = codes[0].expand(batch,-1)
    t = perf_counter()
    samples = collect(policy, music.unsqueeze(0).expand(batch,-1,-1), initial, steps,
                      protocol['temperature'], 42, keep_states=True, audit=True)
    with torch.no_grad():
        raw = decoder.decode(tuple([samples.codes[:,:,i].contiguous()] for i in range(2))).numpy()
    stop = (steps+1)*stride
    returns = torch.tensor([score_motion(x, beats, stride, stop, full=False)['normalized_bin'] for x in raw])
    rollout_seconds = perf_counter()-t
    print(f'Collected and scored {batch} x {steps} actions in {rollout_seconds:.1f} s', flush=True)
    selected = np.random.default_rng(42).choice(np.arange(1,len(codes)), size=TARGETS, replace=False)
    result = dict(record=manifest['record'], record_sha256=manifest['sha256'], checkpoints=hashes,
                  torch=str(torch.__version__), device='cpu', threads=torch.get_num_threads(), seed=42,
                  trajectories=batch, actions_per_trajectory=steps, initial_code=codes[0].tolist(),
                  available_demo_targets=len(codes)-1, selected_target_indices=selected.tolist(),
                  rollout_sha256=hashlib.sha256(samples.codes.numpy().tobytes()).hexdigest(),
                  bin_returns=returns.tolist(), rollout_and_scoring_seconds=rollout_seconds, arms={})
    for label, weight in [('rl',0.0),('rl_plus_bc',BC_WEIGHT)]:
        actor.load_state_dict(original_actor.state_dict())
        critic.load_state_dict(initial_critic)
        opts = [torch.optim.Adam(module.parameters(), lr=protocol[rate], betas=tuple(protocol['adam_betas']))
                for module, rate in ((actor,'actor_lr'),(critic,'critic_lr'))]
        check_optimizers(*opts, policy)
        demos = demonstration_batches(policy, music, codes, selected) if weight else None
        t = perf_counter()
        metrics = update(policy, original_actor, samples, returns, *opts, protocol['temperature'],
                         demo_batches=demos, bc_weight=weight)
        seconds = perf_counter()-t
        for module in frozen:
            if any(p.grad is not None for p in module.parameters()):
                raise ValueError('Unexpected gradient on a frozen parameter')
        if [runtime.fingerprint(m) for m in frozen] != frozen_before:
            raise ValueError('A frozen weight or buffer changed')
        result['arms'][label] = dict(metrics=metrics, update_seconds=seconds,
                                     actor_after=runtime.fingerprint(actor), critic_after=runtime.fingerprint(critic))
        del opts
        print(f'{label} step finished in {seconds:.1f} s', flush=True)
    baseline, joint = result['arms'].values()
    if (baseline['actor_after'] == joint['actor_after'] or baseline['critic_after'] != joint['critic_after']
            or runtime.fingerprint(original_actor) in (baseline['actor_after'], joint['actor_after'])
            or runtime.equal_state(initial_critic, critic.state_dict())):
        raise ValueError('Actor/critic parameter isolation failed')
    for key in ('actor_loss', 'critic_loss', 'critic_grad_norm', 'advantage_mean', 'likelihood_max_error'):
        if baseline['metrics'][key] != joint['metrics'][key]:
            raise ValueError('Unmatched baseline statistic: '+key)
    values = joint['metrics']
    if values['bc_target_pairs'] != TARGETS or values['rl_grad_norm'] != baseline['metrics']['actor_grad_norm']:
        raise ValueError('Mismatched RL gradient or demonstration normalization')
    result.update(weighted_bc_to_rl_norm=BC_WEIGHT*values['bc_grad_norm']/values['rl_grad_norm'],
                  extra_update_seconds=joint['update_seconds']-baseline['update_seconds'],
                  frozen_modules=['music_trans','gpt_base','decoder','reference_actor'],
                  frozen_sha256=frozen_before, isolation_checks_passed=True)
    save_json(REPORTS/'bc_update_probe.json', result)


if __name__ == '__main__':
    with TemporaryDirectory() as directory:
        run(Path(directory))
