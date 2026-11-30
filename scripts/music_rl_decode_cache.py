"""Musicality RL, Phase 1: decode human + stored rollout token sequences to 60 Hz motion on CPU (zero GPU spend).

Reads only (never writes) earlier artifacts:
  * 105 expanded AIST++ human clips      reports/track_b/aist_expanded_tokens.json  (VQ codes -> SepVQVAER decode)
  * 12 held-out human dances (raw + VQ)  data/bc_exploration/{danceba,reserved_test,validation}
  * diagnostics CRN rollouts (codes)     runs/diagnostics/diag_v1-*/<policy>/{rt_matched,rt_swap,fd_matched}.json

Writes float16 decoder-format motion [N, T, 72] + metadata to runs/musicality_rl/cache/.

Run:
  conda run -n 10703 /bin/zsh -c "PYTHONPATH=.cache/pydeps python -m scripts.music_rl_decode_cache"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from scripts.diag_common import ROOT, TEST_SONGS, VAL_SONGS, panel_npz, split_records, xyz_to_raw

CACHE = ROOT / 'runs/musicality_rl/cache'
DIAG = ROOT / 'runs/diagnostics/diag_v1-20261130T083338Z'
STARTS = [[436, 289], [179, 387]]
STOP = 1208


def decode(decoder, codes: np.ndarray) -> np.ndarray:
    c = torch.from_numpy(np.asarray(codes, dtype=np.int64))
    if c.ndim == 2:
        c = c[None]
    with torch.no_grad():
        raw = decoder.decode(([c[:, :, 0].contiguous()], [c[:, :, 1].contiguous()]))
    return raw.cpu().numpy()


def human_cache(decoder):
    manifest = json.loads((ROOT / 'reports/track_b/aist_expanded_tokens.json').read_text())
    raws, meta = [], []
    for row in manifest['records']:
        with np.load(ROOT / row['artifact'], allow_pickle=False) as d:
            codes = d['codes'].astype(np.int64)
        n_tok = min(len(codes), STOP // 8)
        raw = decode(decoder, codes[:n_tok])[0]
        out = np.zeros((STOP, 72), np.float16)
        out[:len(raw)] = raw[:STOP]
        raws.append(out)
        meta.append(dict(record=row['record'], song=row['song'], genre=row['genre'], situation=row['situation'],
                         frames=int(min(len(raw), STOP)), artifact=row['artifact']))
    np.savez_compressed(CACHE / 'human_expanded_vq.npz', raw=np.stack(raws))
    (CACHE / 'human_expanded_vq.json').write_text(json.dumps(meta, indent=1) + '\n')
    print(f'human expanded: {len(meta)} clips', flush=True)

    held = []
    raw_h, raw_v = [], []
    for panel, songs in (('reserved_test', TEST_SONGS), ('validation', VAL_SONGS)):
        for song in songs:
            rec = split_records(panel)[song][0]
            payload = json.loads((ROOT / 'data/bc_exploration/danceba' / f'{rec}.json').read_text())
            xyz = np.asarray(payload['dance_array'], dtype=np.float32)
            with np.load(panel_npz(panel, song), allow_pickle=False) as d:
                codes = d['codes'].astype(np.int64)
            raw_h.append(xyz_to_raw(xyz)[:STOP].astype(np.float16))
            raw_v.append(decode(decoder, codes[:151])[0].astype(np.float16))
            held.append(dict(panel=panel, song=song, record=rec))
    np.savez_compressed(CACHE / 'human_heldout.npz', raw=np.stack(raw_h), vq=np.stack(raw_v))
    (CACHE / 'human_heldout.json').write_text(json.dumps(held, indent=1) + '\n')
    print(f'human held-out: {len(held)} dances', flush=True)


def rollout_cache(decoder, policies, conditions):
    for pol in policies:
        for cond in conditions:
            src = DIAG / pol / f'{cond}.json'
            if not src.exists():
                print('missing', src)
                continue
            rows = json.loads(src.read_text())
            codes = np.stack([np.vstack([STARTS[r['start']], np.asarray(r['codes'])]) for r in rows])
            raws = []
            for i in range(0, len(codes), 32):
                raws.append(decode(decoder, codes[i:i + 32]).astype(np.float16))
            raw = np.concatenate(raws)
            meta = [dict(song=r['song'], cond_song=r['cond_song'], start=r['start'], draw=r['draw'],
                         f1_100ms=r['f1_100ms'], f1_50ms=r['f1_50ms'], bas=r['bas']) for r in rows]
            np.savez_compressed(CACHE / f'roll_{pol}_{cond}.npz', raw=raw)
            (CACHE / f'roll_{pol}_{cond}.json').write_text(json.dumps(meta) + '\n')
            print(f'{pol} {cond}: {raw.shape}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-human', action='store_true')
    ap.add_argument('--policies', default='frozen,dpo_gated-42,dpo_gated-43,bc_only-42,bc_only-43,'
                                          'awr_expanded-42,awr_expanded-43')
    ap.add_argument('--conditions', default='rt_matched,rt_swap,fd_matched')
    args = ap.parse_args()
    torch.set_num_threads(8)
    CACHE.mkdir(parents=True, exist_ok=True)
    from scripts.bc_update_probe import load_local_models
    with TemporaryDirectory() as tmp:
        _, decoder, _ = load_local_models(Path(tmp))
        decoder.eval()
        if not args.skip_human:
            human_cache(decoder)
        rollout_cache(decoder, args.policies.split(','), args.conditions.split(','))


if __name__ == '__main__':
    main()
