"""Frozen reference rows for the ExIt locked evaluation, reusing the diagnostics Frozen CRN rollouts (read-only).

The ExIt eval worker reproduces runs/diagnostics/diag_v1-*/frozen rollouts bit-exactly (T4: 8/8 reserved_test,
4/4 FineDance code hashes; CPU: 16/16 + 2/2 swap), so the Frozen arm of every contrast uses those stored rollouts:
rt_matched (16/song), rt_shift250 (8/song), rt_swap (8/song), fd_matched (16/track), and teacher_forced.npz.
Added fields: phase_null_f1_100 / phase_null_bas from the stored GPU motion events (exact), alt_f1_100ms / alt_bas
from a CPU re-decode of the stored codes (the decoder is deterministic; CPU-vs-GPU float rounding can move single
events by one frame, quantified as the max |F1@100(CPU) - F1@100(GPU)| in frozen_provenance.json).

Usage: python -m scripts.exit_frozen_rows <eval_run_dir>     (writes <eval_run_dir>/frozen/{rt_*,fd_*}.json)
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from scripts.beat_metrics import score_motion
from scripts.exit_common import FIRST, ROOT, STARTS, phase_null, save_json, sha256_file
from scripts.tts_search import alt_beat_metrics

DIAG = ROOT / 'runs/diagnostics/diag_v1-20261130T083338Z/frozen'
CONDS = ('rt_matched', 'rt_shift250', 'rt_swap', 'fd_matched')


def main():
    out = Path(sys.argv[1]) / 'frozen'
    out.mkdir(parents=True, exist_ok=True)
    from scripts.bc_update_probe import load_local_models
    from scripts.exit_eval import Evaluator
    torch.set_num_threads(8)
    prov = dict(source=str(DIAG.relative_to(ROOT)), files={}, f1_cpu_gpu_max_err={})
    with TemporaryDirectory() as tmp:
        _, decoder, _ = load_local_models(Path(tmp))
        decoder.eval()
        # beat streams exactly as the worker uses them
        ev = Evaluator.__new__(Evaluator)
        native = {}
        for panel in ('reserved_test', 'validation'):
            for r in json.loads((ROOT / f'reports/bc_exploration/{panel}_tokens.json').read_text())['records']:
                with np.load(ROOT / r['artifact']) as d:
                    native[r['song']] = d['music'][:, 53].copy()
        for r in json.loads((ROOT / 'reports/track_b/finedance_test_manifest.json').read_text())['records']:
            with np.load(ROOT / r['artifact']) as d:
                native[r['song']] = d['music'][:, 53].copy()
        del ev
        for cond in CONDS:
            src = DIAG / f'{cond}.json'
            rows = json.loads(src.read_text())
            stop = 712 if cond.startswith('fd') else 1208
            err = 0.0
            for i in range(0, len(rows), 16):
                chunk = rows[i:i + 16]
                codes = torch.tensor([[STARTS[r['start']]] + r['codes'] for r in chunk]).long()
                with torch.no_grad():
                    raw = decoder.decode(([codes[:, :, 0].contiguous()], [codes[:, :, 1].contiguous()])).numpy()
                for j, r in enumerate(chunk):
                    beats = native[r['song']]
                    r.update(alt_beat_metrics(raw[j], beats, FIRST, stop))
                    r['phase_null_f1_100'] = phase_null(r['motion_events'], beats, FIRST, stop, 'f1_100ms')
                    r['phase_null_bas'] = phase_null(r['motion_events'], beats, FIRST, stop, 'bas')
                    err = max(err, abs(score_motion(raw[j], beats, FIRST, stop, full=True)['f1_100ms'] - r['f1_100ms']))
            (out / f'{cond}.json').write_text(json.dumps(rows) + '\n')
            prov['files'][cond] = dict(sha256=sha256_file(src), rows=len(rows))
            prov['f1_cpu_gpu_max_err'][cond] = err
            print(f'{cond}: {len(rows)} rows, CPU-vs-GPU F1@100 max err {err:.4f}', flush=True)
        shutil.copy(DIAG / 'teacher_forced.npz', out / 'teacher_forced.npz')
        for cond in ('rt_matched', 'fd_matched'):
            if (DIAG / f'{cond}_steps.npz').exists():
                shutil.copy(DIAG / f'{cond}_steps.npz', out / f'{cond}_steps.npz')
    save_json(out / 'frozen_provenance.json', prov)


if __name__ == '__main__':
    main()
