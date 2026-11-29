"""Local checks of exact-vocabulary gradients, grouped returns, event matching and reward controls."""
from pathlib import Path
import json

import numpy as np
import torch
from scripts.beat_metrics import match_events, score_events
from scripts.track_a_objective import advantages, hits, objective, reward

ROOT = Path(__file__).resolve().parents[1]


def main():
    cfg = json.loads((ROOT/'configs/track_a_study.json').read_text())
    rng = np.random.default_rng(10703)
    for _ in range(100):
        music, motion = [np.sort(rng.integers(0, 200, size=rng.integers(0, 50))) for _ in range(2)]
        for tol in (3, 6):
            assert hits(music, motion, tol) == len(match_events(music, motion, tol))
    beat = np.arange(20,1208,30)
    clean = score_events(beat,beat,8,1208)
    extra = score_events(beat,np.sort(np.r_[beat,beat+12]),8,1208)
    for item in (clean,extra):
        item.update(rms_jerk=400.,stationary_fraction=0.)
    assert clean['normalized_bin']==extra['normalized_bin']==1
    assert clean['bas']==extra['bas']==1 and reward(clean,cfg)>reward(extra,cfg)
    torch.manual_seed(42)
    ret = torch.tensor([0.1, 0.4, 0.7, 0.9, 1, 1, 1, 1], dtype=torch.float64)
    direct = torch.stack([v - torch.cat([group[:i], group[i+1:]]).mean()
                          for group in ret.reshape(2, 4) for i, v in enumerate(group)])
    a = advantages(ret, 4, False)
    assert torch.allclose(a, direct) and torch.isfinite(advantages(ret, 4, True)).all()
    assert torch.allclose(advantages(ret+3,4,False),a)
    assert torch.allclose(advantages(ret*5,4,True),advantages(ret,4,True))
    assert torch.equal(advantages(ret,4,True)[4:],torch.zeros_like(ret[4:]))
    logits, ref = [torch.randn(8, 2, 512, dtype=torch.float64, requires_grad=True) for _ in range(2)]
    action = torch.randint(512, (8, 2))
    for arm in cfg['arms'].values():
        adv = advantages(ret, 4, arm['normalize'])
        loss, selected, kl, entropy = objective(logits, ref, action, adv, arm)
        cat = torch.distributions.Categorical(logits=logits)
        base = torch.distributions.Categorical(logits=ref.detach())
        independent = (-adv * cat.log_prob(action).sum(1) + arm['forward_kl'] *
                       torch.distributions.kl_divergence(base, cat).sum(1) - arm['entropy'] * cat.entropy().sum(1)).mean()
        assert torch.allclose(torch.autograd.grad(loss, logits)[0], torch.autograd.grad(independent, logits)[0])
        assert ref.grad is None and (kl >= 0).all()
    path = ROOT/'runs/bc_pilot'/cfg['pilot_run']/'evaluation/validation_frozen.json'
    rows = json.loads(path.read_text())
    result = {}
    for song in sorted({r['song'] for r in rows}):
        groups = [[r for r in rows if r['song'] == song and r['start'] == start] for start in (0, 1)]
        result[song] = {k: [float(np.ptp([reward(r,cfg) if k == 'track_a' else r[k] for r in g])) for g in groups]
                        for k in ('track_a','normalized_bin')}
    out = ROOT/'reports/track_a/cpu_checks.json'
    out.write_text(json.dumps(dict(event_match_controls=200, gradient_arms=4,
                                   matched_reward=reward(clean,cfg), extra_event_reward=reward(extra,cfg),
                                   matched_bin=clean['normalized_bin'],extra_event_bin=extra['normalized_bin'],
                                   validation_within_condition_reward_ranges=result), indent=2)+'\n')
    print(out)


if __name__ == '__main__':
    main()
