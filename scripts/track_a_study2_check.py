"""CPU checks for study2: decoder receptive field, exact reward decomposition and causality,
group-relative advantages, PPO-clip gradients, the training schedule and pool disjointness."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from scripts.bc_update_probe import load_local_models
from scripts.track_a_objective import metrics, reward, objective, advantages
from scripts.track_a_study2_objective import (frame_rewards, group_advantages, ppo_terms, reward_to_go,
                                              terminal_return)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'reports/track_a/study2/cpu_checks.json'


def decode(decoder, codes):
    c = torch.as_tensor(codes).long()[None]
    with torch.no_grad():
        return decoder.decode(([c[:, :, 0].contiguous()], [c[:, :, 1].contiguous()])).numpy()[0]


def main():
    cfg = json.loads((ROOT/'configs/track_a_study2.json').read_text())
    result = {}
    torch.set_num_threads(4)
    with TemporaryDirectory() as tmp:
        _, decoder, _ = load_local_models(Path(tmp))
        decoder.eval()
        # Adaptation demonstrations only: no held-out song enters any check.
        rows = json.loads((ROOT/'reports/bc_exploration/adaptation_tokens.json').read_text())['records']
        rng = np.random.default_rng(10703)
        receptive, frames_per_token = [], None
        causal_checks, identity = 0, []
        for row in sorted(rows, key=lambda r: r['record'])[:4]:
            with np.load(ROOT/row['artifact']) as data:
                codes, native = data['codes'][:151].astype(np.int64), data['music']
            beats = native[:, 53]
            raw = decode(decoder, codes)
            frames_per_token = raw.shape[0]/codes.shape[0]
            assert raw.shape == (1208, 72)
            # 1. Exact identity of decomposed and study1 terminal return.
            r1 = metrics(raw, beats, 8, 1208)
            row2, inc = frame_rewards(raw, beats, 8, 1208, cfg)
            for k in ('f1_100ms', 'f1_50ms', 'bas', 'rms_jerk', 'stationary_fraction'):
                assert np.isclose(r1[k], row2[k]), k
            identity.append(abs(inc.sum()-reward(r1, cfg)))
            assert np.isclose(terminal_return(row2, cfg), reward(r1, cfg))
            # 2. Receptive field: mutating tokens >= j0 leaves frames < 8*j0 - RF unchanged.
            for j0 in (30, 60, 90, 120, 140):
                mutated = codes.copy()
                mutated[j0:] = rng.integers(0, 512, size=mutated[j0:].shape)
                raw_m = decode(decoder, mutated)
                changed = np.flatnonzero(np.abs(raw_m-raw).max(axis=1) > 0)
                receptive.append(int(8*j0-changed.min()))
                # 3. Causality of increments: frames before 8*j0 - RF - context cannot move
                #    (except the global guard penalty booked at the last frame).
                _, inc_m = frame_rewards(raw_m, beats, 8, 1208, cfg)
                limit = 8*j0-cfg['decoder_receptive_frames']-cfg['event_context_frames']-8
                diff = np.abs(inc_m-inc)[:max(limit, 0)]
                assert diff.size == 0 or diff.max() < 1e-12, (j0, float(diff.max()))
                # Reward-to-go of actions that sampled tokens < j0 sees the change; earlier
                # parts of the sequence are exactly unchanged.
                causal_checks += 1
        rf = max(receptive)
        assert rf <= cfg['decoder_receptive_frames'], (rf, cfg['decoder_receptive_frames'])
        result.update(decoder_frames_per_token=frames_per_token, measured_receptive_frames=receptive,
                      configured_receptive_frames=cfg['decoder_receptive_frames'],
                      decomposition_max_abs_error=float(max(identity)), causal_mutation_checks=causal_checks)

    # 4. Advantages: terminal mode equals study1 normalized LOO; causal step 0 equals terminal.
    g = cfg['group_size']
    togo = np.cumsum(np.random.default_rng(1).normal(0, .05, (2*g, 150))[:, ::-1], axis=1)[:, ::-1] + .3
    term = group_advantages(togo, g, 'terminal', 1e-6).double()
    caus = group_advantages(togo, g, 'causal', 1e-6).double()
    ref = advantages(torch.as_tensor(togo[:, 0]), g, True).double()
    assert torch.allclose(term[:, 0], ref, atol=1e-6) and torch.allclose(term, term[:, :1].expand_as(term))
    assert torch.allclose(caus[:, 0], term[:, 0], atol=1e-6)
    loo = np.stack([togo[i] - np.delete(togo[(i//g)*g:(i//g+1)*g], i % g, axis=0).mean(0) for i in range(2*g)])
    scale = np.repeat(togo[:, 0].reshape(-1, g).std(axis=1), g)[:, None]
    assert np.allclose(caus.numpy(), loo/scale, atol=1e-5)
    assert torch.allclose(group_advantages(togo+5, g, 'causal', 1e-6), group_advantages(togo, g, 'causal', 1e-6), atol=1e-5)
    flat = np.ones((g, 150))
    assert torch.equal(group_advantages(flat, g, 'causal', 0.01), torch.zeros(g, 150))

    # 5. PPO-clip at ratio 1 equals the study1 REINFORCE+KL+entropy gradient (per action mean).
    torch.manual_seed(42)
    logits = torch.randn(16, 2, 512, dtype=torch.float64, requires_grad=True)
    refl = torch.randn(16, 2, 512, dtype=torch.float64).log_softmax(-1)
    action = torch.randint(512, (16, 2))
    adv = torch.randn(16, dtype=torch.float64)
    old = logits.detach().log_softmax(-1).gather(-1, action[..., None]).squeeze(-1).sum(-1)
    arm = dict(forward_kl=0.12, entropy=0.025)
    surr, fkl, ent, akl, clipped, new = ppo_terms(logits, refl, action, old, adv, 0.2)
    loss = (-surr+arm['forward_kl']*fkl-arm['entropy']*ent).mean()
    grad = torch.autograd.grad(loss, logits)[0]
    study1, _, _, _ = objective(logits, refl, action, adv, arm)
    assert torch.allclose(grad, torch.autograd.grad(study1, logits)[0])
    assert float(akl.abs().max()) < 1e-12 and float(clipped.sum()) == 0
    # Outside the trust region the surrogate gradient vanishes in the advantage direction.
    shifted = old - 0.5   # ratio = e^0.5 > 1.2
    s2, _, _, _, c2, _ = ppo_terms(logits, refl, action, shifted, adv.abs(), 0.2)
    g2 = torch.autograd.grad(-s2.sum(), logits)[0]
    assert float(c2.mean()) == 1 and float(g2.abs().max()) == 0

    # 6. Schedule: distinct genres within each round, balanced coverage, disjoint from held-out songs.
    manifest = json.loads((ROOT/cfg['training_pool']['manifest']).read_text())
    split = json.loads((ROOT/'configs/bc_exploration_split.json').read_text())['records_by_song']
    held = set(split['validation']) | set(split['reserved_test'])
    pool = sorted({r['song'] for r in manifest['records'] if r['rl_eligible'] and r['frames'] >= 1210})
    assert len(pool) == 38 and not set(pool) & held

    class Fake:
        pass
    from scripts.track_a_study2_run import Study2
    fake = Fake()
    fake.cfg = cfg
    fake.songs = {s: None for s in pool}
    fake.genre = {}
    for r in manifest['records']:
        fake.genre.setdefault(r['song'], r['genre'])
    coverage = {}
    for seed in cfg['seeds']:
        plan = Study2.schedule(fake, seed, cfg['rounds'])
        visits = {}
        for conds in plan:
            genres = [fake.genre[s] for s, _ in conds]
            assert len(set(genres)) == len(genres) == cfg['conditions_per_round']
            for s, st in conds:
                visits[s, st] = visits.get((s, st), 0) + 1
        songs = {s for s, _ in visits}
        coverage[seed] = dict(songs=len(songs), conditions=len(visits), max_visits=max(visits.values()))
        assert songs == set(pool)
    result.update(advantage_checks='passed', ppo_gradient_checks='passed', schedule=coverage,
                  pool_songs=len(pool), heldout_overlap=0)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
