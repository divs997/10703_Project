"""Track B unified training & evaluation runner (CPU or Modal T4 GPU, PyTorch 1.6 & 2.x compatible)."""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import hashlib
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
import yaml

from scripts import benchmark_cycle_gpu as runtime
from scripts.bc_update_probe import load_local_models
from scripts.beat_metrics import score_motion
from scripts.midpoint_actor_critic import Collection, conditions, last_logits
from scripts.rescore_midpoint_pilot import ROOT, digest
from scripts.run_midpoint_beats_gpu import check_optimizers, save_json
from scripts.track_b_algorithms import (
    sample_balanced_demo_indices,
    update_actor_critic_ppo,
    update_awr_expanded,
    update_dpo_or_filtered_bc,
    warmup_critic,
)
from scripts.track_b_rewards import (
    CAUSAL_EVENT_DELAY_FRAMES,
    causal_local_beat_rewards,
    summarize_song_cases,
)

SPLIT_FILE = ROOT / 'configs/bc_exploration_split.json'
PILOT_INVENTORIES = ROOT / 'reports/bc_exploration'
TRACK_B_REPORTS = ROOT / 'reports/track_b'
EXPECTED_SPLIT_SHA256 = 'e8fdac75a389c85a45dc202cb01b6208ab38cdd79c39e4afff1dd1ed86a9c074'


@torch.no_grad()
def collect_track_b(policy, music, initial, steps, temperature, seed, keep_states=False, audit=False):
    """Bit-identical to midpoint_actor_critic.collect, additionally returning per-trajectory policy entropy."""
    if policy.training or any(m.training for m in policy.modules()):
        raise ValueError('Policy and all child modules must be in eval mode')
    rng = torch.Generator(device=music.device)
    rng.manual_seed(seed)
    history = [initial]
    log_prob, states, entropies = [], [], []
    stride = policy.music_sample_size
    cond = music[:, stride:]
    windows = conditions(policy.get_block_size() - 1, (steps + 1) * stride, stride, policy.padding_size)
    for k, (left, span) in enumerate(windows):
        tokens = torch.stack(history[left:], dim=1)
        music_window = cond[:, span]
        if music_window.shape[1] != (tokens.shape[1] + 2 * policy.padding_size) * stride:
            raise ValueError('Music and autoregressive history differ in support')
        state = policy.gpt_base(tokens[:, :, 0], tokens[:, :, 1], policy.music_trans(music_window))
        logits = last_logits(policy.gpt_head, state)
        if audit and k in {0, policy.get_block_size() - 2, policy.get_block_size() - 1, steps - 1}:
            released_left = 0 if k < policy.get_block_size() - 1 else k + 2 - policy.get_block_size()
            end = (k + 1 + 2 * policy.padding_size) * stride
            exact_history = torch.stack(history[released_left:], dim=1)
            upstream, _ = policy(
                (exact_history[:, :, 0], exact_history[:, :, 1]),
                cond[:, released_left * stride:end],
            )
            expected = torch.stack([part[:, -1] for part in upstream], dim=1)
            if (expected - logits).abs().max().item() > 3e-5:
                raise ValueError(f'Generation differs from released forward logits at action {k}')
        logp = F.log_softmax(logits / temperature, dim=-1)
        ent = -(logp.exp() * logp).sum(dim=(1, 2))
        entropies.append(ent)
        action = torch.multinomial(logp.exp().reshape(-1, logp.shape[-1]), 1, generator=rng)
        action = action.reshape(initial.shape)
        log_prob.append(logp.gather(-1, action[..., None]).squeeze(-1))
        history.append(action)
        if keep_states:
            states.append(state)
    col = Collection(torch.stack(history, dim=1), torch.stack(log_prob, dim=1), states)
    mean_ent = torch.stack(entropies, dim=1).mean(dim=1)  # [B]
    return col, mean_ent


def weighted_demo_batches(policy, music, codes, indices, weights, microbatch=16):
    """Group exact-length demonstration contexts with per-sample weights."""
    stride, padding = policy.music_sample_size, policy.padding_size
    cond = music[stride:]
    windows = list(conditions(policy.get_block_size() - 1, len(codes) * stride, stride, padding))
    grouped = defaultdict(list)
    for idx, w in zip(indices, weights):
        left, span = windows[int(idx) - 1]
        grouped[int(idx) - left].append((left, int(idx), span, float(w)))
    for members in grouped.values():
        for start in range(0, len(members), microbatch):
            rows = members[start:start + microbatch]
            with torch.no_grad():
                prefix = torch.stack([codes[left:idx] for left, idx, _, _ in rows])
                audio = torch.stack([cond[span] for _, _, span, _ in rows])
                targets = torch.stack([codes[idx] for _, idx, _, _ in rows])
                ws = torch.tensor([w for _, _, _, w in rows], device=codes.device, dtype=torch.float32)
                state = policy.gpt_base(prefix[..., 0], prefix[..., 1], policy.music_trans(audio))
            yield state, targets, ws


class TrackBRunner:
    def __init__(self, config_path: Path, root: Path, stage: str, work: Path, cpu: bool = False):
        self.config_path = config_path.resolve()
        self.protocol = json.loads(self.config_path.read_text())
        self.root = root
        self.output = root / stage
        self.output.mkdir(parents=True, exist_ok=True)
        if (self.output / 'complete.json').exists():
            raise ValueError(f'Completed stage already exists: {self.output}')

        if digest(SPLIT_FILE) != EXPECTED_SPLIT_SHA256:
            raise ValueError('Reserved bc_exploration_split.json was modified!')
        self.split = json.loads(SPLIT_FILE.read_text())['records_by_song']

        torch.manual_seed(self.protocol.get('critic_seed', 42))
        if cpu:
            torch.set_num_threads(4)
            self.policy, self.decoder, self.hashes = load_local_models(work)
            runtime.mark = perf_counter
        else:
            cfg = yaml.safe_load((runtime.SOURCE / 'configs/actor_critic_music_trans_400.yaml').read_text())
            self.policy, self.decoder, _, self.hashes = runtime.load_models(work, Path('/vol/assets'), cfg)

        self.policy.eval().requires_grad_(False)
        self.decoder.eval().requires_grad_(False)
        self.device = next(self.policy.parameters()).device
        self.actor = self.policy.gpt_head
        self.critic = self.policy.critic_net
        self.starts = self.protocol['starts']
        self.first, self.stop = self.protocol['scored_frames']
        self.steps = (self.stop - self.first) // self.policy.music_sample_size
        assert self.first == self.policy.music_sample_size and self.steps == 150
        self.temperature = float(self.protocol.get('temperature', 1.0))
        self.songs = {}
        self.records = {}
        self.provenance = dict(
            checkpoints=self.hashes,
            config_path=str(self.config_path.relative_to(ROOT)),
            config_sha256=digest(self.config_path),
            split_sha256=EXPECTED_SPLIT_SHA256,
            initial_actor=runtime.fingerprint(self.actor),
            initial_critic=runtime.fingerprint(self.critic),
            device=str(self.device),
            torch=str(torch.__version__),
        )

    def load_pilot_panel(self, panel: str):
        self.songs, self.records = {}, {}
        rows = json.loads((PILOT_INVENTORIES / f'{panel}_tokens.json').read_text())['records']
        expected = sorted((song, name) for song, names in self.split[panel].items() for name in names)
        if sorted((r['song'], r['record']) for r in rows) != expected:
            raise ValueError(f'Inventory disagrees with reserved split for {panel}')
        pad = self.policy.padding_size * self.first
        for row in sorted(rows, key=lambda r: r['record']):
            path = ROOT / row['artifact']
            if digest(path) != row['sha256']:
                raise ValueError(f'Input changed: {path}')
            with np.load(path, allow_pickle=False) as data:
                native = data['music']
                music = np.pad(np.concatenate((native, native[-1:])), ((pad, pad), (0, 0)))
                music_t = torch.from_numpy(music).to(self.device)
                self.songs.setdefault(row['song'], (music_t[:self.stop + 2 * pad], native[:, 53]))
                if panel == 'adaptation':
                    genre = row['record'].split('_')[0][1:]
                    self.records[row['record']] = dict(
                        song=row['song'],
                        genre=genre,
                        situation=row['record'].split('_')[1],
                        targets=int(row['targets']),
                        demo_f1_100ms=0.45,
                        music=music_t,
                        codes=torch.from_numpy(data['codes']).long().to(self.device),
                    )

    def load_expanded_adaptation(self, rl_song_pool: str = 'core8'):
        """Load Track B expanded AIST++ adaptation pool, verifying strict disjointness from val/test."""
        self.songs, self.records = {}, {}
        held_out = set(self.split['validation']) | set(self.split['reserved_test'])
        core_songs = set(self.split['adaptation'])
        manifest = json.loads((TRACK_B_REPORTS / 'aist_expanded_tokens.json').read_text())
        pad = self.policy.padding_size * self.first
        for row in sorted(manifest['records'], key=lambda r: r['record']):
            song = row['song']
            if song in held_out:
                raise ValueError(f'Expanded adaptation contains held-out song: {song}')
            path = ROOT / row['artifact']
            if digest(path) != row['sha256']:
                raise ValueError(f'Expanded input changed: {path}')
            with np.load(path, allow_pickle=False) as data:
                native = data['music']
                codes = data['codes'].astype(np.int64)
            music = np.pad(np.concatenate((native, native[-1:])), ((pad, pad), (0, 0)))
            music_t = torch.from_numpy(music).to(self.device)
            self.records[row['record']] = dict(
                song=song,
                genre=row['genre'],
                situation=row['situation'],
                targets=int(row['targets']),
                demo_f1_100ms=float(row.get('demo_f1_100ms', 0.45)),
                music=music_t,
                codes=torch.from_numpy(codes).long().to(self.device),
            )
            if row.get('rl_eligible', False) and len(native) >= self.stop:
                if rl_song_pool == 'expanded38' or (rl_song_pool == 'core8' and song in core_songs):
                    self.songs.setdefault(song, (music_t[:self.stop + 2 * pad], native[:, 53]))
        if not self.songs:
            raise ValueError(f'No RL-eligible songs loaded for pool={rl_song_pool}')

    def load_finedance_test(self):
        self.songs, self.records = {}, {}
        manifest = json.loads((TRACK_B_REPORTS / 'finedance_test_manifest.json').read_text())
        pad = self.policy.padding_size * self.first
        stop = manifest['scored_frames'][1]
        for row in sorted(manifest['records'], key=lambda r: r['song']):
            path = ROOT / row['artifact']
            if digest(path) != row['sha256']:
                raise ValueError(f'FineDance test input changed: {path}')
            with np.load(path, allow_pickle=False) as data:
                native = data['music']
            music = np.pad(np.concatenate((native, native[-1:])), ((pad, pad), (0, 0)))
            music_t = torch.from_numpy(music).to(self.device)
            self.songs[row['song']] = (music_t[:stop + 2 * pad], native[:, 53])
        return manifest['scored_frames']

    def generate_batch(self, panel, seed, *, steps=None, stop=None, training=False, audit=False,
                       need_full_metrics=True, return_raw=False):
        steps = self.steps if steps is None else steps
        stop = self.stop if stop is None else stop
        music = torch.stack([self.songs[song][0] for song, _, _ in panel])
        initial = torch.tensor([self.starts[i] for _, i, _ in panel], device=music.device)
        t0 = runtime.mark()
        samples, mean_ent = collect_track_b(
            self.policy, music, initial, steps, self.temperature, seed, keep_states=training, audit=audit,
        )
        gen_s = runtime.mark() - t0
        with torch.no_grad():
            raw = self.decoder.decode((
                [samples.codes[:, :, 0].contiguous()],
                [samples.codes[:, :, 1].contiguous()],
            )).cpu().numpy()
        if raw.shape != (len(panel), stop, 72) or samples.log_prob.shape != (len(panel), steps, 2):
            raise ValueError('Decoded shape mismatch')
        codes_np = samples.codes.cpu().numpy()
        ent_np = mean_ent.cpu().numpy()
        rows = []
        causal_rewards = []
        for i, (song, start, draw) in enumerate(panel):
            beats = self.songs[song][1]
            m = score_motion(raw[i], beats, self.first, stop, full=need_full_metrics)
            r_vec, r_info = causal_local_beat_rewards(raw[i], beats, start=self.first, stop=stop, stride=self.first)
            causal_rewards.append(r_vec)
            row = dict(
                song=song,
                start=int(start),
                draw=int(draw),
                generated_actions=int(steps),
                generated_frames=int(stop - self.first),
                code_sha256=hashlib.sha256(codes_np[i, 1:].tobytes()).hexdigest(),
                policy_entropy_mean=float(ent_np[i]),
                causal_total_reward=float(r_info['total_reward']),
                **m,
            )
            if not training:
                row['codes'] = codes_np[i, 1:].astype(int).tolist()
            rows.append(row)
        rew_tensor = torch.from_numpy(np.stack(causal_rewards, axis=0))
        timings = dict(generation_seconds=gen_s, decode_score_seconds=runtime.mark() - t0 - gen_s)
        return samples, rows, rew_tensor, (raw if return_raw else None), timings

    def _build_reward_tensor(self, rew_causal: torch.Tensor, cases: list[dict], reward_mode: str, reward_scale: float = 5.0) -> torch.Tensor:
        B, T = rew_causal.shape
        if reward_mode == 'causal_local':
            return rew_causal * reward_scale
        elif reward_mode == 'terminal_causal':
            out = torch.zeros_like(rew_causal)
            out[:, -1] = rew_causal.sum(dim=1) * reward_scale
            return out
        elif reward_mode == 'terminal_bin':
            out = torch.zeros_like(rew_causal)
            out[:, -1] = torch.tensor([c['normalized_bin'] for c in cases], dtype=torch.float32)
            return out
        else:
            raise ValueError(f'Unknown reward_mode: {reward_mode}')

    def _sample_panel(self, songs, idx, batch, seed, grouped_draws=1):
        if grouped_draws <= 1:
            slots = range(idx * batch, (idx + 1) * batch)
            return [(songs[(i + seed) % len(songs)], (i // len(songs)) % len(self.starts), i) for i in slots]
        # Grouped layout for DPO / Filtered-BC: (batch // grouped_draws) distinct (song, start) x grouped_draws draws
        n_conds = batch // grouped_draws
        panel = []
        base = idx * n_conds
        for c in range(n_conds):
            slot = base + c
            song = songs[(slot + seed) % len(songs)]
            start = (slot // len(songs)) % len(self.starts)
            for d in range(grouped_draws):
                panel.append((song, start, slot * grouped_draws + d))
        return panel

    def train_arm(self, arm_name: str, seed: int):
        arm_cfg = self.protocol['arms'][arm_name]
        algo = arm_cfg['algo']
        rounds = int(arm_cfg.get('rounds', self.protocol['rounds']))
        batch = int(arm_cfg.get('batch', self.protocol['batch']))
        demo_pool = arm_cfg.get('demo_pool', 'expanded')
        rl_song_pool = arm_cfg.get('rl_song_pool', 'core8')

        if demo_pool == 'expanded' or rl_song_pool == 'expanded38':
            self.load_expanded_adaptation(rl_song_pool=rl_song_pool)
        else:
            self.load_pilot_panel('adaptation')

        reference = deepcopy(self.actor)
        frozen = [self.policy.music_trans, self.policy.gpt_base, self.decoder, reference]
        frozen_before = [runtime.fingerprint(m) for m in frozen]

        uses_critic = algo in ('ac_ppo', 'awr_expanded') and arm_cfg.get('online_weight', 1.0) > 0.0
        self.actor.requires_grad_(True)
        self.critic.requires_grad_(uses_critic)

        actor_lr = float(arm_cfg.get('actor_lr', 2e-5))
        actor_betas = tuple(arm_cfg.get('actor_betas', [0.5, 0.999]))
        actor_opt = torch.optim.Adam(self.actor.parameters(), lr=actor_lr, betas=actor_betas)

        critic_opt = None
        warmup_log = None
        songs = sorted(self.songs)
        reward_mode = arm_cfg.get('reward_mode', 'causal_local')
        reward_scale = float(arm_cfg.get('reward_scale', 5.0))

        if uses_critic:
            critic_lr = float(arm_cfg.get('critic_lr', 1e-4))
            critic_betas = tuple(arm_cfg.get('critic_betas', [0.5, 0.999]))
            critic_opt = torch.optim.Adam(self.critic.parameters(), lr=critic_lr, betas=critic_betas)
            check_optimizers(actor_opt, critic_opt, self.policy)

            warmup_batches = int(arm_cfg.get('warmup_batches', 2))
            warmup_epochs = int(arm_cfg.get('warmup_epochs', 20))
            if warmup_batches > 0 and warmup_epochs > 0:
                t_w = perf_counter()
                w_states, w_rewards = [], []
                for wb in range(warmup_batches):
                    w_panel = self._sample_panel(songs, wb, batch, seed + 9000, grouped_draws=1)
                    col, cases, rew_c, _, _ = self.generate_batch(
                        w_panel, seed * 100000 + 90000 + wb, training=True, audit=(wb == 0), need_full_metrics=False,
                    )
                    rew_t = self._build_reward_tensor(rew_c, cases, reward_mode, reward_scale=reward_scale)
                    # Keep warm-up states on CPU RAM between batches to keep T4 VRAM low
                    w_states.append([s.detach().cpu() for s in col.states])
                    w_rewards.append(rew_t.cpu())
                    del col
                w_opt = torch.optim.Adam(
                    self.critic.parameters(),
                    lr=float(arm_cfg.get('critic_warmup_lr', 1.5e-4)),
                    betas=critic_betas,
                    weight_decay=float(arm_cfg.get('critic_weight_decay', 1e-3)),
                )
                warmup_log = warmup_critic(
                    self.policy, w_states, w_rewards, w_opt,
                    gamma=float(arm_cfg.get('gamma', 0.995)),
                    warmup_epochs=warmup_epochs,
                    val_trajs_per_batch=int(arm_cfg.get('warmup_val_trajs', 4)),
                    chunk_steps=int(arm_cfg.get('warmup_chunk_steps', 50)),
                    max_grad_norm=float(arm_cfg.get('max_grad_norm', 1.0)),
                )
                warmup_log['seconds'] = perf_counter() - t_w
                save_json(self.output / 'warmup.json', warmup_log)
                print(
                    f'{arm_name}-{seed} critic warm-up ({warmup_log["epochs_run"]} ep, {warmup_log["seconds"]:.1f}s): '
                    f'val_adv={warmup_log["initial_val"]["adv_mean"]:.3f}->{warmup_log["final_val"]["adv_mean"]:.3f}, '
                    f'val_ev={warmup_log["initial_val"]["ev"]:.3f}->{warmup_log["final_val"]["ev"]:.3f}, '
                    f'val_corr={warmup_log["final_val"]["corr"]:.3f}',
                    flush=True,
                )
                del w_states, w_rewards, w_opt

        microbatch = 32 if self.device.type == 'cuda' else 8
        log = []
        for idx in range(rounds):
            t0 = perf_counter()
            rng_seed = seed * 100000 + idx
            record = dict(round=idx + 1, sampling_seed=rng_seed)

            # Optional demonstration batch
            demos = None
            demo_weight = float(arm_cfg.get('demo_weight', 0.0))
            if demo_weight > 0.0:
                demo_pairs = int(arm_cfg.get('demo_pairs', 256))
                min_demo_f1 = arm_cfg.get('min_demo_f1')
                demo_pool_records = (
                    {k: v for k, v in self.records.items() if v.get('demo_f1_100ms', 0.0) >= float(min_demo_f1)}
                    if min_demo_f1 is not None else self.records
                )
                if not demo_pool_records:
                    raise ValueError(f'No demo records satisfy min_demo_f1={min_demo_f1}')
                indices = sample_balanced_demo_indices(
                    demo_pool_records,
                    rng_seed,
                    demo_pairs,
                    strategy=arm_cfg.get('demo_strategy', 'genre_balanced'),
                    oversample_genres=arm_cfg.get('oversample_genres'),
                    quality_tau=arm_cfg.get('demo_quality_tau'),
                )
                demos = (
                    b
                    for name, (ids, ws) in indices.items()
                    for b in weighted_demo_batches(
                        self.policy,
                        self.records[name]['music'],
                        self.records[name]['codes'],
                        ids,
                        ws,
                        microbatch=microbatch,
                    )
                )

            if algo == 'bc_expanded_kl':
                upd = update_awr_expanded(
                    self.policy, reference, actor_opt,
                    collection=None, rewards=None, critic_opt=None,
                    demo_batches=demos,
                    temperature=self.temperature,
                    online_weight=0.0,
                    demo_weight=demo_weight,
                    kl_beta=float(arm_cfg.get('kl_beta', 0.3)),
                    kl_direction=arm_cfg.get('kl_direction', 'forward'),
                    max_grad_norm=float(arm_cfg.get('max_grad_norm', 1.0)),
                    audit=(idx == 0),
                )
                record.update(upd)

            elif algo == 'ac_ppo':
                g_draws = int(arm_cfg.get('grouped_draws', 1))
                panel = self._sample_panel(songs, idx, batch, seed, grouped_draws=g_draws)
                col, cases, rew_c, _, timings = self.generate_batch(
                    panel, rng_seed, training=True, audit=(idx == 0), need_full_metrics=True,
                )
                rew_t = self._build_reward_tensor(rew_c, cases, reward_mode, reward_scale=reward_scale)
                upd = update_actor_critic_ppo(
                    self.policy, reference, col, rew_t, actor_opt, critic_opt,
                    temperature=self.temperature,
                    gamma=float(arm_cfg.get('gamma', 0.995)),
                    gae_lambda=arm_cfg.get('gae_lambda', 0.97),
                    ppo_epochs=int(arm_cfg.get('ppo_epochs', 2)),
                    clip_eps=float(arm_cfg.get('clip_eps', 0.2)),
                    kl_beta=float(arm_cfg.get('kl_beta', 0.1)),
                    kl_direction=arm_cfg.get('kl_direction', 'forward'),
                    entropy_coef=float(arm_cfg.get('entropy_coef', 0.0)),
                    advantage_norm=arm_cfg.get('advantage_norm', 'scale_only'),
                    group_size=g_draws,
                    max_grad_norm=float(arm_cfg.get('max_grad_norm', 1.0)),
                    audit=(idx == 0),
                )
                record.update(
                    train_f1_100ms=float(np.mean([c['f1_100ms'] for c in cases])),
                    train_bas=float(np.mean([c['bas'] for c in cases])),
                    train_causal_reward=float(np.mean([c['causal_total_reward'] for c in cases])),
                    train_rms_jerk=float(np.mean([c['rms_jerk'] for c in cases])),
                    **timings,
                    **upd,
                )
                del col

            elif algo == 'awr_expanded':
                g_draws = int(arm_cfg.get('grouped_draws', 1))
                panel = self._sample_panel(songs, idx, batch, seed, grouped_draws=g_draws)
                col, cases, rew_c, _, timings = self.generate_batch(
                    panel, rng_seed, training=True, audit=(idx == 0), need_full_metrics=True,
                )
                rew_t = self._build_reward_tensor(rew_c, cases, reward_mode, reward_scale=reward_scale)
                upd = update_awr_expanded(
                    self.policy, reference, actor_opt,
                    collection=col, rewards=rew_t, critic_opt=critic_opt,
                    demo_batches=demos,
                    temperature=self.temperature,
                    gamma=float(arm_cfg.get('gamma', 0.995)),
                    gae_lambda=float(arm_cfg.get('gae_lambda', 0.97)),
                    awr_beta=float(arm_cfg.get('awr_beta', 1.0)),
                    awr_max_weight=float(arm_cfg.get('awr_max_weight', 10.0)),
                    group_size=g_draws,
                    online_weight=float(arm_cfg.get('online_weight', 1.0)),
                    demo_weight=demo_weight,
                    kl_beta=float(arm_cfg.get('kl_beta', 0.25)),
                    kl_direction=arm_cfg.get('kl_direction', 'forward'),
                    max_grad_norm=float(arm_cfg.get('max_grad_norm', 1.0)),
                    audit=(idx == 0),
                )
                record.update(
                    train_f1_100ms=float(np.mean([c['f1_100ms'] for c in cases])),
                    train_bas=float(np.mean([c['bas'] for c in cases])),
                    train_causal_reward=float(np.mean([c['causal_total_reward'] for c in cases])),
                    train_rms_jerk=float(np.mean([c['rms_jerk'] for c in cases])),
                    **timings,
                    **upd,
                )
                del col

            elif algo in ('dpo_gated', 'filtered_bc'):
                grouped_draws = int(arm_cfg.get('grouped_draws', 4))
                panel = self._sample_panel(songs, idx, batch, seed, grouped_draws=grouped_draws)
                col, cases, _, _, timings = self.generate_batch(
                    panel, rng_seed, training=True, audit=(idx == 0), need_full_metrics=True,
                )
                upd = update_dpo_or_filtered_bc(
                    self.policy, reference, col, cases, actor_opt,
                    mode='dpo' if algo == 'dpo_gated' else 'filtered_bc',
                    temperature=self.temperature,
                    dpo_beta=float(arm_cfg.get('dpo_beta', 5.0)),
                    winner_nll_weight=float(arm_cfg.get('winner_nll_weight', 0.0)),
                    kl_beta=float(arm_cfg.get('kl_beta', 0.25)),
                    kl_direction=arm_cfg.get('kl_direction', 'forward'),
                    demo_batches=demos,
                    demo_weight=demo_weight,
                    pair_kwargs=arm_cfg.get('pair_kwargs'),
                    max_grad_norm=float(arm_cfg.get('max_grad_norm', 1.0)),
                    audit=(idx == 0),
                )
                record.update(
                    train_f1_100ms=float(np.mean([c['f1_100ms'] for c in cases])),
                    train_bas=float(np.mean([c['bas'] for c in cases])),
                    train_rms_jerk=float(np.mean([c['rms_jerk'] for c in cases])),
                    **timings,
                    **upd,
                )
                del col

            else:
                raise ValueError(f'Unknown Track B algorithm: {algo}')

            record['seconds'] = perf_counter() - t0
            log.append(record)
            save_json(self.output / 'training.json', log)
            f1_str = f' f1={record["train_f1_100ms"]:.4f}' if 'train_f1_100ms' in record else ''
            kl_str = f' fkl={record.get("forward_kl", 0.0):.4f}'
            print(f'{arm_name}-{seed} round {idx + 1}/{rounds} in {record["seconds"]:.1f}s{f1_str}{kl_str}', flush=True)

        if [runtime.fingerprint(m) for m in frozen] != frozen_before or any(
            p.grad is not None for m in frozen for p in m.parameters()
        ):
            raise ValueError('Frozen module changed during Track B training!')
        if not uses_critic and runtime.fingerprint(self.critic) != self.provenance['initial_critic']:
            raise ValueError('Critic-free arm modified critic_net!')

        endpoint = self.output / 'actor.pt'
        tmp = endpoint.with_suffix('.tmp')
        torch.save(self.actor.state_dict(), str(tmp))
        tmp.replace(endpoint)
        save_json(
            self.output / 'complete.json',
            dict(
                arm=arm_name,
                algo=algo,
                seed=seed,
                rounds=len(log),
                sha256=digest(endpoint),
                actor=runtime.fingerprint(self.actor),
                warmup_summary=(dict(
                    epochs_run=warmup_log['epochs_run'],
                    initial_val=warmup_log['initial_val'],
                    final_val=warmup_log['final_val'],
                ) if warmup_log else None),
                **self.provenance,
            ),
        )

    def evaluate_panels(self, panels: list[str], extra_checkpoints: dict | None = None):
        """Evaluate frozen + all completed endpoints on requested panels."""
        if any(p in ('reserved_test', 'finedance_test') for p in panels) and not self.protocol.get('allow_test', False):
            raise ValueError('Locked test panels forbidden unless protocol.allow_test == true!')

        cfg = self.protocol
        endpoints = {}
        for arm_name, arm_cfg in cfg['arms'].items():
            for seed in cfg['seeds']:
                name = f'{arm_name}-{seed}'
                path = self.root / name / 'actor.pt'
                meta = json.loads((path.parent / 'complete.json').read_text())
                expected_rounds = int(arm_cfg.get('rounds', cfg['rounds']))
                if (
                    meta['rounds'] != expected_rounds
                    or meta['arm'] != arm_name
                    or meta['seed'] != seed
                    or meta['sha256'] != digest(path)
                    or meta['initial_actor'] != self.provenance['initial_actor']
                    or meta['checkpoints'] != self.provenance['checkpoints']
                ):
                    raise ValueError(f'Endpoint verification failed: {name}')
                endpoints[name] = (path, meta['actor'])

        for extra_name, extra_path in (extra_checkpoints or {}).items():
            p = Path(extra_path)
            endpoints[extra_name] = (p, None)

        frozen_sd = deepcopy(self.actor.state_dict())
        review_songs = set(cfg.get('review_songs', ['mHO2', 'mJB0', 'mJB3']))
        fd_review_songs = set(cfg.get('finedance_review_songs', ['fd_012']))
        eval_batch = int(cfg.get('eval_batch', cfg['batch']))

        panel_summaries = {}
        for group in panels:
            if group == 'finedance_test':
                first, stop = self.load_finedance_test()
                steps = (stop - first) // self.policy.music_sample_size
            else:
                self.load_pilot_panel(group)
                stop, steps = self.stop, self.steps

            songs = sorted(self.songs)
            panel = list(product(songs, range(len(self.starts)), range(int(cfg['draws']))))
            panel_summaries[group] = {}

            for name in ['frozen'] + list(endpoints):
                if name == 'frozen':
                    self.actor.load_state_dict(frozen_sd)
                else:
                    path, checksum = endpoints[name]
                    self.actor.load_state_dict(torch.load(str(path), map_location='cpu'))
                    if checksum is not None and runtime.fingerprint(self.actor) != checksum:
                        raise ValueError(f'Actor reload checksum mismatch: {name}')

                rows = []
                for i in range(0, len(panel), eval_batch):
                    members = panel[i:i + eval_batch]
                    keep = [
                        (idx, song)
                        for idx, (song, start, draw) in enumerate(members)
                        if start == 0 and draw == 0
                        and ((group == 'reserved_test' and song in review_songs)
                             or (group == 'finedance_test' and song in fd_review_songs))
                        and (name == 'frozen' or name.endswith('-42'))
                    ]
                    _, cases, _, raw, _ = self.generate_batch(
                        members,
                        int(cfg['evaluation_seed']) + i,
                        steps=steps,
                        stop=stop,
                        training=False,
                        need_full_metrics=True,
                        return_raw=bool(keep),
                    )
                    if keep:
                        for idx, song in keep:
                            np.save(self.output / f'{group}_{song}_{name}.npy', raw[idx])
                    rows.extend(cases)

                save_json(self.output / f'{group}_{name}.json', rows)
                by_song = {s: summarize_song_cases([r for r in rows if r['song'] == s]) for s in songs}
                agg = {
                    k: float(np.mean([v[k] for v in by_song.values()]))
                    for k in by_song[songs[0]]
                    if k not in ('duplicate_pairs', 'pairs')
                }
                agg['duplicate_pairs'] = int(sum(v['duplicate_pairs'] for v in by_song.values()))
                agg['pairs'] = int(sum(v['pairs'] for v in by_song.values()))
                panel_summaries[group][name] = agg
                print(
                    f'Eval {group} {name:20s}: f1_100={agg["f1_100ms"]:.4f} f1_50={agg["f1_50ms"]:.4f} '
                    f'bas={agg["bas"]:.4f} div={agg["speed_distance"]:.3f} u4g={agg["unique_4gram_ratio"]:.3f} '
                    f'jerk={agg["rms_jerk"]:.1f} stat={agg["stationary_fraction"]:.4f} root={agg["root_travel"]:.3f}',
                    flush=True,
                )

        save_json(self.output / 'eval_summary.json', panel_summaries)
        save_json(self.output / 'complete.json', dict(panels=panels, **self.provenance))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('stage')
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--extra-ckpt', action='append', default=[], help='Optional name=path extra checkpoints to evaluate')
    args = parser.parse_args()

    extra = {}
    for item in args.extra_ckpt:
        k, v = item.split('=', 1)
        extra[k] = v

    with TemporaryDirectory() as directory:
        runner = TrackBRunner(args.config, args.root, args.stage, Path(directory), cpu=args.cpu)
        if args.stage == 'validation_eval':
            runner.evaluate_panels(['validation'], extra_checkpoints=extra)
        elif args.stage == 'locked_test_eval':
            runner.evaluate_panels(['validation', 'reserved_test', 'finedance_test'], extra_checkpoints=extra)
        else:
            arm, seed_str = args.stage.rsplit('-', 1)
            if arm not in runner.protocol['arms'] or int(seed_str) not in runner.protocol['seeds']:
                raise ValueError(f'Unknown training stage: {args.stage}')
            runner.train_arm(arm, int(seed_str))
