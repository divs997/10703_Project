"""Read-only access to the verified artifacts under reports/ for the final deliverables.

Everything the final figures, tables, poster and paper cite is looked up here, straight from the CSV / JSON
files that the individual studies wrote. Nothing in this module writes under reports/, runs/ or configs/.

`headline()` returns the named statistics the poster and paper quote. `scripts/final_figures.py`,
`scripts/final_tables.py` and `scripts/verify_final_numbers.py` all read the same dictionary, so a figure
annotation, a table cell and a sentence in the paper cannot drift apart.

No pandas dependency: the 10703 environment ships numpy / scipy / matplotlib only.
"""
from __future__ import annotations

import csv
import json
import re
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports'
OUT = ROOT / 'final_deliverables'

# Every file the final deliverables read. The verifier treats numeric cells of these files as traceable sources.
SOURCES = {
    'oracle': 'diagnostics/q1_oracle_ceiling.csv',
    'high_draw': 'diagnostics/q5_high_draw_cis.csv',
    'music_causality': 'diagnostics/q2_music_causality.csv',
    'music_contrasts': 'diagnostics/q2_contrasts.csv',
    'diversity': 'diagnostics/q4_diversity.csv',
    'diversity_contrasts': 'diagnostics/q4_contrasts.csv',
    'kl_endpoints': 'diagnostics/q5_kl_by_endpoint.csv',
    'syn_endpoints': 'diagnostics/synthesis_endpoints.csv',
    'syn_corr': 'diagnostics/synthesis_correlations.csv',
    'diag_summary': 'diagnostics/summary.json',
    'track_b': 'track_b/summary.json',
    'track_b_cpu': 'track_b/cpu_verification.json',
    'track_a2_endpoints': 'track_a/study2/by_endpoint.csv',
    'track_a2_cpu': 'track_a/study2/cpu_checks.json',
    'tts': 'test_time_search/results.csv',
    'tts_pairs': 'test_time_search/paired_differences.csv',
    'tts_null': 'test_time_search/phase_null.csv',
    'tts_summary': 'test_time_search/summary.json',
    'exit_main': 'expert_iteration/main_table.csv',
    'exit_main_contrasts': 'expert_iteration/main_contrasts.csv',
    'exit_train': 'expert_iteration/train_songs_diag.csv',
    'exit_train_contrasts': 'expert_iteration/train_songs_contrasts.csv',
    'exit_causal': 'expert_iteration/causal_music.csv',
    'exit_causal_contrasts': 'expert_iteration/causal_contrasts.csv',
    'exit_buffer': 'expert_iteration/buffer_audit_summary.csv',
    'exit_buffer_contrasts': 'expert_iteration/buffer_audit_contrasts.csv',
    'exit_kl': 'expert_iteration/kl_anatomy.csv',
    'exit_diversity': 'expert_iteration/diversity.csv',
    'exit_ledger': 'expert_iteration/compute_ledger.csv',
    'exit43_main': 'expert_iteration/seed43/main_table.csv',
    'exit43_train': 'expert_iteration/seed43/train_songs_diag.csv',
    'exit43_causal': 'expert_iteration/seed43/causal_music.csv',
    'mus_humans': 'musicality_rl/phase1_human_vs_models.csv',
    'mus_heldout': 'musicality_rl/phase1_heldout_confirmation.csv',
    'mus_controls': 'musicality_rl/phase1_adversarial_controls.csv',
    'mus_final': 'musicality_rl/final/paired_vs_frozen.csv',
    'mus_ablation': 'musicality_rl/ablation/paired_vs_frozen.csv',
    'mus_dpo_effect': 'musicality_rl/ablation/contrast_dpo_effect.csv',
    'rl_vs_search': 'rl_vs_search/summary.json',
    'overfit_control': 'overfit_control/headline.json',
    'synthesis_md': 'SYNTHESIS_AND_NEXT_STEPS.md',
}
CONFIG_TTS = ROOT / 'configs/tts_locked.json'


def _cell(value):
    if value is None or value == '':
        return None
    try:
        return float(value)
    except ValueError:
        return value


@lru_cache(maxsize=None)
def table(key):
    """CSV as a tuple of dict rows; numeric cells become floats, empty cells None."""
    with (REPORTS / SOURCES[key]).open(newline='') as handle:
        return tuple({k: _cell(v) for k, v in row.items()} for row in csv.DictReader(handle))


@lru_cache(maxsize=None)
def blob(key):
    return json.loads((REPORTS / SOURCES[key]).read_text())


def find(key, **match):
    """The single row of a CSV whose columns equal `match`."""
    hits = [r for r in table(key) if all(r.get(k) == v for k, v in match.items())]
    if len(hits) > 1 and all(r == hits[0] for r in hits):     # some CSVs repeat an identical contrast row
        hits = hits[:1]
    if len(hits) != 1:
        raise KeyError(f'{SOURCES[key]}: expected one row for {match}, found {len(hits)}')
    return hits[0]


def tts_row(panel, policy, method, key):
    """results.csv stores the nested Best-of-N subset size / SMC output kind in `key` (float or text)."""
    hits = [r for r in table('tts') if r['panel'] == panel and r['policy'] == policy and r['method'] == method
            and (r['key'] == key or str(r['key']) == str(key))]
    if len(hits) != 1:
        raise KeyError(f'results.csv: {panel}/{policy}/{method}/{key} -> {len(hits)} rows')
    return hits[0]


def tts_pair(panel, a, b, metric):
    return find('tts_pairs', panel=panel, a=a, b=b, metric=metric)


def smc_config(name='smc8'):
    """Locked SMC hyper-parameters, read from the frozen config (never typed into a figure)."""
    stages = json.loads(CONFIG_TTS.read_text())['stages']
    for stage in stages.values():
        for method in stage.get('methods', []):
            if method.get('name') == name:
                return method
    raise KeyError(name)


def compute_ledger():
    """(phase, usd) rows and the grand total, parsed from the synthesis ledger table."""
    text = (REPORTS / SOURCES['synthesis_md']).read_text()
    section = text.split('## 4. Complete Compute Ledger')[1].split('## 5.')[0]
    rows, total = [], None
    for line in section.splitlines():
        cells = [c.strip() for c in line.strip().strip('|').split('|')]
        if len(cells) < 2:
            continue
        amount = re.fullmatch(r'\**\$([0-9]+\.[0-9]{2})\**', cells[1])
        if not amount:
            continue
        if 'Grand Total' in cells[0]:
            total = float(amount.group(1))
        else:
            rows.append((cells[0], float(amount.group(1))))
    return rows, total


POLICIES_N1 = ('bc_only', 'ppo_causal_kl3', 'dpo_gated', 'dpo_curated_demos', 'awr_expanded')
POLICY_LABEL = {
    'human_raw': 'Human (raw mocap)', 'human_vq': 'Human (VQ recon)', 'frozen': 'Frozen Bailando++',
    'bc_only': 'BC only', 'ppo_causal_kl3': 'PPO + causal RLOO', 'dpo_gated': 'Online DPO (gated)',
    'dpo_curated_demos': 'DPO + curated demos', 'awr_expanded': 'AWR + causal GAE',
    'exit_sft_head': 'ExIt-SFT (gpt_head)', 'exit_sft_repr': 'ExIt-SFT (music_trans + LoRA)',
    'exit_dpo_head': 'ExIt-DPO (gpt_head)', 'exit_dpo_repr': 'ExIt-DPO (music_trans + LoRA)',
}
PANELS = {'aist': 'reserved_test', 'fd': 'finedance_test'}
EXIT_PANEL = {'aist': 'AIST++ reserved_test', 'fd': 'FineDance-12'}
# Locked 3-draw arm names in reports/track_b/summary.json.
TRACK_B_ARM = {'bc_only': 'bc_pilot', 'dpo_gated': 'dpo_gated', 'dpo_curated_demos': 'dpo_curated_demos',
               'awr_expanded': 'awr_expanded'}


def three_draw(policy, panel='reserved_test'):
    """Locked 3-draw (superseded) F1@100 and speed_distance for a policy, plus the matched Frozen values."""
    if policy == 'ppo_causal_kl3':
        ends = [r for r in table('track_a2_endpoints') if r['panel'] == panel]
        seeds = [r for r in ends if str(r['policy']).startswith('ppo_causal_kl3-')]
        frozen = next(r for r in ends if r['policy'] == 'frozen')
        f1 = sum(r['f1_100ms'] for r in seeds) / len(seeds)
        div = sum(r['speed_distance'] for r in seeds) / len(seeds)
        return dict(f1=f1, speed=div, frozen_f1=frozen['f1_100ms'], frozen_speed=frozen['speed_distance'])
    arms = blob('track_b')['arms'][panel]
    arm, frozen = arms[TRACK_B_ARM[policy]], arms['frozen']
    return dict(f1=arm['f1_100ms'], speed=arm['speed_distance'], frozen_f1=frozen['f1_100ms'],
                frozen_speed=frozen['speed_distance'])


@lru_cache(maxsize=None)
def headline():
    """Named statistics quoted by the poster and paper. Values are unrounded; formatting is the caller's job."""
    h = {}

    # ---- measurement: humans, phase null, 16-draw CRN ------------------------------------------------------
    for entity in ('human_raw', 'human_vq', 'frozen') + POLICIES_N1:
        row = find('oracle', panel='reserved_test', entity=entity)
        h[f'{entity}.aist.f1'] = row['f1_100ms']
        h[f'{entity}.aist.null'] = row['phase_null_f1_100']
        h[f'{entity}.aist.gain'] = row['phase_lock_gain']
        h[f'{entity}.aist.f1_50'] = row['f1_50ms']
        h[f'{entity}.aist.bas'] = row['bas']
        h[f'{entity}.aist.jerk'] = row['rms_jerk']
        h[f'{entity}.aist.events'] = row['events_per_s']
    h['n1.aist.max_gain'] = max(h[f'{p}.aist.gain'] for p in POLICIES_N1)
    h['n1.aist.max_f1'] = max(h[f'{p}.aist.f1'] for p in POLICIES_N1)
    q1 = blob('diag_summary')['q1']
    g105 = q1['adaptation_vq_gain_over_null']
    h['human_vq.adapt.gain'] = g105['delta']
    h['human_vq.adapt.gain_lo'], h['human_vq.adapt.gain_hi'] = g105['ci_lo'], g105['ci_hi']
    h['human_vq.adapt.gain_p'] = g105['p_signflip']
    h['human_vq.adapt.n_pos'], h['human_vq.adapt.n'] = g105['n_positive'], g105['n_units']
    song = q1['adaptation_vq_gain_over_null_song_level']
    h['human_vq.adapt.song_gain'] = song['delta']
    h['human_vq.adapt.song_n_pos'], h['human_vq.adapt.song_n'] = song['n_positive'], song['n_units']
    h['human_raw.aist.gain_p'] = q1['test_raw_gain_over_null']['p_signflip']
    h['vq.event_shift_frames'] = q1['event_displacement_median_abs_frames']
    h['vq.event_shift_ms'] = q1['event_displacement_median_abs_frames'] * 1000 / 60
    h['vq.event_within_50ms'] = q1['event_within_50ms']
    h['vq.event_within_100ms'] = q1['event_within_100ms']
    h['vq.adapt.f1_cost'] = q1['adaptation_vq_loss']
    h['vq.test.f1_cost'] = q1['test_vq_loss']
    h['vq.adapt.corr'] = q1['adaptation_raw_vq_corr']
    h['frozen.fd.f1'] = find('high_draw', panel='finedance_test', policy='bc_only', metric='f1_100ms')['frozen_mean']
    for policy in POLICIES_N1:
        for tag, panel in PANELS.items():
            for metric, short in (('f1_100ms', 'f1'), ('bas', 'bas'), ('f1_50ms', 'f1_50')):
                row = find('high_draw', panel=panel, policy=policy, metric=metric)
                stem = f'{policy}.{tag}.{short}'
                if tag == 'fd' or short != 'f1':
                    h[f'{stem}.mean' if short == 'f1' else f'{stem}_mean'] = row['policy_mean']
                h[f'{stem}.delta'], h[f'{stem}.lo'], h[f'{stem}.hi'] = row['delta'], row['ci_lo'], row['ci_hi']
                h[f'{stem}.p'] = row['p_signflip']
                h[f'{stem}.n_pos'], h[f'{stem}.n'] = row['n_positive'], row['n_units']
        cz = find('music_causality', policy=policy)
        h[f'{policy}.aist.shift250'] = cz['rt_matched:f1_100ms'] - cz['rt_shift250:f1_100ms']
        h[f'{policy}.aist.swap'] = cz['rt_matched:f1_100ms'] - cz['rt_swap:f1_100ms']
    fz = find('music_causality', policy='frozen')
    h['frozen.aist.shift250'] = fz['rt_matched:f1_100ms'] - fz['rt_shift250:f1_100ms']
    h['frozen.aist.swap'] = fz['rt_matched:f1_100ms'] - fz['rt_swap:f1_100ms']

    # ---- the 3-draw illusion ---------------------------------------------------------------------------------
    for policy in POLICIES_N1:
        t = three_draw(policy)
        h[f'{policy}.aist3.f1'] = t['f1']
        h[f'{policy}.aist3.delta'] = t['f1'] - t['frozen_f1']
        h[f'{policy}.aist3.speed'] = t['speed']
        h[f'{policy}.aist3.speed_pct'] = 100 * t['speed'] / t['frozen_speed']
        h[f'{policy}.aist.speed_pct'] = find('diversity', policy=policy)['speed_distance_pct_frozen']
        h[f'{policy}.aist.pose_pct'] = find('diversity', policy=policy)['pose_l2_pct_frozen']
        h[f'{policy}.aist.shape_pct'] = find('diversity', policy=policy)['speed_distance_shape_pct_frozen']
        h[f'{policy}.aist.spread_pct'] = find('diversity', policy=policy)['mean_speed_spread_pct_frozen']
    h['frozen.aist3.f1'] = three_draw('dpo_gated')['frozen_f1']
    h['frozen.aist3.speed'] = three_draw('dpo_gated')['frozen_speed']
    h['frozen.fd3.f1'] = three_draw('dpo_gated', 'finedance_test')['frozen_f1']
    h['awr_expanded.fd3.f1'] = three_draw('awr_expanded', 'finedance_test')['f1']
    h['frozen.fd.panel_shift'] = h['frozen.fd3.f1'] - h['frozen.fd.f1']     # same policy, 3-draw panel vs 16-draw CRN
    h['dpo_gated.fd3.f1'] = three_draw('dpo_gated', 'finedance_test')['f1']
    rl = [p for p in POLICIES_N1 if p != 'bc_only']
    h['rl.aist.speed_pct_min'] = min(h[f'{p}.aist.speed_pct'] for p in rl)
    h['rl.aist.speed_pct_max'] = max(h[f'{p}.aist.speed_pct'] for p in rl)
    h['rl.aist.pose_pct_min'] = min(h[f'{p}.aist.pose_pct'] for p in rl)
    h['rl.aist.pose_pct_max'] = max(h[f'{p}.aist.pose_pct'] for p in rl)
    h['n1.aist3.speed_pct_min'] = min(h[f'{p}.aist3.speed_pct'] for p in POLICIES_N1)

    # ---- FineDance mechanism --------------------------------------------------------------------------------
    for x, tag in (('human_dnll_test', 'nll'), ('kl_rev_seq_nats', 'kl'), ('delta_entropy', 'entropy')):
        row = find('syn_corr', x=x, y='d_f1_fd')
        h[f'corr.fd.{tag}.rho'], h[f'corr.fd.{tag}.p'], h[f'corr.fd.{tag}.n'] = row['spearman_rho'], row['p'], row['n']
    for policy in POLICIES_N1:
        ends = [r for r in table('syn_endpoints') if r['policy'] == policy]
        h[f'{policy}.dnll'] = sum(r['human_dnll_test'] for r in ends) / len(ends)
        h[f'{policy}.kl_seq'] = sum(r['kl_rev_seq_nats'] for r in ends) / len(ends)

    # ---- test-time search ------------------------------------------------------------------------------------
    arms = {'n1': ('bon16', 1), 'bon2': ('bon16', 2), 'bon4': ('bon16', 4), 'bon8': ('bon16', 8),
            'bon16': ('bon16', 16), 'smc4': ('smc4', 'argmax'), 'smc8': ('smc8', 'argmax'),
            'smc16': ('smc16', 'argmax'), 'smc8_strict': ('smc8_causal_sys_H25', 'argmax'),
            'smc8_div': ('smc8_div', 'argmax'), 'smc8_post': ('smc8', 'posterior')}
    pair_name = {'bon2': 'Frozen BoN-2', 'bon4': 'Frozen BoN-4', 'bon8': 'Frozen BoN-8', 'bon16': 'Frozen BoN-16',
                 'smc4': 'Frozen SMC-4', 'smc8': 'Frozen SMC-8', 'smc16': 'Frozen SMC-16',
                 'smc8_strict': 'Frozen SMC-8 strict-causal (H=25)', 'smc8_div': 'Frozen SMC-8 diversity-aware',
                 'smc8_post': 'Frozen SMC-8 posterior draw'}
    fields = (('f1_100ms', 'f1'), ('f1_50ms', 'f1_50'), ('bas', 'bas'), ('alt_f1_100ms', 'alt'),
              ('normalized_bin', 'normbin'), ('speed_distance', 'speed'), ('pose_distance', 'pose'),
              ('rms_jerk', 'jerk'), ('stationary_fraction', 'stationary'), ('root_travel', 'root'),
              ('gpu_s_per_run', 'gpu_s'), ('motion_events_per_s', 'events'), ('duplicate_pairs', 'dups'),
              ('pairs', 'pairs'), ('pop_f1_100ms', 'pop_f1'))
    for tag, panel in PANELS.items():
        for arm, (method, key) in arms.items():
            row = tts_row(panel, 'frozen', method, key)
            for column, short in fields:
                h[f'tts.{arm}.{tag}.{short}'] = row[column]
            if arm in pair_name:
                for metric, short in (('f1_100ms', 'd_f1'), ('f1_50ms', 'd_f1_50'), ('alt_f1_100ms', 'd_alt'),
                                      ('speed_distance', 'd_speed'), ('pose_distance', 'd_pose'),
                                      ('rms_jerk', 'd_jerk'), ('bas', 'd_bas')):
                    try:
                        pair = tts_pair(panel, pair_name[arm], 'Frozen N=1', metric)
                    except KeyError:      # not every arm has every paired metric on file
                        continue
                    h[f'tts.{arm}.{tag}.{short}'] = pair['mean']
                    h[f'tts.{arm}.{tag}.{short}_lo'], h[f'tts.{arm}.{tag}.{short}_hi'] = pair['lo'], pair['hi']
                    if metric == 'f1_100ms':
                        h[f'tts.{arm}.{tag}.wins'], h[f'tts.{arm}.{tag}.n'] = pair['wins'], pair['n']
        h[f'tts.smc8.{tag}.alt_transfer'] = h[f'tts.smc8.{tag}.d_alt'] / h[f'tts.smc8.{tag}.d_f1']
        h[f'tts.bon8.{tag}.alt_transfer'] = h[f'tts.bon8.{tag}.d_alt'] / h[f'tts.bon8.{tag}.d_f1']
        h[f'tts.smc8.{tag}.cost_ratio'] = h[f'tts.smc8.{tag}.gpu_s'] / h[f'tts.n1.{tag}.gpu_s']
        for a, b, name in (('Frozen SMC-8', 'Frozen BoN-8', 'smc8_vs_bon8'), ('Frozen SMC-16', 'Frozen BoN-16', 'smc16_vs_bon16'),
                           ('Frozen SMC-8', 'Frozen SMC-8 strict-causal', 'look_vs_strict'),
                           ('dpo_gated SMC-8', 'Frozen SMC-8', 'dpo_stack'), ('dpo_gated N=1', 'Frozen N=1', 'dpo_n1'),
                           ('Frozen SMC-8 diversity-aware', 'Frozen SMC-8', 'div_vs_smc8')):
            pair = tts_pair(panel, a, b, 'f1_100ms')
            h[f'tts.{name}.{tag}'], h[f'tts.{name}.{tag}.lo'], h[f'tts.{name}.{tag}.hi'] = pair['mean'], pair['lo'], pair['hi']
            h[f'tts.{name}.{tag}.wins'] = pair['wins']
        h[f'tts.dpo_smc8.{tag}.f1'] = tts_row(panel, 'dpo_gated', 'smc8', 'argmax')['f1_100ms']
    latency = blob('tts_summary')['latency_single_run_s']
    h['tts.latency.n1'], h['tts.latency.bon8'], h['tts.latency.smc8'] = latency['bon1'], latency['bon8'], latency['smc8_look']
    nulls = [r for r in table('tts_null')]
    for arm, tag in (('Frozen N=1', 'n1'), ('Frozen SMC-8', 'smc8'), ('Frozen SMC-16', 'smc16'), ('Frozen BoN-8', 'bon8')):
        gains = [r['phase_lock_gain'] for r in nulls if r['arm'] == arm]
        h[f'tts.{tag}.clip_gain'] = sum(gains) / len(gains)
        h[f'tts.{tag}.clip_gain_n'] = len(gains)
    cfg = smc_config('smc8')
    h['smc.K'], h['smc.H'], h['smc.eta'], h['smc.margin'], h['smc.ess_frac'] = cfg['K'], cfg['H'], cfg['eta'], cfg['margin'], cfg['ess_frac']
    rf = set(blob('track_a2_cpu')['measured_receptive_frames'])
    if len(rf) != 1:
        raise ValueError(f'receptive-field measurements disagree: {rf}')
    h['decoder.receptive_frames'] = float(rf.pop())
    # detector delay: 1 (frame difference) + 20 (Gaussian radius, sigma 5 truncated at 4 sigma) + 1 (extremum test)
    h['decoder.detector_delay_frames'] = 22.0
    h['decoder.delay_frames'] = h['decoder.receptive_frames'] + h['decoder.detector_delay_frames']
    h['decoder.delay_s'] = h['decoder.delay_frames'] / 60
    h['decoder.delay_tokens'] = h['decoder.delay_frames'] / 8

    # ---- expert iteration -----------------------------------------------------------------------------------
    buf, bufz = find('exit_buffer', kind='smc8'), find('exit_buffer', kind='frozen_n1')
    h['exit.teacher.f1'], h['exit.teacher.null'], h['exit.teacher.gain'] = buf['f1_100ms'], buf['phase_null'], buf['phase_gain']
    h['exit.teacher.n'], h['exit.teacher.songs'] = buf['n'], buf['songs']
    h['exit.teacher.songs_above'], h['exit.teacher.traj_above'] = buf['songs_above_null'], buf['trajectories_above_null']
    h['exit.teacher.logp'], h['exit.buffer_frozen.logp'] = buf['pi0_logp_per_step'], bufz['pi0_logp_per_step']
    h['exit.buffer_frozen.f1'] = bufz['f1_100ms']
    h['exit.teacher.logp_gap'] = bufz['pi0_logp_per_step'] - buf['pi0_logp_per_step']
    for policy in ('frozen', 'exit_sft_head', 'exit_sft_repr', 'exit_dpo_head', 'exit_dpo_repr'):
        tr = find('exit_train', policy=policy)
        h[f'{policy}.seen.f1'], h[f'{policy}.seen.null'] = tr['f1_matched'], tr['phase_null']
        h[f'{policy}.seen.gain'], h[f'{policy}.seen.shift250'] = tr['phase_gain'], tr['delta_shift250']
        for contrast, short in (('train songs: F1 - phase_null', 'gain'), ('train songs: matched - shift250', 'shift250')):
            c = find('exit_train_contrasts', policy=policy, contrast=contrast)
            h[f'{policy}.seen.{short}_lo'], h[f'{policy}.seen.{short}_hi'] = c['ci_lo'], c['ci_hi']
            h[f'{policy}.seen.{short}_p'], h[f'{policy}.seen.{short}_n_pos'] = c['p_signflip'], c['n_positive']
        cm = find('exit_causal', policy=policy)
        h[f'{policy}.unseen.shift250'], h[f'{policy}.unseen.swap'] = cm['delta_shift250'], cm['delta_swap']
        c = find('exit_causal_contrasts', policy=policy, contrast='matched - shift250')
        h[f'{policy}.unseen.shift250_lo'], h[f'{policy}.unseen.shift250_hi'] = c['ci_lo'], c['ci_hi']
        h[f'{policy}.unseen.shift250_p'] = c['p_signflip']
        for tag, panel in EXIT_PANEL.items():
            m = find('exit_main', panel=panel, policy=policy)
            h[f'{policy}.{tag}.crn_f1'], h[f'{policy}.{tag}.crn_null'] = m['f1_100ms'], m['phase_null_f1_100']
            h[f'{policy}.{tag}.crn_gain'], h[f'{policy}.{tag}.crn_alt'] = m['phase_gain'], m['alt_f1_100ms']
            c = find('exit_main_contrasts', panel=panel, policy=policy, contrast='F1 - phase_null')
            h[f'{policy}.{tag}.crn_gain_lo'], h[f'{policy}.{tag}.crn_gain_hi'] = c['ci_lo'], c['ci_hi']
            h[f'{policy}.{tag}.crn_gain_p'], h[f'{policy}.{tag}.crn_gain_n_pos'] = c['p_signflip'], c['n_positive']
            if policy != 'frozen':
                c = find('exit_main_contrasts', panel=panel, policy=policy, contrast='policy - frozen', metric='f1_100ms')
                h[f'{policy}.{tag}.crn_delta'], h[f'{policy}.{tag}.crn_delta_p'] = c['delta'], c['p_signflip']
    for policy in ('exit_sft_head', 'exit_sft_repr'):
        c = find('exit_train_contrasts', policy=policy, contrast='train songs: DiD shift250 vs Frozen')
        h[f'{policy}.seen.did'], h[f'{policy}.seen.did_p'] = c['delta'], c['p_signflip']
        kl = [r for r in table('exit_kl') if r.get('policy') == policy]
        if kl:
            for column, short in (('human_dnll_test', 'dnll'), ('near_over_off', 'near_off'), ('kl_rev_seq_nats', 'kl_seq')):
                if column in kl[0] and kl[0][column] is not None:
                    h[f'{policy}.{short}'] = kl[0][column]
    h['exit.seen.recovered'] = h['exit_sft_head.seen.gain'] / h['exit.teacher.gain']
    h['exit43.sft_head.seen.gain'] = find('exit43_train', policy='exit_sft_head')['phase_gain']
    for tag, panel in EXIT_PANEL.items():
        m = find('exit43_main', panel=panel, policy='exit_sft_head')
        h[f'exit43.sft_head.{tag}.f1'], h[f'exit43.sft_head.{tag}.gain'] = m['f1_100ms'], m['phase_gain']
    h['exit43.sft_head.fd.delta'] = h['exit43.sft_head.fd.f1'] - h['frozen.fd.f1']
    h['exit.ledger.total'] = find('exit_ledger', stage='TOTAL')['billed_usd']

    # ---- musicality -----------------------------------------------------------------------------------------
    for source, tag in (('Human (raw mocap)', 'human_raw'), ('Human (VQ recon)', 'human_vq'), ('Frozen', 'frozen')):
        row = find('mus_humans', source=source)
        h[f'accent.{tag}'], h[f'accent.{tag}.null'] = row['accent_matched'], row['accent_swapped_null']
        h[f'plv.{tag}'], h[f'plv.{tag}.null'] = row['groove_plv_matched'], row['groove_plv_swapped_null']
    for label, tag in (('Track B dpo_gated', 'dpo_gated'), ('BC only', 'bc_only'), ('AWR expanded', 'awr_expanded')):
        seeds = [find('mus_humans', source=f'{label} s{s}') for s in (42, 43)]
        h[f'accent.{tag}'] = sum(r['accent_matched'] for r in seeds) / 2
        h[f'accent.{tag}.null'] = sum(r['accent_swapped_null'] for r in seeds) / 2
        h[f'plv.{tag}'] = sum(r['groove_plv_matched'] for r in seeds) / 2
    h['accent.gap'] = h['accent.human_vq'] - h['accent.frozen']
    for kind in ('raw', 'vq'):
        row = find('mus_heldout', kind=kind, variant='onset_flux|speed|0.05')
        h[f'accent.heldout.{kind}.d'], h[f'accent.heldout.{kind}.p'] = abs(row['d']), row['p']
        h[f'accent.heldout.{kind}.n_pos'] = row['n'] - row['n_pos']   # stored sign is anti-correlation
        coarse = find('mus_heldout', kind=kind, variant='rms|speed_abs|1.0')
        h[f'coarse.heldout.{kind}.d'], h[f'coarse.heldout.{kind}.p'] = coarse['d'], coarse['p']
    for key, endpoint, tag in (('mus_final', 'mt_mus_demo-pooled', 'mt_mus_demo'), ('mus_final', 'mt_mus_demo-42', 'mt_mus_demo42'),
                               ('mus_final', 'mt_mus_demo-43', 'mt_mus_demo43'),
                               ('mus_final', 'head_beat_dpo-pooled', 'head_beat_dpo'),
                               ('mus_final', 'trackb_dpo_gated-pooled', 'trackb_dpo_gated'),
                               ('mus_ablation', 'mt_demo_only-pooled', 'mt_demo_only'),
                               ('mus_ablation', 'head_mus_demo-42', 'head_mus_demo'),
                               ('mus_ablation', 'mt_musicality_dpo-42', 'mt_musicality_dpo')):
        for panel_tag, panel in PANELS.items():
            for metric, short in (('accent', 'accent'), ('dmusic_accent_vs_frozen', 'dmusic'), ('f1_100ms', 'f1'),
                                  ('rms_jerk', 'jerk'), ('stationary_fraction', 'stationary')):
                row = find(key, group=panel, endpoint=endpoint, metric=metric)
                stem = f'mus.{tag}.{panel_tag}.{short}'
                h[stem], h[f'{stem}.lo'], h[f'{stem}.hi'] = row['delta'], row['ci_lo'], row['ci_hi']
                h[f'{stem}.p'], h[f'{stem}.n_pos'], h[f'{stem}.n'] = row['p_signflip'], row['n_pos'], row['n_songs']
    h['mus.demo_share'] = h['mus.mt_demo_only.fd.accent'] / h['mus.mt_mus_demo.fd.accent']
    h['mus.gap_closed'] = h['mus.mt_mus_demo.fd.accent'] / h['accent.gap']
    eff = find('mus_dpo_effect', panel='finedance_test', contrast='mt_mus_demo - mt_demo_only (pooled s42+43)', metric='accent')
    h['mus.dpo_effect.fd.accent'], h['mus.dpo_effect.fd.accent.p'] = eff['delta'], eff['p_signflip']

    # ---- why Best-of-N works and RL does not (reports/rl_vs_search, scripts/rl_vs_search_analysis.py) ---------
    rv = blob('rl_vs_search')
    for tag in PANELS:
        bon, luck = rv['best_of_n'][tag], rv['luck'][tag]
        h[f'rlvs.{tag}.sd_within'], h[f'rlvs.{tag}.sd_between'] = bon['sd_within'], bon['sd_between']
        for row in bon['rows']:
            h[f'rlvs.{tag}.bon{row["n"]}.pred'] = row['predicted_gaussian']
            h[f'rlvs.{tag}.bon{row["n"]}.obs'] = row['observed']
            h[f'rlvs.{tag}.bon{row["n"]}.obs_share'] = row['observed'] / row['predicted_gaussian']
            if row['predicted_resampled'] is not None:
                h[f'rlvs.{tag}.bon{row["n"]}.pred_resampled'] = row['predicted_resampled']
        for column, short in (('split_half_r', 'half_r'), ('split_half_r_lo', 'half_r_lo'), ('split_half_r_hi', 'half_r_hi'),
                              ('quarter_r_mean', 'quarter_r'), ('slot_mean_f1', 'slot_f1'), ('winner_own_f1', 'winner_own'),
                              ('winner_other_songs_f1', 'winner_other'), ('any_draw_other_songs_f1', 'any_other'),
                              ('quarter_best_of_8_f1', 'quarter_bo8')):
            h[f'rlvs.{tag}.{short}'] = luck[column]
    ppo = rv['ppo_in_sample']
    for column, short in (('gain', 'gain'), ('gain_se', 'gain_se'), ('gain_runs_positive', 'runs_pos'), ('runs', 'runs'),
                          ('gain_p_ttest', 'gain_p'), ('best_of_8_headroom', 'headroom'), ('share_of_headroom', 'share'),
                          ('within_group_sd', 'sd'), ('trajectories_per_condition', 'traj_per_condition'),
                          ('last_minus_first_visit', 'last_first')):
        h[f'rlvs.ppo.{short}'] = ppo[column]
    for column, short in (('kl_seq_nats', 'kl_seq'), ('within_group_sd', 'sd'), ('gain', 'gain'), ('kl_allowed_gain', 'allowed'),
                          ('share_of_allowed', 'share_of_allowed'), ('useful_kl_nats', 'useful_kl'),
                          ('useful_kl_share', 'useful_kl_share')):
        h[f'rlvs.kl3.{short}'] = ppo['kl3'][column]
    tb = rv['track_b_training']
    for column, short in (('f1_first_third', 'f1_first'), ('f1_middle_third', 'f1_mid'), ('f1_last_third', 'f1_last'),
                          ('last_minus_first_third', 'change'), ('last_minus_first_third_se', 'change_se'),
                          ('dpo_pair_accuracy_pre_update', 'dpo_acc'), ('dpo_pair_accuracy_se', 'dpo_acc_se')):
        h[f'rlvs.trackb.{short}'] = tb[column]
    for policy in ('exit_sft_head', 'exit_sft_repr'):
        h[f'rlvs.{policy}.seen_share'] = rv['recovered'][policy]['seen_share']
        h[f'rlvs.{policy}.unseen_share'] = rv['recovered'][policy]['unseen_share']

    # ---- single-context PPO overfit control (reports/overfit_control, scripts/overfit_control_analysis.py) ----
    # study2 = study2's PPO settings unchanged; loose = no anchor, no entropy bonus, 5x learning rate.
    for key, value in blob('overfit_control').items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            h[f'oc.{key}'] = value

    # ---- compute ---------------------------------------------------------------------------------------------
    ledger, total = compute_ledger()
    h['ledger.total'] = total
    h['ledger.sum'] = sum(v for _, v in ledger)
    for name, usd in ledger:
        h[f'ledger.{re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")}'] = usd
    return h


def fmt(value, digits=3, sign=False):
    text = f'{value:+.{digits}f}' if sign else f'{value:.{digits}f}'
    return text


if __name__ == '__main__':
    stats = headline()
    OUT.mkdir(exist_ok=True)
    (OUT / 'headline_numbers.json').write_text(json.dumps(stats, indent=1, sort_keys=True) + '\n')
    print(f'{len(stats)} headline statistics -> {OUT / "headline_numbers.json"}')
    for key in ('human_raw.aist.f1', 'frozen.aist.f1', 'frozen.aist.null', 'tts.n1.aist.f1', 'tts.smc8.aist.f1',
                'tts.smc8.aist.d_f1', 'tts.n1.fd.f1', 'tts.smc8.fd.f1', 'tts.smc8.fd.d_f1', 'tts.smc8.aist.alt_transfer',
                'tts.smc8.fd.alt_transfer', 'tts.smc8.aist.gpu_s', 'exit_sft_head.seen.gain', 'exit_sft_repr.seen.gain',
                'exit_sft_head.aist.crn_gain', 'exit_sft_repr.aist.crn_gain', 'accent.human_vq', 'accent.frozen',
                'accent.heldout.vq.d', 'mus.mt_mus_demo.fd.accent', 'mus.mt_mus_demo.fd.accent.p', 'corr.fd.nll.rho',
                'corr.fd.nll.p', 'bc_only.fd.f1.delta', 'awr_expanded.fd.f1.delta', 'ledger.total', 'ledger.sum',
                'decoder.receptive_frames', 'vq.event_shift_ms', 'mus.demo_share', 'exit.seen.recovered'):
        print(f'  {key:34s} {stats[key]:.4f}')
