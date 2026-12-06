"""Check every statistic cited in the final poster and paper against the verified artifacts under reports/.

    /Users/zhengfeili/opt/anaconda3/bin/conda run -n 10703 python scripts/verify_final_numbers.py

Three checks, each of which fails the run (exit code 1) if violated:

1. REQUIRED. Each headline claim is recomputed from the CSV / JSON sources and its exact printed value must
   appear in every document that is supposed to carry it.
2. TRACEABLE. Every decimal number, percentage and dollar amount in the documents must trace, at its printed
   precision, to (A) one of the statistics the deliverables are meant to cite (the CITED registry below, a
   few hundred named values from scripts.final_data.headline()), or (K) a declared constant (a hyper-parameter
   or definition, listed with its origin). A number that matches only (A2) some other headline statistic, (B)
   a numeric cell of a source file, or (C) the prose of a study report still passes, and is listed for review
   by hand. Anything else is untraced and fails.
3. SUPERSEDED. Values from the locked 3-draw panels, which the 16-draw CRN diagnostics overturned, may appear
   only in a passage that labels them as 3-draw / superseded results. Known superseded claims phrased in words
   are rejected outright.

Matching in check 2 is by value. The report prints how likely a random wrong three-decimal number is to
slip through the CITED registry, so the strength of that check is stated rather than assumed. Checks 1 and 3
are exact. `--selftest` corrupts copies of the documents and confirms each check fires.

A summary is written to final_deliverables/number_verification.txt.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import final_data as fd  # noqa: E402

H = fd.headline()
OUT = fd.OUT
DOCS = {
    'poster_md': OUT / 'poster/poster_layout_and_content.md',
    'pitch_md': OUT / 'poster/presentation_pitch_and_qa.md',
    'poster_tex': OUT / 'poster/poster.tex',
    'poster_v2_tex': OUT / 'poster/poster_v2.tex',      # simplified 40 x 30 in poster; most of its numbers are in figures
    'paper_tex': OUT / 'paper/main.tex',
    'report_tex': OUT / 'report/main.tex',             # 9-page NeurIPS-format final report; same claims as the paper
}
TABLES = sorted((OUT / 'tables').glob('*.tex'))
REPORT_PROSE = ['SYNTHESIS_AND_NEXT_STEPS.md', 'diagnostics/REPORT.md', 'test_time_search/REPORT.md',
                'expert_iteration/REPORT.md', 'musicality_rl/REPORT.md', 'track_b/REPORT.md', 'track_a/study2/REPORT.md',
                'bc_pilot/REPORT.md', 'rl_vs_search/REPORT.md', 'overfit_control/REPORT.md']

# Hyper-parameters and definitions that are not measurements. value -> where it comes from.
CONSTANTS = {
    0.7: 'verifier weight on F1@100 (configs/tts_locked.json)', 0.3: 'verifier weight on BAS; KL coefficient of ppo_causal_kl3',
    0.5: 'weights inside the causal local reward; PLV weight in the musicality score', 0.25: 'penalty in the causal local reward; DPO composite weight on BAS',
    0.995: 'GAE gamma (track_b); provisional-vs-final score correlation at margin 40 (tts report)', 0.97: 'GAE lambda (track_b)',
    0.2: 'PPO clip epsilon (track_a study2)', 0.03: 'PPO target-KL stop (track_a study2)', 1.0: 'gradient clip / temperature',
    0.65: 'DPO composite weight on F1@100 (track_b)', 0.10: 'DPO composite weight on F1@50 (track_b)',
    0.45: 'rhythm-curation threshold on demo F1@100 (track_b)', 0.07: 'musicality score scale for the beat term',
    0.068: 'musicality score scale for accent', 0.046: 'musicality score scale for PLV', 0.15: 'winner-NLL weight in DPO objectives',
    0.02: 'beta_KL of the selected ExIt-SFT configuration', 0.0: 'exact-zero verification outcomes', 0.001: 'p-value reporting floor',
}
PERCENT_CONSTANTS = {95: 'confidence level', 100: 'reference level', 60: '"about 60%": the 61% / 57% detector transfer, rounded',
                     40: '"about 40%": complement of the detector transfer', 99: 'next-token accuracy of the ExIt students (expert_iteration report)'}

# (claim, headline key, decimals, signed, documents that must state it)
ALL = ('poster_md', 'pitch_md', 'poster_tex', 'paper_tex')
ALL2 = ALL + ('poster_v2_tex',)
REQUIRED = [
    ('SMC-8 F1@100, AIST++', 'tts.smc8.aist.f1', 3, False, ALL2),
    ('SMC-8 F1@100, FineDance-12', 'tts.smc8.fd.f1', 3, False, ALL),
    ('Frozen N=1 F1@100 in the search protocol, AIST++', 'tts.n1.aist.f1', 3, False, ALL),
    ('Frozen N=1 F1@100 in the search protocol, FineDance-12', 'tts.n1.fd.f1', 3, False, ALL),
    # the poster states these two in its generated scoreboard table, so poster.tex's own wording is not required to
    ('SMC-8 gain over plain sampling, AIST++', 'tts.smc8.aist.d_f1', 3, True, ('poster_md', 'paper_tex')),
    ('SMC-8 gain over plain sampling, FineDance-12', 'tts.smc8.fd.d_f1', 3, True, ('poster_md', 'paper_tex')),
    ('Human raw-mocap F1@100', 'human_raw.aist.f1', 3, False, ALL2),
    ('Random-phase floor (Frozen phase null)', 'frozen.aist.null', 3, False, ALL),
    ('Largest F1 - null among trained N=1 policies', 'n1.aist.max_gain', 3, False, ALL),
    ('Human phase-locking over 105 clips', 'human_vq.adapt.gain', 3, False, ALL),
    ('ExIt-SFT head, seen-song F1 - null', 'exit_sft_head.seen.gain', 3, True, ALL),
    ('ExIt-SFT music_trans+LoRA, seen-song F1 - null', 'exit_sft_repr.seen.gain', 3, True, ('poster_md', 'pitch_md', 'poster_tex', 'paper_tex')),
    ('Decoder receptive field (frames)', 'decoder.receptive_frames', 0, False, ALL),
    ('Causal delay (frames)', 'decoder.delay_frames', 0, False, ALL),
    ('Human accent coupling (VQ)', 'accent.human_vq', 3, False, ALL),
    ('mt_mus_demo accent gain on FineDance', 'mus.mt_mus_demo.fd.accent', 3, True, ALL),
    ('mt_mus_demo accent p-value', 'mus.mt_mus_demo.fd.accent.p', 3, False, ALL),
    ('BC FineDance F1 gain', 'bc_only.fd.f1.delta', 3, True, ALL),
    ('BC FineDance p-value', 'bc_only.fd.f1.p', 3, False, ALL),
    ('Spearman rho, FineDance gain vs human NLL', 'corr.fd.nll.rho', 2, False, ('poster_md', 'pitch_md', 'poster_tex', 'paper_tex')),
    ('Total compute (USD)', 'ledger.total', 2, False, ALL),
    ('SMC-8 GPU seconds per dance', 'tts.smc8.aist.gpu_s', 1, False, ALL2),
    ('Lookahead vs strict-causal SMC, AIST++', 'tts.look_vs_strict.aist', 3, True, ('poster_md', 'pitch_md', 'poster_tex', 'paper_tex')),
    ('Accent metric effect size on held-out humans (VQ)', 'accent.heldout.vq.d', 2, False, ('pitch_md', 'paper_tex')),
    ('AWR FineDance F1 gain', 'awr_expanded.fd.f1.delta', 3, True, ('paper_tex',)),
    ('SMC-16 F1@100, AIST++', 'tts.smc16.aist.f1', 3, False, ('poster_md', 'paper_tex')),
    ('Strict-causal SMC-8 F1@100, AIST++', 'tts.smc8_strict.aist.f1', 3, False, ('pitch_md', 'paper_tex')),
    ('SMC-8 teacher buffer F1 - null', 'exit.teacher.gain', 3, True, ('pitch_md', 'paper_tex')),
    ('Alt-detector transfer, AIST++ (%)', 'tts.smc8.aist.alt_transfer', -2, False, ('pitch_md', 'paper_tex')),
    ('Demo-only share of the accent gain (%)', 'mus.demo_share', -2, False, ('paper_tex',)),
    # why Best-of-N works and RL does not (reports/rl_vs_search); carried by the Q&A sheet
    ('Between-draw SD of Frozen F1@100, AIST++', 'rlvs.aist.sd_within', 3, False, ('pitch_md',)),
    ('Best-of-8 gain predicted from sampling noise, AIST++', 'rlvs.aist.bon8.pred', 3, True, ('pitch_md',)),
    ('PPO in-sample gain on training songs', 'rlvs.ppo.gain', 3, True, ('pitch_md',)),
    ('Best-of-8 headroom inside PPO training batches', 'rlvs.ppo.headroom', 3, True, ('pitch_md',)),
    ('PPO share of the in-batch best-of-8 headroom (%)', 'rlvs.ppo.share', -2, False, ('pitch_md',)),
    # single-context PPO overfit control (reports/overfit_control)
    ('Single-context PPO, study2 settings: F1 on its training context', 'oc.study2.late_f1', 3, False, ('pitch_md', 'paper_tex')),
    ('Single-context PPO, study2 settings: beat-lock gain', 'oc.study2.gain', 3, True, ('pitch_md', 'paper_tex')),
    ('Single-context PPO, unanchored: F1 on its training context', 'oc.loose.late_f1', 3, False, ('pitch_md', 'paper_tex')),
    ('Unanchored single-context policy under a 250 ms music delay', 'oc.loose.delay_f1', 3, False, ('pitch_md', 'paper_tex')),
    ('Unanchored single-context policy on held-out songs', 'oc.loose.heldout_gain', 3, True, ('pitch_md', 'paper_tex')),
]
REQUIRED = [(c, k, d, sg, docs + ('report_tex',) if 'paper_tex' in docs else docs) for c, k, d, sg, docs in REQUIRED]
WINS = [('SMC-8 wins on AIST++', 'tts.smc8.aist.wins', 'tts.smc8.aist.n', ALL + ('report_tex',)),
        ('SMC-8 wins on FineDance-12', 'tts.smc8.fd.wins', 'tts.smc8.fd.n', ALL + ('report_tex',))]

_P = r'(bc_only|ppo_causal_kl3|dpo_gated|dpo_curated_demos|awr_expanded)'
_E = r'(frozen|exit_(sft|dpo)_(head|repr))'
CITED = [re.compile(pattern) for pattern in (
    rf'^(human_raw|human_vq|frozen|{_P})\.aist\.(f1|null|gain|shift250)$', r'^n1\.aist\.max_(gain|f1)$',
    r'^human_vq\.adapt\.(gain|gain_p)$', r'^human_raw\.aist\.gain_p$', r'^vq\.(event_shift_ms|event_within_50ms|adapt\.f1_cost)$',
    r'^frozen\.fd\.(f1|panel_shift)$', rf'^{_P}\.(aist|fd)\.f1\.(delta|p)$', rf'^{_P}\.fd\.f1\.mean$', r'^bc_only\.aist\.swap$',
    rf'^{_P}\.aist\.(speed_pct|pose_pct|shape_pct)$', r'^rl\.aist\.(speed|pose)_pct_(min|max)$',
    r'^corr\.fd\.(nll|kl)\.(rho|p)$', rf'^({_P}|exit_sft_(head|repr))\.(dnll|kl_seq)$',
    r'^tts\.(n1|bon8|bon16|smc4|smc8|smc16|smc8_strict)\.(aist|fd)\.(f1|f1_50|alt|gpu_s|d_f1|d_f1_lo|d_f1_hi|d_alt|d_f1_50)$',
    r'^tts\.(n1|bon8|bon16|smc4|smc8|smc16|smc8_strict)\.aist\.speed$', r'^tts\.(n1|smc8)\.aist\.jerk$',
    r'^tts\.smc8\.(aist|fd)\.(alt_transfer|cost_ratio)$', r'^tts\.smc8\.aist\.d_speed$',
    r'^tts\.(look_vs_strict|smc8_vs_bon8|dpo_stack|dpo_n1|div_vs_smc8)\.(aist|fd)$',
    r'^exit\.teacher\.(f1|gain|logp_gap)$', rf'^{_E}\.seen\.(gain|gain_lo|gain_hi|shift250)$', rf'^{_E}\.unseen\.shift250$',
    rf'^{_E}\.(aist|fd)\.crn_(f1|gain)$', r'^exit_(sft|dpo)_(head|repr)\.(aist|fd)\.crn_(delta|delta_p)$',
    r'^exit43\.sft_head\.(seen|aist|fd)\.gain$',
    r'^accent\.(human_raw|human_vq|frozen|bc_only|awr_expanded|dpo_gated|gap)$', r'^accent\.heldout\.(raw|vq)\.(d|p)$',
    r'^mus\.mt_mus_demo\.(fd|aist)\.accent(\.lo|\.hi|\.p)?$', r'^mus\.mt_demo_only\.fd\.accent$', r'^mus\.(demo_share|gap_closed)$',
    r'^mus\.dpo_effect\.fd\.accent(\.p)?$', r'^ledger\.', r'^decoder\.', r'^smc\.', r'^rlvs\.',
    r'^oc\.(primary\.frozen_f1|cost_usd)$',
    r'^oc\.study2\.(late_f1|late_null|gain|gain_lo|gain_hi|songs_gain_(min|max|mean)|k8_gain|k8_heldout_gain|heldout_gain)$',
    r'^oc\.loose\.(late_f1|seed2_late_f1|songs_gain_(min|max)|delay_f1|delay_f1_vs_delayed|other_gain|heldout_gain)$',
)]


def cited(key):
    return any(pattern.search(key) for pattern in CITED)


SUPERSEDED_MARKERS = ('3-draw', '3 draws', 'three draws', 'three samples', 'locked', 'superseded', 'sampling noise', 'mid-project',
                      'midpoint', 'illusion')
SUPERSEDED_PHRASES = [r'close[sd]? 40', r'40\s*(-|to)+\s*50\s*%? of the (human )?gap', r'surpass(es|ed)? (the )?BC', r'diversity paradox',
                      r'best (Track A/B )?trade-?off', r'recommended\)', r'DPO (beats|outperforms) PPO',
                      r'uniquely transfers?', r'dpo_gated[^.]{0,40}drops? on FineDance']


# ---------------------------------------------------------------------------------------------------------------
def normalise(text, kind):
    """Plain text with LaTeX layout numbers removed and signs / dashes unified."""
    if kind == 'tex':
        if '\\begin{document}' in text:
            text = text.split('\\begin{document}', 1)[1]
        text = re.sub(r'\\begin\{verbatim\}.*?\\end\{verbatim\}', ' ', text, flags=re.S)
        text = re.sub(r'(?<!\\)%.*', '', text)
        text = re.sub(r'\\(includegraphics|fontsize|vspace|hspace|setlength|raisebox|rule)\*?(\[[^\]]*\])?(\{[^{}]*\})+', ' ', text)
        text = re.sub(r'-?\d*\.?\d+\s*\\(textwidth|linewidth|paperwidth|columnwidth)', ' ', text)
        text = re.sub(r'-?\d+(\.\d+)?\s*(pt|em|ex|cm|mm|in)\b', ' ', text)
        text = re.sub(r'\\begin\{(column|minipage|tabular)\}(\[[^\]]*\])?\{[^{}]*(\{[^{}]*\}[^{}]*)*\}', ' ', text)
        text = re.sub(r'\\(ref|label|cite[tp]?|input)\{[^{}]*\}', ' ', text)
        text = text.replace('{-}', '-').replace('{=}', '=').replace('\\$', 'USD').replace('\\%', '%').replace('\\,', ' ')
        text = text.replace('$+$', '+').replace('$-$', '-').replace('\\rightarrow', ' to ').replace('\\ge', '>=').replace('\\le', '<=')
        text = text.replace('\\mathbf', '').replace('\\textbf', '').replace('\\key', '')
        text = text.replace('$', '').replace('{', '').replace('}', '')
        text = re.sub(r'(\d)--(\d)', r'\1 to \2', text)
    else:
        text = re.sub(r'## Canvas and system.*?(?=\n## )', '\n', text, flags=re.S)      # paper size, grid, type sizes
        text = text.replace('$', 'USD')
    for a, b in (('\u2212', '-'), ('\u2013', ' to '), ('\u2014', ' '), ('\u2192', ' to '), ('\u00d7', 'x'), ('\u00b7', ' ')):
        text = text.replace(a, b)
    return text


TOKEN = re.compile(r'(?<![\w.])(USD)?([+\-]?)(\d+\.\d+|\d+(?=%))(%?)')


def tokens(text):
    for m in TOKEN.finditer(text):
        dollars, sign, digits, percent = m.groups()
        decimals = len(digits.split('.')[1]) if '.' in digits else 0
        yield dict(raw=m.group(0), value=float(digits), decimals=decimals, percent=bool(percent), dollars=bool(dollars),
                   start=m.start())


def close(value, target, decimals):
    return abs(abs(value) - abs(target)) <= 0.5 * 10 ** (-decimals) + 1e-9


def numeric_cells():
    """Every number in the source CSV / JSON files (tier B)."""
    values = []

    def walk(obj):
        if isinstance(obj, bool):
            return
        if isinstance(obj, (int, float)):
            values.append(float(obj))
        elif isinstance(obj, dict):
            for v in obj.values():
                walk(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                walk(v)
        elif isinstance(obj, str):
            try:
                walk(json.loads(obj))
            except (ValueError, TypeError):
                pass

    for key, rel in fd.SOURCES.items():
        if rel.endswith('.csv'):
            walk(fd.table(key))
        elif rel.endswith('.json'):
            walk(fd.blob(key))
    return [v for v in values if v == v]


def prose_numbers():
    """Decimal strings written in the authoritative study reports (tier C)."""
    seen = set()
    for rel in REPORT_PROSE:
        text = normalise((fd.REPORTS / rel).read_text(), 'md')
        for tok in tokens(text):
            seen.add((round(tok['value'], 6), tok['decimals']))
    return seen


def paragraphs(text):
    return [p for p in re.split(r'\n\s*\n', text) if p.strip()]


def slip_through(pool, decimals=3, top=0.7):
    """Share of all `decimals`-place values in [0, top) that match some value of `pool`: the chance that a random
    wrong number of that precision would be accepted by value matching."""
    grid = [i / 10 ** decimals for i in range(int(top * 10 ** decimals))]
    return sum(any(close(t, v, decimals) for v in pool) for t in grid) / len(grid)


def main(overrides=None, quiet=False):
    current = {k: v for k, v in H.items() if '.aist3.' not in k and '.fd3.' not in k}
    registry = {k: v for k, v in current.items() if cited(k)}
    superseded = {k: v for k, v in H.items() if '.aist3.' in k or '.fd3.' in k}
    cells = numeric_cells()
    prose = prose_numbers()
    failures, lines = [], []

    documents = {}
    for name, path in DOCS.items():
        raw = (overrides or {}).get(name) or path.read_text()
        documents[name] = normalise(raw, 'tex' if path.suffix == '.tex' else 'md')
    table_text = {t.name: normalise(t.read_text(), 'tex') for t in TABLES}
    own = dict(documents)        # check 1 reads each document's own wording, not the generated tables
    # tables are \input into the paper and poster, so check 2 scans their content with those documents
    documents['paper_tex'] += '\n\n' + '\n\n'.join(table_text[n] for n in table_text if n != 'tab_poster_master.tex')
    documents['report_tex'] += '\n\n' + '\n\n'.join(table_text[n] for n in table_text if n != 'tab_poster_master.tex')
    documents['poster_tex'] += '\n\n' + table_text.get('tab_poster_master.tex', '')

    # ---- 1. required claims -------------------------------------------------------------------------------------
    lines.append('== 1. Required headline claims ==')
    for claim, key, decimals, signed, docs in REQUIRED:
        value = H[key]
        if decimals == 0:
            expected = [f'{int(round(value))}']
        elif decimals < 0:
            expected = [f'{round(100 * value):.0f}%']
        else:
            body = f'{abs(value):.{decimals}f}'
            expected = [('+' if value >= 0 else '-') + body] if signed else [body]
        for doc in docs:
            ok = any(re.search(r'(?<![\d.])' + re.escape(e) + r'(?!\d)', own[doc]) for e in expected)
            if not ok:
                failures.append(f'REQUIRED  {doc}: "{claim}" should appear as {expected[0]} (source {key} = {value:.6g})')
        lines.append(f'  {claim:58s} {expected[0]:>9s}  <- {key}')
    for claim, win_key, n_key, docs in WINS:
        wins, n = int(H[win_key]), int(H[n_key])
        for doc in docs:
            if not re.search(rf'(?<!\d){wins}\s*(/|of)\s*{n}(?!\d)', own[doc]):
                failures.append(f'REQUIRED  {doc}: "{claim}" should appear as {wins}/{n}')
        lines.append(f'  {claim:58s} {wins}/{n:<7d}  <- {win_key}')

    # ---- 2. traceability + 3. superseded values -----------------------------------------------------------------
    lines.append('')
    lines.append('== 2. Traceability of every decimal, percentage and dollar amount ==')
    weak = []
    for name, text in documents.items():
        counts = dict(A=0, A2=0, B=0, C=0, K=0, S=0, U=0)
        for para in paragraphs(text):
            flagged = any(marker in para.lower() for marker in SUPERSEDED_MARKERS)
            for tok in tokens(para):
                value, d = tok['value'], tok['decimals']
                if tok['percent']:
                    as_percent = lambda group: ([100 * v for v in group.values() if abs(v) <= 1.5]      # noqa: E731
                                                + [v for k, v in group.items() if '_pct' in k])
                    pool_cited, pool_now = as_percent(registry), as_percent(current)
                    pool_old = [v for k, v in superseded.items() if '_pct' in k]
                    constant = int(value) in PERCENT_CONSTANTS and d == 0
                else:
                    pool_cited, pool_now = registry.values(), current.values()
                    pool_old = [v for k, v in superseded.items() if '_pct' not in k]
                    constant = any(abs(value - c) < 1e-12 for c in CONSTANTS)
                in_cited = any(close(value, v, d) for v in pool_cited)
                in_now = in_cited or any(close(value, v, d) for v in pool_now)
                in_old = any(close(value, v, d) for v in pool_old)
                context = ' '.join(para[max(0, tok['start'] - 45):tok['start'] + 30].split())
                if in_old and not in_now and not constant:
                    if flagged:
                        counts['S'] += 1
                    else:
                        failures.append(f'SUPERSEDED  {name}: {tok["raw"]} is a locked 3-draw value used without a 3-draw label: "...{context}..."')
                    continue
                if in_cited:
                    counts['A'] += 1
                elif constant:
                    counts['K'] += 1
                elif in_now:
                    counts['A2'] += 1
                    weak.append(f'  [A2] {name}: {tok["raw"]}   "...{context}..."')
                elif any(close(value, c, d) for c in cells) or (tok['percent'] and any(close(value, 100 * c, d) for c in cells if abs(c) <= 1.5)):
                    counts['B'] += 1
                    weak.append(f'  [B] {name}: {tok["raw"]}   "...{context}..."')
                elif (round(value, 6), d) in prose:
                    counts['C'] += 1
                    weak.append(f'  [C] {name}: {tok["raw"]}   "...{context}..."')
                else:
                    counts['U'] += 1
                    failures.append(f'UNTRACED  {name}: {tok["raw"]} matches nothing under reports/: "...{context}..."')
        total = sum(counts.values())
        lines.append(f'  {name:11s} {total:4d} numbers:  cited statistic {counts["A"]:4d} | constant {counts["K"]:3d} | labelled 3-draw {counts["S"]:2d} '
                     f'| review: other statistic {counts["A2"]:3d}, source cell {counts["B"]:3d}, report prose {counts["C"]:3d} | untraced {counts["U"]:2d}')
        for pattern in SUPERSEDED_PHRASES:
            hit = re.search(pattern, text, flags=re.I)
            if hit:
                failures.append(f'SUPERSEDED  {name}: phrase matching /{pattern}/ presents an overturned claim: "{hit.group(0)}"')

    # ---- deliverable inventory ------------------------------------------------------------------------------------
    lines.append('')
    lines.append('== 3. Deliverable inventory ==')
    expected_files = [OUT / f'figures/fig{i}_{n}.{ext}' for i, n in enumerate(
        ('method_overview', 'evaluation_illusion_and_ceiling', 'exit_generalization_bottleneck', 'smc_scaling_and_guardrails',
         'musicality_and_ood_mechanism', 'hypothesis_elimination_summary'), start=1) for ext in ('png', 'pdf')]
    expected_files += [OUT / 'poster/poster.pdf', OUT / 'poster/poster_preview.png', OUT / 'paper/main.pdf', OUT / 'paper/references.bib']
    for path in expected_files:
        if not path.exists():
            failures.append(f'MISSING  {path.relative_to(fd.ROOT)}')
    for built, source in ((OUT / 'poster/poster.pdf', DOCS['poster_tex']), (OUT / 'paper/main.pdf', DOCS['paper_tex']),
                           (OUT / 'report/main.pdf', DOCS['report_tex'])):
        if built.exists() and built.stat().st_mtime < source.stat().st_mtime:
            lines.append(f'  note: {built.name} is older than {source.name}; recompile')
    lines.append(f'  {len(expected_files)} expected files checked')
    ledger_rows, total = fd.compute_ledger()
    if abs(sum(v for _, v in ledger_rows) - total) > 0.005:
        failures.append(f'LEDGER  phases sum to {sum(v for _, v in ledger_rows):.2f}, synthesis total is {total:.2f}')
    lines.append(f'  compute ledger: {len(ledger_rows)} phases sum to ${sum(v for _, v in ledger_rows):.2f} (stated total ${total:.2f})')

    lines.append('')
    lines.append(f'Strength of value matching: the CITED registry holds {len(registry)} statistics; a random wrong 3-decimal number in '
                 f'[0, 0.7) would match one of them {100 * slip_through(registry.values()):.0f}% of the time '
                 f'(all {len(current)} headline statistics: {100 * slip_through(current.values()):.0f}%).')
    lines.append('')
    lines.append(f'== Numbers outside the CITED registry, traced by value to another statistic [A2], a source cell [B] or report '
                 f'prose [C] ({len(weak)}); review by hand ==')
    lines.extend(weak)
    lines.append('')
    lines.append('== Declared constants ==')
    lines.extend(f'  {c:g}: {why}' for c, why in CONSTANTS.items())
    lines.extend(f'  {c}%: {why}' for c, why in PERCENT_CONSTANTS.items())
    lines.append('')
    if failures:
        lines.append(f'FAILED: {len(failures)} problem(s)')
        lines.extend('  ' + f for f in failures)
    else:
        lines.append('PASSED: all required claims present, every number traced, no unlabelled superseded value.')
    report = '\n'.join(lines) + '\n'
    if quiet:
        return failures
    (OUT / 'number_verification.txt').write_text(report)
    print(report)
    return 1 if failures else 0


def selftest():
    """Corrupt copies of the documents (never the files) and confirm each check notices."""
    paper, poster = DOCS['paper_tex'].read_text(), DOCS['poster_md'].read_text()
    smc = f'{H["tts.smc8.aist.f1"]:.3f}'
    cases = [
        ('a required headline value changed everywhere', 'REQUIRED', {'paper_tex': paper.replace(smc, '0.652')}),
        ('an invented number', 'UNTRACED', {'paper_tex': paper.replace('\\section{Introduction}', '\\section{Introduction}\nThe score was 0.9137.')}),
        ('a locked 3-draw value presented as a result', 'SUPERSEDED',
         {'poster_md': poster + f'\n\nOnline DPO reaches {H["dpo_gated.aist3.f1"]:.4f} F1@100 on AIST++.\n'}),
        ('an overturned claim in words', 'SUPERSEDED', {'poster_md': poster + '\n\nDPO closes 40 to 50% of the gap to humans.\n'}),
        ('a win count changed', 'REQUIRED', {'poster_md': poster.replace('8/8', '7/8')}),
    ]
    ok = True
    for label, kind, overrides in cases:
        caught = [f for f in main(overrides, quiet=True) if f.startswith(kind)]
        print(f'  {"caught" if caught else "MISSED":7s} {kind:10s} {label}')
        ok &= bool(caught)
    clean = main(quiet=True)
    print(f'  {"clean" if not clean else "DIRTY":7s} unmodified documents: {len(clean)} failure(s)')
    return 0 if ok and not clean else 1


if __name__ == '__main__':
    sys.exit(selftest() if '--selftest' in sys.argv else main())
