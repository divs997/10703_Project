"""Record what the overfit control cost, from Modal's own billing report (not from the launch reservations).

Writes reports/overfit_control/billing.json: every billing row of the app `bailandopp-overfit-control`, their sum,
and the launch ledgers under runs/overfit_control/ for cross-checking. The workspace also hosts unrelated apps,
so rows are filtered by app description. Modal's report can lag the last hour of usage: rerun after the jobs end.

python scripts/overfit_control_billing.py [--start 2026-12-02]
"""
import argparse
from datetime import datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
APP = 'bailandopp-overfit-control'
OUT = ROOT/'reports/overfit_control/billing.json'


def report(args):
    done = subprocess.run(['modal', 'billing', 'report']+args+['--json'], capture_output=True, text=True)
    return json.loads(done.stdout) if done.returncode == 0 and done.stdout.strip().startswith('[') else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--start', default='2026-12-02')
    args = p.parse_args()
    # Full past days come from --start/--end (end exclusive); the current, incomplete UTC day only from --for today.
    today = datetime.now(timezone.utc).strftime('%Y-%m-%d')
    rows = report(['--for', 'today'])
    source = 'modal billing report --for today (UTC day %s)' % today
    if rows is None:
        raise SystemExit('Modal billing report failed')
    if args.start < today:
        past = report(['--start', args.start, '--end', today])
        if past is None:
            raise SystemExit('Modal billing report failed for the past days')
        rows, source = past+rows, 'modal billing report --start %s --end %s, plus --for today' % (args.start, today)
    mine = [r for r in rows if r.get('description') == APP]
    total = sum(Decimal(r['cost']) for r in mine)
    ledgers = []
    for path in sorted((ROOT/'runs/overfit_control').glob('modal_launch_*.json')):
        led = json.loads(path.read_text())
        ledgers.append(dict(file=path.name, app_id=led['app_id'], smoke=led['smoke'], reserved_usd=round(led['reserved_usd'], 4),
                            cap_usd=led['cap_usd'], jobs={k: {f: v[f] for f in ('rounds', 'timeout', 'seconds', 'usd', 'error') if f in v}
                                                          for k, v in led['jobs'].items()}))
    runs = sorted({k for led in ledgers if not led['smoke'] for k in led['jobs']})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(
        queried_utc=datetime.now(timezone.utc).isoformat(), source=source, app=APP,
        app_ids=sorted({r['object_id'] for r in mine}), all_resources_usd=str(total), runs=len(runs), run_names=runs,
        reserved_usd=round(sum(led['reserved_usd'] for led in ledgers), 2),
        note='Billed cost of every launch of the app, including two one-round smoke tests and one evaluation-only relaunch '
             'after the study2-settings primary arm hit its time limit during evaluation.',
        rows=mine, launches=ledgers), indent=2)+'\n')
    print('%s: $%s over %d billing rows, %d runs; reserved $%.2f' % (APP, total, len(mine), len(runs),
                                                                    sum(led['reserved_usd'] for led in ledgers)))


if __name__ == '__main__':
    main()
