"""Launch or retrieve the separately authorized, bounded continuation."""
import argparse
import ast
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import modal

if Path('/root/project').exists():
    sys.path.insert(0, '/root/project')

from infra.modal_app import RETRIES, image
from scripts.longer_beats_protocol import CONFIGS, ROOT, configs, digest, read, stages

app = modal.App('bailandopp-longer-beats')
volume = modal.Volume.from_name('bailandopp-batch01')
LOCAL_RUNS = ROOT / 'runs/longer_beats'


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


WORKER_BUDGET = read(ROOT / 'configs' / CONFIGS['continuation'])['budget']


@app.function(image=image, gpu='T4', cpu=2, memory=8192,
              timeout=WORKER_BUDGET['training_stage_timeout_seconds'],
              startup_timeout=WORKER_BUDGET['worker_startup_timeout_seconds'],
              scaledown_window=WORKER_BUDGET['worker_idle_timeout_seconds'],
              retries=RETRIES, max_containers=1, volumes={'/vol': volume})
def worker(run_id: str, stage: str, attempt: int) -> int:
    volume.reload()
    root = Path('/vol/runs') / run_id
    directory = root / stage / f'attempt-{attempt}'
    directory.mkdir(parents=True, exist_ok=False)
    command = ['/opt/legacy/bin/python', '-u', '-m', 'scripts.run_longer_beats_gpu',
               str(root), stage, str(attempt)]
    with (directory / 'legacy_cuda.log').open('x') as log:
        volume.commit()
        with subprocess.Popen(command, cwd='/root/project', stdout=subprocess.PIPE,
                              stdin=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              env={**os.environ, 'LONGER_BEATS_VOLUME_BARRIER': '1'}) as process:
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line.rstrip(), flush=True)
                if line.startswith('Durable '):
                    volume.commit()
                    process.stdin.write('committed\n')
                    process.stdin.flush()
            code = process.wait()
    volume.commit()
    return code


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def modal_cli(*args):
    return subprocess.check_output(['modal', *args], text=True, timeout=60)


def rates():
    workspace = re.search(r'Workspace:\s+(\S+)', modal_cli('token', 'info'))
    if workspace is None or workspace[1] != 'zhengfel':
        raise ValueError('The active profile must belong to Modal workspace zhengfel')
    usage = json.loads(modal_cli('billing', 'summary', '--for', 'this month', '--json'))
    listed = json.loads(modal_cli('billing', 'rates', '--json'))
    values = {key: Decimal(listed[key]) for key in (
        'gpu_hour_cost_t4', 'cpu_hour_cost', 'mem_gib_hour_cost',
        'volume_storage_gib_month_cost', 'egress_gib_cost')}
    if 'metered_cost' not in usage or any(not v.is_finite() or v < 0 for v in values.values()):
        raise ValueError('Modal did not return valid workspace billing and rates')
    return values


def hourly_compute(values):
    return values['gpu_hour_cost_t4'] + 2 * values['cpu_hour_cost'] + 8 * values['mem_gib_hour_cost']


def maximum_seconds(experiment):
    plan = stages(experiment)
    return sum(plan.values()) + max(plan.values()) * experiment['budget']['maximum_manual_recoveries']


def reserved_seconds(experiment):
    budget = experiment['budget']
    overhead = budget['worker_startup_timeout_seconds'] + budget['worker_idle_timeout_seconds']
    return maximum_seconds(experiment) + overhead * (len(stages(experiment)) + budget['maximum_manual_recoveries'])


def stage_inputs(run_id, split):
    remote = f'runs/{run_id}'
    paths = [(ROOT / 'configs' / file, f'{remote}/{key}.json') for key, file in CONFIGS.items()]
    for pair in split['pairs']:
        path = ROOT / pair['external_features']
        if digest(path) != pair['external_features_sha256']:
            raise ValueError(f'Feature hash mismatch for {path}')
        paths.append((path, f"{remote}/features/{pair['song_id']}.json"))
    with volume.batch_upload() as upload:
        for path, destination in paths:
            upload.put_file(path, destination)


def retrieve(run, stage, number):
    remote = f'runs/{run.name}/{stage}/attempt-{number}'
    local = run / stage / f'attempt-{number}'
    local.mkdir(parents=True, exist_ok=True)
    names = [Path(entry.path).name for entry in volume.listdir(remote)]
    for name in sorted(names, key=lambda name: (name == 'summary.json', name)):
        if name.endswith(('.json', '.log')) or (name.startswith('clip_') and name.endswith('.npy')):
            target = local / name
            temporary = target.with_suffix('.download')
            with temporary.open('wb') as out:
                for chunk in volume.read_file(f'{remote}/{name}'):
                    out.write(chunk)
            temporary.replace(target)


def recovery_reservation(plan, entries, overrides):
    last_attempt = {entry['stage']: entry for entry in entries}
    remaining = {}
    for stage, timeout in plan.items():
        last = last_attempt.get(stage)
        if last is None:
            remaining[f'{stage}/1'] = timeout
        elif last['status'] == 'failed':
            remaining[f"{stage}/{last['attempt'] + 1}"] = timeout
    if overrides.keys() - remaining.keys():
        raise ValueError('A timeout override must apply to an unsubmitted attempt')
    remaining.update(overrides)
    return sum(entry['timeout_seconds'] for entry in entries) + sum(remaining.values())


def verify_recovery_source(run, previous, current, retry_setup=False):
    controller = 'infra/modal_longer_beats.py'
    gpu_worker = 'scripts/run_longer_beats_gpu.py'
    expected_changes = {controller, gpu_worker} if retry_setup else {controller}
    if previous.keys() != current.keys() or {k for k in previous if previous[k] != current[k]} != expected_changes:
        raise ValueError('Unexpected execution source changes')
    snapshot = run / ('controller_before_setup_fix.py' if retry_setup else 'controller_at_launch.py')
    if digest(snapshot) != previous[controller]:
        raise ValueError('Original controller snapshot differs from the launch ledger')

    def worker_definition(path):
        node, = (n for n in ast.parse(path.read_text()).body
                 if isinstance(n, ast.FunctionDef) and n.name == 'worker')
        return ast.dump(node)

    if worker_definition(snapshot) != worker_definition(ROOT / controller):
        raise ValueError('Recovery would change the Modal worker definition')
    if retry_setup:
        prior_gpu = run / 'gpu_worker_before_setup_fix.py'
        if digest(prior_gpu) != previous[gpu_worker]:
            raise ValueError('GPU worker snapshot differs from the launch ledger')

        def experiment_definitions(path):
            source = path.read_text().replace('if self.attempt == 2:', 'if self.attempt > 1:')
            tree = ast.parse(source)
            methods = [m for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'Continuation'
                       for m in node.body if isinstance(m, ast.FunctionDef)
                       and m.name not in {'__init__', 'completed'}]
            functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
            return [ast.dump(n) for n in (*functions, *methods)]

        if experiment_definitions(prior_gpu) != experiment_definitions(ROOT / gpu_worker):
            raise ValueError('The setup fix would change scientific execution')


def interrupted_during_overlay_setup(run, attempt):
    if attempt['attempt'] != 2 or attempt.get('exit_code') != 1:
        return False
    path = run / attempt['stage'] / 'attempt-2'
    return ({file.name for file in path.iterdir()} == {'legacy_cuda.log'}
            and 'Refusing to replace non-file overlay entry' in (path / 'legacy_cuda.log').read_text()
            and 'Durable ' not in (path / 'legacy_cuda.log').read_text())


def launch(run, ledger, experiment, recovery, retry_setup=False):
    plan = stages(experiment)
    ledger_path = run / 'launch.json'
    entries = ledger['attempts']
    deadline = datetime.fromisoformat(ledger['deadline_utc'])
    for stage, timeout in plan.items():
        attempts = [entry for entry in entries if entry['stage'] == stage]
        if attempts and attempts[-1]['status'] == 'completed':
            finished = attempts[-1]
            summary = run / stage / f"attempt-{finished['attempt']}" / 'summary.json'
            if not summary.exists():
                retrieve(run, stage, finished['attempt'])
            record = read(summary)
            if record['continuation_sha256'] != ledger['continuation_sha256'] or record['stage'] != stage:
                raise ValueError(f'Unverified summary for {stage}')
            continue
        if attempts and attempts[-1]['status'] == 'failed':
            recoveries = sum(entry['attempt'] == 2 for entry in entries)
            can_retry_setup = retry_setup and interrupted_during_overlay_setup(run, attempts[-1])
            if not recovery or (recoveries >= experiment['budget']['maximum_manual_recoveries'] and not can_retry_setup):
                raise SystemExit(f'{stage} failed. Evidence is under {run}.')
            recovery = False
            retry_setup = False
        if not attempts or attempts[-1]['status'] == 'failed':
            number = len(attempts) + 1
            timeout = ledger.get('attempt_timeouts', {}).get(f'{stage}/{number}', timeout)
            if (deadline - datetime.now(timezone.utc)).total_seconds() < timeout:
                raise SystemExit('The remaining overnight window cannot accommodate the next full stage timeout.')
            if sum(entry['timeout_seconds'] for entry in entries) + timeout > maximum_seconds(experiment):
                raise ValueError('Reserved worker time would exceed the cap')
            attempt = dict(stage=stage, attempt=number, app_id=app.app_id,
                           submitted_at=utc_now(), timeout_seconds=timeout, status='pending')
            entries.append(attempt)
            write(ledger_path, ledger)
            call = worker.with_options(timeout=timeout).spawn(run.name, stage, attempt['attempt'])
            attempt['call_id'] = call.object_id
            write(ledger_path, ledger)
        else:
            attempt = attempts[-1]
            if 'call_id' not in attempt:
                raise SystemExit('Submission status is unknown. Reconcile the recorded app before any retry.')
            call = modal.FunctionCall.from_id(attempt['call_id'])

        try:
            code = call.get(timeout=max(0, (deadline - datetime.now(timezone.utc)).total_seconds()))
        except (modal.exception.FunctionTimeoutError, modal.exception.InputCancellation) as error:
            attempt['exit_reason'] = type(error).__name__
        except (TimeoutError, modal.exception.TimeoutError):
            call.cancel(terminate_containers=True)
            attempt['exit_reason'] = 'overnight_window_elapsed'
        else:
            attempt['exit_code'] = code
        attempt['finished_observed_at'] = utc_now()
        attempt['status'] = 'completed' if attempt.get('exit_code') == 0 else 'failed'
        write(ledger_path, ledger)
        retrieve(run, stage, attempt['attempt'])
        if attempt['status'] == 'failed':
            raise SystemExit(f'{stage} failed. Saved available evidence under {run}.')
        summary = read(run / stage / f"attempt-{attempt['attempt']}" / 'summary.json')
        if summary['continuation_sha256'] != ledger['continuation_sha256'] or summary['stage'] != stage:
            raise ValueError(f'Unverified summary for {stage}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--approved-cap-usd', type=Decimal)
    parser.add_argument('--run-id')
    parser.add_argument('--recover', action='store_true', help='Allow one manual recovery of the first failed stage')
    parser.add_argument('--retry-setup', action='store_true', help='Retry a recovery interrupted in legacy import setup')
    parser.add_argument('--attempt-timeout', action='append', default=[], metavar='STAGE/ATTEMPT=SECONDS')
    parser.add_argument('--recovery-window-minutes', type=int)
    parser.add_argument('--retrieve', action='store_true', help='Read recorded attempts without launching workers')
    args = parser.parse_args()
    experiment, _, split, config_hash = configs(ROOT / 'configs')
    budget = experiment['budget']
    cap = Decimal(str(budget['compute_cap_usd']))
    if args.plan:
        reference_rate = Decimal(str(budget['reference_rate_usd_per_worker_hour']))
        seconds = reserved_seconds(experiment)
        print(json.dumps(dict(stages=stages(experiment), maximum_stage_seconds=maximum_seconds(experiment),
              maximum_reserved_worker_seconds=seconds,
              worst_case_compute_usd=str(seconds * reference_rate / 3600), compute_cap_usd=str(cap)),
              indent=2))
        return
    if args.run_id and not re.fullmatch(r'longbeats-\d{8}T\d{12}Z', args.run_id):
        parser.error('Invalid continuation run ID')
    if (args.retrieve or args.recover) and not args.run_id:
        parser.error('Retrieval and recovery require an existing --run-id')
    if (args.attempt_timeout or args.recovery_window_minutes is not None or args.retry_setup) and not args.recover:
        parser.error('Operational overrides require --recover')
    if args.recovery_window_minutes is not None and not 1 <= args.recovery_window_minutes <= 480:
        parser.error('Recovery window must be between 1 and 480 minutes')
    overrides = {}
    for arg in args.attempt_timeout:
        match = re.fullmatch(r'([a-z0-9-]+/[123])=(\d+)', arg)
        if match is None or not 1 <= int(match[2]) <= 3600 or match[1] in overrides:
            parser.error('Supply distinct attempt timeouts as STAGE/ATTEMPT=SECONDS, up to 3600 seconds')
        overrides[match[1]] = int(match[2])
    run = LOCAL_RUNS / (args.run_id or 'longbeats-' +
                        datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    if args.retrieve:
        for attempt in read(run / 'launch.json')['attempts']:
            retrieve(run, attempt['stage'], attempt['attempt'])
        return

    approved = args.approved_cap_usd
    if approved is None or not approved.is_finite() or approved < cap:
        parser.error(f'Launching requires explicit authorization for the ${cap:.2f} compute cap')
    current_rates = rates()
    hourly = hourly_compute(current_rates)
    if reserved_seconds(experiment) * hourly / 3600 > cap:
        raise SystemExit('Current Modal compute rates exceed the frozen cap')
    upstream = ROOT / 'third_party/Bailando'
    revision = subprocess.check_output(['git', '-C', str(upstream), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(upstream), 'status', '--porcelain',
                                     '--untracked-files=no'], text=True)
    if revision != experiment['upstream_commit'] or dirty:
        raise ValueError('Upstream checkout must match the pinned revision')
    tracked = ('infra/modal_longer_beats.py', 'infra/modal_app.py', 'scripts/run_longer_beats_gpu.py',
               'scripts/longer_beats_protocol.py', 'scripts/longer_beats_metrics.py')
    source_hashes = {name: digest(ROOT / name) for name in tracked}
    if not args.run_id:
        run.mkdir(parents=True, exist_ok=False)
    with (run / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = run / 'launch.json'
        if args.run_id:
            ledger = read(path)
            if ledger['continuation_sha256'] != config_hash:
                raise ValueError('Configuration changed since the run was staged')
            if ledger['source_sha256'] != source_hashes:
                if not args.recover or not overrides:
                    raise ValueError('Execution code changed since the run was staged')
                verify_recovery_source(run, ledger['source_sha256'], source_hashes, args.retry_setup)
                ledger.setdefault('controller_revisions', []).append(
                    dict(at=utc_now(), previous_source_sha256=ledger['source_sha256'], attempt_timeouts=overrides))
                ledger['source_sha256'] = source_hashes
            if overrides:
                if args.retry_setup and not interrupted_during_overlay_setup(run, ledger['attempts'][-1]):
                    raise ValueError('There is no verified setup-only failure to retry')
                effective = {k: v for k, v in ledger.get('attempt_timeouts', {}).items()
                             if k not in {f"{e['stage']}/{e['attempt']}" for e in ledger['attempts']}}
                effective.update(overrides)
                total = recovery_reservation(stages(experiment), ledger['attempts'], effective)
                if total > maximum_seconds(experiment):
                    raise ValueError('Operational overrides exceed the original reserved stage seconds')
                if args.retry_setup:
                    overhead = budget['worker_startup_timeout_seconds'] + budget['worker_idle_timeout_seconds']
                    calls = len(stages(experiment)) + budget['maximum_manual_recoveries'] + 1
                    if (total + overhead * calls) * hourly / 3600 > cap:
                        raise ValueError('Setup retry exceeds the approved compute cap')
                ledger.setdefault('attempt_timeouts', {}).update(overrides)
        else:
            ledger = dict(run_id=run.name, continuation_sha256=config_hash, source_sha256=source_hashes,
                          compute_cap_usd=str(cap), created_at=utc_now(), attempts=[])
            stage_inputs(run.name, split)
        if not args.run_id or args.recover:
            window = args.recovery_window_minutes * 60 if args.recovery_window_minutes else budget['overnight_window_seconds']
            ledger['deadline_utc'] = (datetime.now(timezone.utc) + timedelta(
                seconds=window)).isoformat()
        ledger['latest_rates'] = {key: str(value) for key, value in current_rates.items()}
        write(path, ledger)
        print(f'Run ID {run.name}. Controller ledger {path}', flush=True)
        with app.run(detach=True):
            launch(run, ledger, experiment, args.recover, args.retry_setup)


if __name__ == '__main__':
    main()
