"""Run a declared repeatability batch from an immutable source snapshot.

    python -m gesture.experiment_batch prepare --spec benchmarks/asl_detection/repeatability.json --out runs/asl_detection/training/repeatability
    python -m gesture.experiment_batch launch --out runs/asl_detection/training/repeatability

Each job trains, selects its checkpoint/thresholds on validation, then evaluates test
without retuning. Live reporting and presentation changes do not alter executing code.
"""
import argparse
import dataclasses
import datetime as dt
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import torch

from gesture.config import ASL_DIR, ASL_SOURCE_SPLITS, ASL_VALIDATION_STREAMS, IPN_DIR, REPO_ROOT
from gesture.data.audit import digest, json_text
from gesture.encoder.controlled import FrozenSamplerFactory
from gesture.encoder.models import settings_type
from gesture.encoder.settings import EncoderSettings
from gesture.encoder.train import TrainSettings, _tuples, git_state, load_checkpoint, train


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json_text(value))
    temporary.replace(path)


def settings_for(plan, architecture):
    spec = plan['spec']
    definition = spec['architectures'][architecture]
    model = settings_type(definition['model_type'])(**_tuples(definition['model']))
    signs = json.loads(Path(plan['source_splits'], 'splits.json').read_text())['asl']['gestures']['train']
    return EncoderSettings(train_gestures=tuple(signs), model=model, **_tuples(spec['encoder_settings']))


def guard(out, plan):
    snapshot = out / 'source_snapshot'
    if not Path(__file__).is_relative_to(snapshot / 'src'):
        raise RuntimeError('Worker must execute its frozen source snapshot')
    for name, sha in plan['snapshot_sha256'].items():
        if digest(snapshot / name) != sha:
            raise ValueError(f'Frozen source changed: {name}')
    for split, sha in plan['suite_sha256'].items():
        if digest(Path(plan['suites'][split]) / 'suite.json') != sha:
            raise ValueError(f'{split} suite changed')


def prepare(spec_file, out):
    if out.exists():
        raise FileExistsError(out)
    spec = json.loads(spec_file.read_text())
    if not spec['jobs'] or len({j['id'] for j in spec['jobs']}) != len(spec['jobs']):
        raise ValueError('Expected uniquely named declared jobs')
    if any(not isinstance(j['seed'], int) or j['seed'] < 0 or not math.isfinite(j['weight']) or j['weight'] < 0
           or j['architecture'] not in spec['architectures'] for j in spec['jobs']):
        raise ValueError('Invalid repeatability job')
    if shutil.disk_usage(REPO_ROOT).free < 5 * 2**30:
        raise ValueError('Less than 5 GiB free')
    out.mkdir(parents=True)
    hashes = {}
    for root in (REPO_ROOT / 'src', REPO_ROOT / 'benchmarks/asl_detection'):
        for source in root.rglob('*'):
            if source.is_file() and source.suffix in ('.py', '.json', '.csv', '.txt'):
                relative = source.relative_to(REPO_ROOT)
                target = out / 'source_snapshot' / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
                hashes[str(relative)] = digest(target)
    suites = {'validation': str(ASL_VALIDATION_STREAMS),
              'test': str(REPO_ROOT / 'runs/asl_detection/test/streams')}
    plan = {'created_utc': now(), 'git': git_state(), 'repo_root': str(REPO_ROOT), 'spec': spec,
            'source_splits': str(out / 'source_snapshot/benchmarks/asl_detection/source_splits'),
            'data_dirs': {'asl': str(ASL_DIR), 'ipn': str(IPN_DIR)}, 'suites': suites,
            'suite_sha256': {k: digest(Path(v) / 'suite.json') for k, v in suites.items()},
            'validation_output': str(REPO_ROOT / 'runs/asl_detection/validation/evaluations/repeatability'),
            'test_output': str(REPO_ROOT / 'runs/asl_detection/test/evaluations/repeatability'),
            'snapshot_sha256': hashes}
    atomic_json(out / 'plan.json', plan)
    atomic_json(out / 'status.json', {'status': 'prepared', 'jobs': [dict(j, status='queued') for j in spec['jobs']]})
    return plan


def preflight(out, plan):
    from gesture.encoder.sampler import RecordingPool
    import numpy as np
    dirs = {k: Path(v) for k, v in plan['data_dirs'].items()}
    sources = Path(plan['source_splits'])
    checked = 0
    seeds = sorted({j['seed'] for j in plan['spec']['jobs']})
    for seed in seeds:
        samplers = []
        for architecture in ('conv', 'dual_shape'):
            settings = settings_for(plan, architecture)
            pool = RecordingPool(settings, data_dirs=dirs)
            samplers.append(FrozenSamplerFactory(sources, 'nog')(pool, pool.training(), settings, seed))
        for _ in range(8):
            a, b = (sampler.sample() for sampler in samplers)
            assert a.support_sources == b.support_sources and a.query_sources == b.query_sources
            assert a.background_sources == b.background_sources
            for field in ('support', 'query', 'background', 'support_mask', 'query_mask', 'background_mask'):
                np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
            checked += 1
        del samplers, pool
    for architecture in ('conv', 'dual_shape'):
        run = out / 'preflight' / architecture
        model = train(settings_for(plan, architecture),
                      TrainSettings(steps=100, validate_every=100, seed=1, background_weight=.3), run,
                      data_dirs=dirs, device=torch.device('mps'), sampler_factory=FrozenSamplerFactory(sources, 'nog'),
                      run_metadata={'purpose': 'preflight only'})
        restored, _ = load_checkpoint(run / 'step_00100.pt')
        for a, b in zip(model.parameters(), restored.parameters()):
            torch.testing.assert_close(a.detach().cpu(), b)
        del model, restored
        torch.mps.empty_cache()
    atomic_json(out / 'preflight.json', {'passed': True, 'matched_episodes': checked,
                                       'seeds_checked': seeds, 'finished_utc': now()})


def run_job(out, plan, job):
    from gesture.synthetic_suite_detection import evaluate_suite
    from gesture.test_detection import export_thresholds, evaluate_test_suite
    sources = Path(plan['source_splits'])
    dirs = {k: Path(v) for k, v in plan['data_dirs'].items()}
    run = out / 'models' / job['id']
    train(settings_for(plan, job['architecture']),
          TrainSettings(steps=plan['spec']['steps'], seed=job['seed'], background_weight=job['weight']), run,
          data_dirs=dirs, device=torch.device('mps'), sampler_factory=FrozenSamplerFactory(sources, 'nog'),
          run_metadata={'source_revision': plan['git']['commit'], 'source_snapshot': str(out / 'source_snapshot'), 'job': job})
    guard(out, plan)
    validation = Path(plan['validation_output']) / job['id']
    first = plan['spec']['jobs'][0]['id']
    evaluate_suite(Path(plan['suites']['validation']), validation, run, sources, data_dirs=dirs,
                   device=torch.device('mps'), dtw_from=None if job['id'] == first else Path(plan['validation_output']) / first)
    certificate = out / 'thresholds' / (job['id'] + '.json')
    export_thresholds(run, validation, certificate, Path(plan['suites']['validation']), sources)
    evaluate_test_suite(Path(plan['suites']['test']), Path(plan['test_output']) / job['id'], run, certificate,
                        sources, data_dirs=dirs, device=torch.device('mps'),
                        dtw_from=None if job['id'] == first else Path(plan['test_output']) / first)
    guard(out, plan)


def worker(out):
    plan = json.loads((out / 'plan.json').read_text())
    guard(out, plan)
    if not torch.backends.mps.is_available():
        raise RuntimeError('Apple GPU unavailable')
    state = {'status': 'preflight', 'pid': os.getpid(), 'started_utc': now(),
             'jobs': [dict(j, status='queued') for j in plan['spec']['jobs']]}
    (out / 'logs').mkdir()
    atomic_json(out / 'status.json', state)
    awake = subprocess.Popen(['/usr/bin/caffeinate', '-i', '-w', str(os.getpid())], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        with (out / 'logs/preflight.log').open('w') as log:
            subprocess.run([sys.executable, '-u', '-m', 'gesture.experiment_batch', 'preflight', '--out', str(out)],
                           cwd=plan['repo_root'], stdout=log, stderr=subprocess.STDOUT, check=True)
        for job in state['jobs']:
            if (out / 'STOP').exists():
                job['status'] = 'skipped'
                continue
            job.update(status='running', started_utc=now())
            state.update(status='running', updated_utc=now())
            atomic_json(out / 'status.json', state)
            started = time.monotonic()
            with (out / 'logs' / (job['id'] + '.log')).open('x') as log:
                subprocess.run([sys.executable, '-u', '-m', 'gesture.experiment_batch', 'job', '--out', str(out), '--job', job['id']],
                               cwd=plan['repo_root'], stdout=log, stderr=subprocess.STDOUT, check=True)
            job.update(status='complete', finished_utc=now(), seconds=time.monotonic() - started)
            state['updated_utc'] = now()
            atomic_json(out / 'status.json', state)
        state.update(status='complete' if all(j['status'] == 'complete' for j in state['jobs']) else 'stopped', finished_utc=now())
    except BaseException as exc:
        state.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        for job in state['jobs']:
            if job['status'] == 'running':
                job['status'] = 'failed'
        traceback.print_exc()
    finally:
        state['updated_utc'] = now()
        atomic_json(out / 'status.json', state)
        awake.terminate()


def launch(out):
    if (out / 'launch.json').exists():
        raise FileExistsError('Batch already launched')
    env = dict(os.environ, PYTHONPATH=str(out / 'source_snapshot/src'), PYTHONUNBUFFERED='1',
               MPLCONFIGDIR=str(out / 'cache/matplotlib'))
    with (out / 'runner.log').open('x') as log:
        proc = subprocess.Popen([sys.executable, '-u', '-m', 'gesture.experiment_batch', 'worker', '--out', str(out)],
                                cwd=REPO_ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True, env=env)
    atomic_json(out / 'launch.json', {'pid': proc.pid, 'launched_utc': now()})
    return proc.pid


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('action', choices=('prepare', 'launch', 'worker', 'preflight', 'job', 'status'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--spec', type=Path)
    parser.add_argument('--job')
    args = parser.parse_args()
    out = args.out.resolve()
    if args.action == 'prepare':
        prepare(args.spec, out)
    elif args.action == 'launch':
        print('Launched PID', launch(out))
    elif args.action == 'worker':
        worker(out)
    elif args.action == 'status':
        print((out / 'status.json').read_text())
    else:
        plan = json.loads((out / 'plan.json').read_text())
        guard(out, plan)
        if args.action == 'preflight':
            preflight(out, plan)
        else:
            run_job(out, plan, next(j for j in plan['spec']['jobs'] if j['id'] == args.job))


if __name__ == '__main__':
    main()
