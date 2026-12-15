"""Check released evidence or rerun the cached-data follow-up (dry-run by default)."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone

# ROOT holds the `experiments` package (01_intrinsic/); the shared `sphere`
# package lives one level up at the repository root. Child processes run with
# cwd=ROOT and get both on PYTHONPATH.
ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = ROOT.parent
CHILD_ENV = {**os.environ, 'PYTHONPATH': os.pathsep.join(
    [str(ROOT), str(REPO_ROOT)] + ([os.environ['PYTHONPATH']] if os.environ.get('PYTHONPATH') else []))}
FOLLOWUP = ROOT / 'experiments/followup'
SEEDS = [673, 674, 675]
EDITORS = ['shared', 'adaptive-size', 'subspace4', 'subspace8', 'budget4', 'budget8']
PROBES = ['linear-probe', 'nonlinear-probe']


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def command(module, **options):
    args = [sys.executable, '-m', module]
    for key, value in options.items():
        if value is None:
            continue
        args.append('--' + key.replace('_', '-'))
        args.extend(str(v) for v in (value if isinstance(value, list) else [value]))
    return args


def verify():
    """Validate the released run ledger, not the unavailable raw training inputs."""
    with (FOLLOWUP / 'FOLLOWUP_METRICS.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    expected = set()
    for method in ['geodesic', 'addition']:
        for variant in EDITORS:
            for seed in SEEDS:
                expected.add(('depth', method, variant, str(seed)))
        for task in ['normals', 'binary']:
            for seed in SEEDS:
                expected.add((task, method, 'shared', str(seed)))
    for task in ['depth', 'normals', 'binary']:
        for variant in PROBES:
            for seed in SEEDS:
                expected.add((task, 'n/a', variant, str(seed)))
    keys = [(r['task'], r['method'], r['variant'], r['seed']) for r in rows]
    if len(keys) != 66 or len(set(keys)) != 66 or set(keys) != expected:
        raise ValueError('Metrics ledger does not contain the expected 66 distinct runs')
    if any(r['frozen_verified'] != 'True' for r in rows):
        raise ValueError('A ledger entry does not verify frozen weights')
    figures = sorted((FOLLOWUP / 'assets').glob('*.png'))
    originals = sorted((ROOT / 'experiments/intrinsics/assets').rglob('*.png'))
    if len(figures) != 5 or len(originals) != 20:
        raise ValueError('Expected five follow-up figures and twenty original figures')
    original_hashes = {digest(p) for p in originals}
    if any(digest(p) in original_hashes for p in figures):
        raise ValueError('A follow-up figure duplicates an original figure')
    print(json.dumps({'runs': len(rows), 'tasks': dict(Counter(r['task'] for r in rows)),
                      'original_figures': len(originals), 'followup_figures': len(figures),
                      'scope': 'Ledger completeness and figure integrity; not independent metric recomputation',
                      'sha256': {str(p.relative_to(ROOT)): digest(p) for p in figures}}, indent=2))


def followup_plan(args):
    out = args.output_dir.resolve()
    depth_dirs, binary_dirs, jobs = [], [], []
    # Six editors x two movements x three seeds + two probes x three seeds = 42.
    for task, pairs in [('depth', args.depth_pairs), ('normals', args.normal_pairs),
                        ('binary', args.binary_pairs)]:
        for method in ['geodesic', 'addition', 'probes']:
            dest = out / f'{task}-{method}'
            variants = PROBES if method == 'probes' else (EDITORS if task == 'depth' else ['shared'])
            jobs.append(command('experiments.followup.compare_adaptive', pairs=pairs,
                                checkpoint=args.checkpoint, output_dir=dest, task=task,
                                variants=variants, method='geodesic' if method == 'probes' else method,
                                seeds=SEEDS, steps=400, eval_every=50, batch_size=1,
                                accumulation=4, device='cuda', positive_labels=[2] if task == 'binary' else None,
                                evaluation_status='fresh 96/96 evaluation' if task == 'depth' else 'original exploratory 24/24 evaluation'))
            if task == 'depth':
                depth_dirs.append(dest)
            if task == 'binary':
                binary_dirs.append(dest)
    for label, pairs in [('original', args.binary_pairs), ('fresh', args.fresh_binary_pairs)]:
        jobs.append(command('experiments.followup.binary_controls', pairs=pairs,
                            checkpoint=args.checkpoint, run_dirs=binary_dirs, positive_labels=[2],
                            output_dir=out / f'{label}-binary-controls', device='cuda'))
    jobs.append(command('experiments.followup.evaluate_diode', dataset_root=args.diode_root,
                        training_pairs=args.depth_pairs, checkpoint=args.checkpoint,
                        run_dirs=depth_dirs, output_dir=out / 'diode-evaluation', per_scan=4, device='cuda'))
    jobs.append(command('experiments.followup.diode_teacher_control', dataset_root=args.diode_root,
                        cache_dir=args.cache_dir, output_dir=out / 'diode-teacher', per_scan=4, device='cuda'))
    jobs.append(command('experiments.followup.summarize_followup', root=out,
                        output=out / 'SUMMARY.md'))
    return jobs


def execute(args, jobs, inputs):
    for job in jobs:
        print(shlex.join(job), flush=True)
    if not args.execute:
        print('\nDry run: no files written and no training started. Add --execute to run.')
        return
    for path in inputs:
        if not path.is_file():
            raise ValueError(f'Missing input file: {path}')
    if not args.diode_root.is_dir():
        raise ValueError(f'Missing DIODE directory: {args.diode_root}')
    import torch
    if not torch.cuda.is_available():
        raise ValueError('Execution requires CUDA')
    # Claim a new directory only after checking all input paths; never overwrite a run.
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    record = {'started_utc': datetime.now(timezone.utc).isoformat(),
              'python': platform.python_version(), 'torch': torch.__version__,
              'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0),
              'git_revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
              'git_status': subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True),
              'inputs_sha256': {str(p): digest(p) for p in inputs},
              'source_sha256': {str(p.relative_to(ROOT)): digest(p) for folder in [FOLLOWUP, ROOT/'experiments/intrinsics'] for p in folder.glob('*.py')},
              'commands': jobs, 'completed_commands': 0, 'status': 'running'}
    record['packages'] = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True).splitlines()
    manifest = out / 'reproduction.json'
    def save():
        manifest.write_text(json.dumps(record, indent=2) + '\n')
    save()
    try:
        for i, job in enumerate(jobs):
            with (out / f'{i+1:02d}.log').open('w') as log:
                subprocess.run(job, cwd=ROOT, env=CHILD_ENV, stdout=log, stderr=subprocess.STDOUT, check=True)
            record['completed_commands'] = i + 1
            save()
        # Do not call a partially completed run a reproduction.
        runs = [r for task in ['depth', 'normals', 'binary']
                for method in ['geodesic', 'addition', 'probes']
                for r in json.loads((out / f'{task}-{method}' / 'results.json').read_text())['runs']]
        if len(runs) != 66:
            raise ValueError(f'Expected 66 completed training runs, got {len(runs)}')
        diode = json.loads((out / 'diode-evaluation/results.json').read_text())
        if len(diode['runs']) != 42 or len(diode['manifest']) != 80:
            raise ValueError('DIODE membership/model count differs from the reported 80-image/42-model pilot')
        record['status'] = 'complete'
    except BaseException as error:
        record['status'] = 'failed'
        record['error'] = str(error)
        raise
    finally:
        save()
    print(f'Completed: {out / "SUMMARY.md"}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    sub.add_parser('verify', help='Check tracked evidence with the standard library only')
    sub.add_parser('test', help='Run original and follow-up CPU tests; needs pytest/torch/numpy')
    sub.add_parser('figures', help='Rebuild figures; needs original grids, matplotlib/numpy/Pillow')
    run = sub.add_parser('followup', help='Plan or execute all 66 cached-data runs and audits')
    for name in ['checkpoint', 'depth-pairs', 'normal-pairs', 'binary-pairs', 'fresh-binary-pairs',
                 'diode-root', 'cache-dir', 'output-dir']:
        run.add_argument('--' + name, type=lambda p: Path(p).expanduser().resolve(), required=True)
    run.add_argument('--execute', action='store_true', help='Run the printed plan; output directory must be new')
    args = parser.parse_args()
    if args.mode == 'verify':
        verify()
    elif args.mode == 'test':
        tests = sorted((ROOT/'experiments/intrinsics').glob('test_*.py')) + sorted(FOLLOWUP.glob('test_*.py'))
        subprocess.run([sys.executable, '-m', 'pytest', *map(str, tests), '-q'], cwd=ROOT, env=CHILD_ENV, check=True)
    elif args.mode == 'figures':
        subprocess.run([sys.executable, str(FOLLOWUP/'assets/build_figures.py')], cwd=ROOT, env=CHILD_ENV, check=True)
    else:
        inputs = [args.checkpoint, args.checkpoint.parent.parent/'cfg.json', args.depth_pairs,
                  args.normal_pairs, args.binary_pairs, args.fresh_binary_pairs]
        execute(args, followup_plan(args), inputs)


if __name__ == '__main__':
    main()
