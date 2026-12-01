"""
Run many jobs in parallel on the CPU (one process per job, 1 thread each).
Every listed job is trained, overwriting any existing result; a relaunched queue starts again from the first job.
Each job's console output goes to EXPERIMENTS/logs/.

    python -m EXPERIMENTS.pipeline.run_queue --exps FE_A0 FE_A2 \
        --subjects YES JM --seeds 0 1 --workers 13
"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from EXPERIMENTS.paths import LOGS, ROOT
from EXPERIMENTS.pipeline.run import results_root
from EXPERIMENTS.pipeline.settings import DIRECTION as D


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--exps', nargs='*', default=[])
    ap.add_argument('--subjects', nargs='+', required=True)
    ap.add_argument('--seeds', nargs='+', type=int, default=[0])
    ap.add_argument('--workers', type=int, default=13)
    ap.add_argument('--jobs-file', default=None,
                    help='JSON list of [exp, subject, direction, seed] in priority order (added before --exps jobs); direction must be S1toS2')
    ap.add_argument('--skip-file', default=None,
                    help='JSON list of [exp, subject, direction, seed] currently running elsewhere (not launched again)')
    a = ap.parse_args(argv)
    py = sys.executable
    jobs = []
    if a.jobs_file:
        with open(a.jobs_file, encoding='utf-8') as f:
            listed = json.load(f)
        for e, s_, d, seed in listed:
            if d != D:
                raise SystemExit(f'{a.jobs_file}: {e} {s_} seed {seed} has direction {d}; every run is {D}')
            res = os.path.join(results_root(e), e, s_, d, f'seed{seed}.json')
            cmd = [py, '-m', 'EXPERIMENTS.pipeline.run', '--exp', e, '--subject', s_, '--seed', str(seed)]
            jobs.append((res, cmd, f'{e}__{s_}__{d}__s{seed}', e))
    for e in a.exps:
        for seed in a.seeds:
            for s in a.subjects:
                res = os.path.join(results_root(e), e, s, D, f'seed{seed}.json')
                cmd = [py, '-m', 'EXPERIMENTS.pipeline.run', '--exp', e, '--subject', s, '--seed', str(seed)]
                jobs.append((res, cmd, f'{e}__{s}__{D}__s{seed}', e))
    skip = set()
    if a.skip_file:
        with open(a.skip_file, encoding='utf-8') as f:
            skip = {f'{e}__{s_}__{d}__s{seed}' for e, s_, d, seed in json.load(f)}
    seen, todo = set(), []
    for j in jobs:
        name = j[2]
        if name not in skip and name not in seen:
            seen.add(name)
            todo.append(j)
    print(f'{len(jobs)} jobs, {len(todo)} to run, {a.workers} workers', flush=True)
    os.makedirs(LOGS, exist_ok=True)

    def run(job):
        res, cmd, name, _ = job
        with open(LOGS / f'{name}.log', 'w') as f:
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
        print(('done ' if r.returncode == 0 else f'FAILED({r.returncode}) ') + name, flush=True)
        return name, r.returncode

    with ThreadPoolExecutor(a.workers) as ex:
        outcomes = list(ex.map(run, todo))
    print('QUEUE_DONE', flush=True)
    failed = [name for name, code in outcomes if code != 0]
    if failed:
        raise SystemExit(f'{len(failed)} of {len(todo)} jobs failed: {", ".join(failed)}')


if __name__ == '__main__':
    main()
