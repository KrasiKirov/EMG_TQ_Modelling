"""Rebuild the study v2 dashboard in one command: the page data, the waveforms, the page.

    python -m EXPERIMENTS.analysis.build_dashboard [--no-npm]

1. study_v2_export  EXPERIMENTS/dashboard_react/src/data/study_v2.json (with the confirmatory analysis; needs every final run)
2. study_v2_waves   .../src/data/study-v2-waves.json
3. window_sweep     .../src/data/window_sweep.json         (needs every window-sweep run)
4. replication      .../src/data/replication.json and replication-waves.json (needs every replication run)
5. raw_waves        .../src/data/raw-waves.json            (every position, both final models, all 8 people)
6. final_model      .../src/data/final_model.json          (0.5 s reset against carried 2 s, paired, all 8 people)
7. sine             .../src/data/sine.json and sine-waves.json (skipped, keeping the current files, while its runs are missing)
8. seed_weights     .../src/data/seed_weights.json         (each seed's starting weights; builds networks, trains nothing)
9. npm run build    EXPERIMENTS/dashboard_react/dist/index.html           (one self-contained file)

Stops at the first step that fails and names it (except missing sine runs, which skip that step).
"""
from __future__ import annotations

import argparse
import subprocess
import sys

from EXPERIMENTS import paths as P
from EXPERIMENTS.analysis import study_v2_export, study_v2_waves, window_sweep, replication, raw_waves, final_model, sine, seed_weights

STEPS = {'study_v2_export': study_v2_export, 'study_v2_waves': study_v2_waves,
         'window_sweep': window_sweep, 'replication': replication, 'raw_waves': raw_waves, 'final_model': final_model,
         'sine': sine, 'seed_weights': seed_weights}
DASHBOARD = P.EXP / 'dashboard_react'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--no-npm', action='store_true', help='update the data files only')
    a = ap.parse_args(argv)
    for name, module in STEPS.items():
        print(f'== {name}', flush=True)
        try:
            module.main([])
        except sine.Missing as e:
            print(f'== sine skipped: {e} (the current sine.json is kept)', flush=True)
        except Exception as e:
            raise SystemExit(f'build_dashboard: step {name} failed: {e}') from e
    if a.no_npm:
        return
    print('== npm run build', flush=True)
    npm = 'npm.cmd' if sys.platform == 'win32' else 'npm'
    r = subprocess.run([npm, 'run', 'build'], cwd=DASHBOARD)
    if r.returncode != 0:
        raise SystemExit(f'build_dashboard: step npm run build failed (exit {r.returncode})')


if __name__ == '__main__':
    main()
