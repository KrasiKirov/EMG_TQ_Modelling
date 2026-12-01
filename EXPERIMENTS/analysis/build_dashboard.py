"""Rebuild the study v2 dashboard in one command: the page data, the waveforms, the page.

    python -m EXPERIMENTS.analysis.build_dashboard [--no-npm] [--only STEP ...]

1. study_v2_export  EXPERIMENTS/dashboard_react/src/data/study_v2.json (with the confirmatory analysis; needs every final run)
2. study_v2_waves   .../src/data/study-v2-waves.json
3. window_sweep     .../src/data/window_sweep.json         (needs every window-sweep run)
4. replication      .../src/data/replication.json and replication-waves.json (needs every replication run)
5. raw_waves        .../src/data/raw-waves.json            (every position, both models kept, all 8 subjects)
6. sine             .../src/data/sine.json and sine-waves.json (skipped, keeping the current files, while its runs are missing)
7. npm run build    EXPERIMENTS/dashboard_react/dist/index.html           (one self-contained file)

Stops at the first step that fails and names it (except missing sine runs, which skip that step).
Each step writes only its own data files, so --only rebuilds the named steps and leaves the other files as they are;
those steps need only their own results folders.
"""
from __future__ import annotations

import argparse
import subprocess
import sys

from EXPERIMENTS import paths as P
from EXPERIMENTS.analysis import study_v2_export, study_v2_waves, window_sweep, replication, raw_waves, sine

STEPS = {'study_v2_export': study_v2_export, 'study_v2_waves': study_v2_waves,
         'window_sweep': window_sweep, 'replication': replication, 'raw_waves': raw_waves,
         'sine': sine}
DASHBOARD = P.EXP / 'dashboard_react'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--no-npm', action='store_true', help='update the data files only')
    ap.add_argument('--only', nargs='+', choices=list(STEPS), metavar='STEP',
                    help=f'run only these steps (default: all): {", ".join(STEPS)}')
    a = ap.parse_args(argv)
    for name in a.only or STEPS:
        module = STEPS[name]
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
