"""
Score every person and seed of one spec on session 2, and optionally compare two copies of its runs.

    python -m EXPERIMENTS.analysis.score_spec FE_A0
    python -m EXPERIMENTS.analysis.score_spec MY_spec --csv my_spec.csv
    python -m EXPERIMENTS.analysis.score_spec FE_A0 --root runs_test --compare-root EXPERIMENTS/results_v2

Runs are read from <root>/<SPEC>/<person>/S1toS2/seed<k>.npz; the default root is the spec's results folder.
Scored, as on the dashboard, from 1 s after each trial's start (the first prediction minus the window span), or from
the first prediction when that is later; --from-s changes the 1 s.
Per position: R², MAE (Nm) and nMAE = MAE / the 99th percentile of the run's |target|. The dashboard divides every
setting by the carried 2 s model's scale, so for a spec that starts predicting late (5 or 10 s windows) a single
position's nMAE can differ in the 4th decimal.
Table, as on the dashboard: per person, one score per seed (MAE and nMAE the mean over positions, R² the median over
positions), then the median over seeds; "all" is the median of the person rows
(people in ML.config.SUBJECTS only). Only the seeds in this spec's folder are scored: FE_A0's seeds 10-12 are in
FE_cell_carry_2s, so the dashboard's carried 2 s model (seeds 10-19) is both folders together.

--compare-root: for each seed file in both roots, whether the predictions are identical (the check that a new setup
reproduces a run). Targets are compared on their own line: runs made before 23 Nov 2026 store targets from before the torque was down-sampled before trimming, so their last ~0.1 s per trial differs from a re-run's.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from EXPERIMENTS.analysis.confirm import _span_s, scored_mask
from EXPERIMENTS.analysis.stats import person_scale, position_scores
from EXPERIMENTS.pipeline.run import results_root
from EXPERIMENTS.pipeline.settings import DIRECTION
from ML.config import SUBJECTS

_SEED = re.compile(r'seed(\d+)\.npz$')


def _runs(spec: str, root: Path) -> dict[str, dict[int, Path]]:
    """{person: {seed: npz path}} of the spec under ``root`` (the _val files are skipped)."""
    out = {}
    for d in sorted((root / spec).glob(f'*/{DIRECTION}')):
        seeds = {int(m.group(1)): f for f in d.iterdir() if (m := _SEED.fullmatch(f.name))}
        if seeds:
            out[d.parent.name] = dict(sorted(seeds.items()))
    return out


def _scored(z, js: dict, from_s: float) -> np.ndarray:
    """The samples at least ``from_s`` seconds after their trial's start, the start being the trial's first
    prediction minus the run's window span (as the study's confirm.scored_mask has it)."""
    t, tr = np.asarray(z['t'], float), np.asarray(z['trial'])
    start = {('', '', int(i)): float(t[tr == i].min()) - _span_s(js) for i in np.unique(tr)}
    return scored_mask(t, tr, start, '', '', from_s)


def score(spec: str, root: Path, from_s: float = 1.0) -> dict[str, dict]:
    """{person: {'seeds': [...], 'positions': [angle...], 'trials': [...], 'r2'/'mae'/'nmae': [[per seed] per
    position]}}, scored from ``from_s`` seconds after each trial's start (1 s: the study's score_from_s)."""
    out = {}
    for p, seeds in _runs(spec, Path(root)).items():
        f = None
        for s, path in seeds.items():
            z = np.load(path)
            scored = _scored(z, json.loads(path.with_suffix('.json').read_text()), from_s)
            rows = position_scores(z, scored, person_scale(z['y_own_target']))
            if f is None:
                f = {'seeds': [], 'positions': [r[0] for r in rows], 'trials': [r[1] for r in rows],
                     'r2': [[] for _ in rows], 'mae': [[] for _ in rows], 'nmae': [[] for _ in rows]}
            if f['trials'] != [r[1] for r in rows]:
                raise ValueError(f'{p} seed {s}: positions differ from the other seeds')
            f['seeds'].append(s)
            for k, r in enumerate(rows):
                f['mae'][k].append(r[2])
                f['nmae'][k].append(r[3])
                f['r2'][k].append(np.nan if r[4] is None else r[4])
        out[p] = f
    return out


def _summary(f: dict, key: str) -> float:
    """The dashboard's person score: one score per seed (MAE and nMAE the mean over positions, R² the median over
    positions), then the median over seeds."""
    per_seed = np.asarray(f[key], float).T                  # seeds x positions
    agg = np.nanmedian if key == 'r2' else np.nanmean
    return float(np.median([agg(row) for row in per_seed]))


def _seed_text(seeds: list[int]) -> str:
    if len(seeds) > 1 and seeds == list(range(seeds[0], seeds[-1] + 1)):
        return f'{seeds[0]}-{seeds[-1]}'
    return ','.join(map(str, seeds))


def table(res: dict[str, dict]) -> list[str]:
    lines = [f'{"person":<7} {"seeds":<12} {"pos":>3} {"R²":>7} {"MAE Nm":>7} {"nMAE":>7}']
    rows = {}
    for p, f in res.items():
        rows[p] = [_summary(f, k) for k in ('r2', 'mae', 'nmae')]
        note = '' if p in SUBJECTS else '   not in ML.config.SUBJECTS, left out of "all"'
        lines.append(f'{p:<7} {_seed_text(f["seeds"]):<12} {len(f["positions"]):>3} {rows[p][0]:>7.3f} '
                     f'{rows[p][1]:>7.2f} {rows[p][2]:>7.3f}{note}')
    kept = [v for p, v in rows.items() if p in SUBJECTS]
    if kept:
        r2, mae, nmae = np.median(kept, axis=0)
        who = f'({len(kept)} {"person" if len(kept) == 1 else "people"})'
        lines.append(f'{"all":<7} {who:<12} {"":>3} {r2:>7.3f} {mae:>7.2f} {nmae:>7.3f}')
    return lines


def write_csv(spec: str, res: dict[str, dict], path: str) -> None:
    with open(path, 'w', newline='') as fh:
        w = csv.writer(fh, lineterminator='\n')
        w.writerow(['spec', 'person', 'seed', 'trial', 'angle_rad', 'r2', 'mae_nm', 'nmae'])
        for p, f in res.items():
            for j, s in enumerate(f['seeds']):
                for k, (a, i) in enumerate(zip(f['positions'], f['trials'])):
                    r2 = f['r2'][k][j]
                    w.writerow([spec, p, s, i, a, '' if np.isnan(r2) else repr(r2), repr(f['mae'][k][j]),
                                repr(f['nmae'][k][j])])


def compare(spec: str, root: Path, other: Path) -> tuple[list[str], bool]:
    """Lines per seed file found in both roots, and whether every pair of predictions is identical."""
    a, b = _runs(spec, root), _runs(spec, other)
    lines, ok, n = [], True, 0
    for p in a:
        for s in a[p]:
            if s not in b.get(p, {}):
                continue
            n += 1
            x, y = np.load(a[p][s]), np.load(b[p][s])
            name = f'{p} seed{s}'
            if len(x['y_pred']) != len(y['y_pred']):
                lines.append(f'{name}: different numbers of predictions ({len(x["y_pred"])} vs {len(y["y_pred"])})')
                ok = False
                continue
            d = float(np.max(np.abs(x['y_pred'].astype(float) - y['y_pred'].astype(float))))
            lines.append(f'{name}: predictions identical' if d == 0 else
                         f'{name}: predictions differ, max |difference| {d:.3g} Nm')
            ok &= d == 0
            diff = x['y_own_target'] != y['y_own_target']
            lines.append(f'{name}: targets identical' if not diff.any() else
                         f'{name}: targets differ in {100 * diff.mean():.1f} % of samples, from t = '
                         f'{float(np.min(np.asarray(x["t"])[diff])):.2f} s (runs before 23 Nov 2026: expected)')
    if not n:
        lines.append(f'no seed file of {spec} is in both {root} and {other}')
        ok = False
    return lines, ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('spec', help='spec name, e.g. FE_A0')
    ap.add_argument('--root', help='folder holding <SPEC>/ (default: the spec\'s results folder)')
    ap.add_argument('--from-s', type=float, default=1.0,
                    help="score from this many seconds after each trial's start (default 1, the dashboard's)")
    ap.add_argument('--csv', help='write one row per person x seed x position to this file')
    ap.add_argument('--compare-root', help='a second folder holding <SPEC>/ to compare predictions with')
    a = ap.parse_args(argv)
    root = Path(a.root or results_root(a.spec))
    res = score(a.spec, root, a.from_s)
    if not res:
        print(f'no runs of {a.spec} under {root / a.spec}')
        return 1
    print(f'{a.spec} under {root}, scored from {a.from_s:g} s after each trial\'s start')
    print('\n'.join(table(res)))
    if a.csv:
        write_csv(a.spec, res, a.csv)
        print(f'wrote {a.csv}')
    if a.compare_root:
        lines, ok = compare(a.spec, root, Path(a.compare_root))
        print('\n'.join(lines))
        return 0 if ok else 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
