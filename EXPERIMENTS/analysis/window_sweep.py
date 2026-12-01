"""Analysis of the window sweep (EXPERIMENTS/protocol/window_sweep.json): families WS1-WS3 on session-2 predictions.

    python -m EXPERIMENTS.analysis.window_sweep [--results-dir DIR]    # writes .../src/data/window_sweep.json

Scored like study v2 (confirm.py): per position MAE / the person's scale (from FE_A0), a run's nMAE is the mean
over positions, each comparison on the samples both its arms predict. The descriptive curve puts every arm on one
shared start (the latest first prediction of any arm, about 10 s). Runs whose validation loss went NaN are kept
(deviation of 26 Nov) and counted per arm; they were trained before the NaN fix, so the epoch Keras restored is
epochs - early-stopping patience, not the stored best_epoch. The 10 s learning rate / 3 follow-up (CH, seeds 10-12)
is reported once its runs exist, descriptive only. The 0.2 s reset window (FE_win_w20, seeds 10-14; deviation of
1 Dec) is an extra arm on the descriptive curve only; the registered families WS1-WS3 do not use it.

Refuses (``Refused``) when a run is missing, was made with a protocol other than study_v2.json (the sweep reused the
study's pipeline), or has a config other than its spec's or recordings read with different
contents (``confirm.check_runs``), or when a registered field of window_sweep.json changed since it was registered.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from EXPERIMENTS.analysis import confirm as CF
from EXPERIMENTS.paths import DASH_DATA, RESULTS_V2
from EXPERIMENTS.pipeline.settings import DIRECTION as D
from EXPERIMENTS.protocol import protocol as PT
from EXPERIMENTS.tuning import window_sweep as WS
from ML import config as MC

OUT = DASH_DATA / 'window_sweep.json'
LR3 = ('lr3', 'FE_win_w1000_lr3', 'CH', [10, 11, 12])     # follow-up: arm key, spec, person, seeds
PATIENCE = MC.TRAINING['early']
# extra arm added after registration (window_sweep.json deviations, 1 Dec): arm -> its runs and window length (samples)
EXTRA = {'w20': ([('FE_win_w20', s) for s in (10, 11, 12, 13, 14)], 20)}


def sources() -> dict[str, list[tuple[str, int]]]:
    """the registered arms' runs (tuning.window_sweep.sources) and the extra arms'."""
    return {**{a: runs for a, (runs, _) in EXTRA.items()}, **WS.sources()}


class Refused(RuntimeError):
    """A sweep run is missing or inconsistent; nothing is reported."""


def _read(stem: Path, rd: Path):
    return json.loads(stem.with_suffix('.json').read_text()), np.load(stem.with_suffix('.npz'))


def _load(rd: Path, people):
    """{(arm, person, direction, seed): (json, npz)}, plus FE_A0's runs under 'FE_A0' for the person's scale."""
    runs, missing = {}, []
    for arm, lst in sources().items():
        for e, s in lst:
            for p in people:
                stem = rd / e / p / D / f'seed{s}'
                if not (stem.with_suffix('.json').exists() and stem.with_suffix('.npz').exists()):
                    missing.append(f'{e} {p} seed {s}')
                    continue
                runs[arm, p, D, s] = _read(stem, rd)
                if e == 'FE_A0':
                    runs['FE_A0', p, D, s] = runs[arm, p, D, s]
    if missing:
        raise Refused(f'{len(missing)} sweep runs missing: ' + '; '.join(missing[:20]))
    arm, e, p, seeds = LR3
    stems = [rd / e / p / D / f'seed{s}' for s in seeds]
    if all(st.with_suffix('.json').exists() and st.with_suffix('.npz').exists() for st in stems):
        for s, st in zip(seeds, stems):
            runs[arm, p, D, s] = _read(st, rd)
    return runs


def _diverged(js) -> bool:
    v = (js.get('train_info') or {}).get('best_val_loss')
    return v is None or not np.isfinite(v)


def _lengths_s() -> dict[str, float]:
    a = WS.P['arms']
    return {**{k: n / MC.FS for k, (_, n) in EXTRA.items()},
            **{k: v / MC.FS for k, v in a['reset'].items()}, **{k: v / MC.FS for k, v in a['carry'].items()}}


def _check(runs, protocol) -> dict:
    """confirm.check_runs over every run the sweep scores (each stored once, under the arm that reads it)."""
    items = [(e, p, D, s, runs[arm, p, D, s][0]) for arm, lst in sources().items() for e, s in lst
             for p in protocol['people']]
    arm, e, p, seeds = LR3
    items += [(e, p, D, s, runs[arm, p, D, s][0]) for s in seeds if (arm, p, D, s) in runs]
    try:
        return CF.check_runs(items, lambda c: protocol['hash'], protocol)
    except CF.Refused as err:
        raise Refused(str(err)) from err


def run(results_dir=None) -> dict:
    rd, protocol = Path(results_dir or RESULTS_V2), PT.load()
    people, fam = protocol['people'], WS.P['families']
    PT.registered_unchanged('EXPERIMENTS/protocol/window_sweep.json', WS.REGISTERED_SHA256)
    runs = _load(rd, people)
    prov = _check(runs, protocol)
    timing = CF._timing(runs)
    arms = list(sources())
    nm, _, sfrom = CF._scores(runs, protocol, set(arms), timing)
    out = {'families': {}, 'lengths_s': _lengths_s(), 'score_from_s': {p: sfrom[p][D] for p in people},
           'sources': {a: [list(x) for x in v] for a, v in sources().items()}}

    def compare(arm, ref):
        c = CF._compare(runs, timing, arm, ref, people, D, protocol)
        c['score_from_s'] = {p: c['score_from_s'][p] for p in people}
        return c

    for f in ('WS1', 'WS2'):
        out['families'][f] = {a: compare(a, fam[f]['comparator']) for a in fam[f]['arms']}
    out['families']['WS3'] = {f'{c} vs {w}': compare(c, w) for w, c in fam['WS3']['pairs']}

    out['descriptive'] = {a: {p: nm[a, p, D] for p in people} for a in arms}
    out['diverged'] = {}
    out['runtime'] = {}
    for a in arms:
        mine = sorted((p, s, js) for (e, p, d, s), (js, _) in runs.items() if e == a)
        bad = [[p, s, int(js['train_info']['epochs']) - PATIENCE] for p, s, js in mine if _diverged(js)]
        out['diverged'][a] = {'n': len(bad), 'of': len(mine), 'runs': bad}
        ups = [js['train_info']['updates'] for _, _, js in mine if 'updates' in js['train_info']]
        out['runtime'][a] = {'median_min': float(np.median([js['train_s'] for _, _, js in mine])) / 60,
                             'median_updates': float(np.median(ups)) if ups else None}   # carried state: not recorded
    out['followup'] = _followup(runs, timing, protocol)
    out['provenance_check'] = prov
    out['decision_rule'] = WS.P['decision_rule']
    out['deviations'] = WS.P.get('deviations', [])
    out['limitations'] = WS.P.get('limitations', [])
    return out


def _followup(runs, timing, protocol):
    arm, _, p, seeds = LR3
    if (arm, p, D, seeds[0]) not in runs:
        return None
    nm, _, sfrom = CF._scores(runs, protocol, {arm, 'w1000'}, timing)
    per = {a: {s: nm[a, p, D][s] for s in seeds} for a in (arm, 'w1000')}
    return {'person': p, 'seeds': seeds, 'score_from_s': sfrom[p][D], 'nmae': per,
            'median_nmae': {a: float(np.median(list(v.values()))) for a, v in per.items()},
            'diverged': {a: sum(_diverged(runs[a, p, D, s][0]) for s in seeds) for a in (arm, 'w1000')}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--results-dir', default=str(RESULTS_V2))
    ap.add_argument('--out', default=str(OUT))
    a = ap.parse_args(argv)
    res = run(a.results_dir)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float, allow_nan=False) + '\n')
    print(f'wrote {a.out}')


if __name__ == '__main__':
    main()
