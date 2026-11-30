"""Analysis of the replication (EXPERIMENTS/protocol/replication.json): A0 against w50 on the new people's session 2.

    python -m EXPERIMENTS.analysis.replication [--results-dir DIR]    # writes .../src/data/replication.json and replication-waves.json

Scored like study v2 (confirm.py): per position MAE / the person's scale (99th percentile of |A0's session-2
target|), a run's nMAE is the mean over positions, median over seeds. A0 against w50 is scored on the samples both
arms predict, with study v2's decision rule over every person of this study (all agree in sign, median effect at
least 5 %). A0's accuracy per person is scored on A0's own samples.

For the New people tab (laid out like the Runs tab), ``page`` holds each arm's per-position scores in study_v2_export's
format, each arm scored on its own samples from max(1 s, its first prediction), and the commits its runs were made on;
replication-waves.json holds the curves at each person's worst positions (study_v2_waves' format).

Refuses (``Refused``) when a run is missing, was made on uncommitted code, has a config other than its spec's, or
records a protocol hash other than RUN_PROTOCOL_SHA256 (replication.json as the runs read it; later deviations change
the file, not the runs).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from EXPERIMENTS.analysis import confirm as CF, stats as ST, study_v2_export as EX, study_v2_waves as WV
from EXPERIMENTS.analysis.common import MISSING, SLOTS, STEP, WORST
from EXPERIMENTS.paths import DASH_DATA, RESULTS_REP
from EXPERIMENTS.pipeline.settings import DIRECTION as D
from EXPERIMENTS.protocol import protocol as PT
from EXPERIMENTS.tuning import replication as REP

OUT = DASH_DATA / 'replication.json'
WAVES_OUT = DASH_DATA / 'replication-waves.json'
KEY = {'A0': 'FE_A0'}           # confirm._timing takes the person's scale from the arm keyed FE_A0
NAME = {v: k for k, v in KEY.items()}


class Refused(RuntimeError):
    """A replication run is missing or inconsistent; nothing is reported."""


# SHA-256 of replication.json as the runs read it; the runs' later commits did not change it
# (deviation of 2026-11-29)
RUN_PROTOCOL_SHA256 = '73856cecc577716241f56c1892d682952fe8f346a2eeb2b23a9d3f6611c4ca32'


def _load(rd: Path, people, arms):
    """{(key, person, direction, seed): (json, npz)}; refuses on a missing run."""
    runs, missing = {}, []
    for arm in arms:
        e = REP.P['arms'][arm]['spec']
        for p in people:
            for s in REP.P['seeds']:
                stem = rd / e / p / D / f'seed{s}'
                if not (stem.with_suffix('.json').exists() and stem.with_suffix('.npz').exists()):
                    missing.append(f'{e} {p} seed {s}')
                    continue
                runs[KEY.get(arm, arm), p, D, s] = (json.loads(stem.with_suffix('.json').read_text()),
                                                    np.load(stem.with_suffix('.npz')))
    if missing:
        raise Refused(f'{len(missing)} replication runs missing: ' + '; '.join(missing[:20]))
    return runs


def provenance_check(runs, hash_at) -> dict:
    """confirm.check_runs for the replication's runs: the hash of replication.json at the commit each run records."""
    items = sorted(((REP.P['arms'][NAME.get(k, k)]['spec'], p, d, s, js) for (k, p, d, s), (js, _) in runs.items()),
                   key=lambda x: x[:4])
    try:
        return CF.check_runs(items, hash_at, {'cells': {}})
    except CF.Refused as err:
        raise Refused(str(err)) from err


def page(runs, timing, people, score_from_s: float):
    """(final {spec: {person: per-position scores}}, score_from {spec: {person: s}}, commits {spec: [8-char]},
    runs keyed by spec): each arm on its own samples from max(score_from_s, its first prediction)."""
    start, delay, scale = timing
    final, sfrom, commits, by_spec = {}, {}, {}, {}
    for arm in REP.arms():
        k0, e = KEY.get(arm, arm), REP.P['arms'][arm]['spec']
        for p in people:
            f0 = max([score_from_s] + [round(f, 2) for (a, pp, _, _), f in delay.items() if a == k0 and pp == p])
            sfrom.setdefault(e, {})[p] = f0
            for s in REP.P['seeds']:
                js, z = runs[k0, p, D, s]
                by_spec[e, p, D, s] = (js, z)
                commits.setdefault(e, set()).add(js['provenance']['git_commit'][:8])
                EX._add(final, e, p, s, js, z, CF.scored_mask(z['t'], z['trial'], start, p, D, f0), scale[p, D])
    return EX._done(final), sfrom, {e: sorted(c) for e, c in commits.items()}, by_spec


def _checked(results_dir, hash_at):
    rd, people, arms = Path(results_dir or RESULTS_REP), REP.people(), REP.arms()
    runs = _load(rd, people, arms)
    return runs, provenance_check(runs, hash_at), CF._timing(runs), people


def waves(results_dir=None, hash_at=lambda c: RUN_PROTOCOL_SHA256) -> dict:
    """Measured torque against the best and the worst seed at each person's worst positions, per arm."""
    runs, _, timing, people = _checked(results_dir, hash_at)
    final, _, _, by_spec = page(runs, timing, people, PT.load()['score_from_s'])
    out = dict(slots=list(SLOTS), step=STEP, scale=0.01, missing=MISSING, direction=D,
               rule=f'the {WORST} positions with the lowest median R² over seeds; best and worst = highest and lowest R² there',
               runs={})
    for e, per in final.items():
        out['runs'][e] = {p: WV._person(f, by_spec, e, p, D) for p, f in per.items()}
    return out


def run(results_dir=None, hash_at=lambda c: RUN_PROTOCOL_SHA256) -> dict:
    v2, arms = PT.load(), REP.arms()
    runs, prov, timing, people = _checked(results_dir, hash_at)
    protocol = {'score_from_s': v2['score_from_s'], 'min_agree': len(people), 'min_effect': v2['min_effect']}

    c = CF._compare(runs, timing, KEY['A0'], 'w50', people, D, protocol)
    c['arm'], c['comparator'] = 'A0', 'w50'

    a0, _, a0_from = CF._scores(runs, protocol, {KEY['A0']}, timing)
    a0 = {p: a0[KEY['A0'], p, D] for p in people}

    out = {'people': people, 'arms': {a: REP.P['arms'][a] for a in arms}, 'seeds': REP.P['seeds'],
           'min_agree': protocol['min_agree'], 'min_effect': protocol['min_effect'],
           'scale': {p: timing[2][p, D] for p in people},
           'comparison': c,
           'a0': {'nmae': a0, 'median_nmae': {p: float(np.median(list(v.values()))) for p, v in a0.items()},
                  'score_from_s': {p: a0_from[p][D] for p in people}},
           'diverged': {}, 'epoch_limit': {}, 'runtime_min': {}}
    for a in arms:
        mine = sorted((p, s, js) for (k, p, d, s), (js, _) in runs.items() if k == KEY.get(a, a))
        info = [(p, s, js['train_info']) for p, s, js in mine]
        bad = [[p, s] for p, s, ti in info if ti.get('best_val_loss') is None or not np.isfinite(ti['best_val_loss'])]
        out['diverged'][a] = {'n': len(bad), 'of': len(mine), 'runs': bad}
        out['epoch_limit'][a] = [[p, s] for p, s, ti in info if ti.get('best_epoch', 0) >= ti.get('max_epochs', 1e9)]
        out['runtime_min'][a] = float(np.median([js['train_s'] for _, _, js in mine])) / 60
    final, sfrom, commits, _ = page(runs, timing, people, v2['score_from_s'])
    out['page'] = {'final': final, 'score_from': sfrom, 'commits': commits}
    out['provenance_check'] = prov
    out['decision_rule'] = REP.P['decision_rule']
    out['deviations'] = REP.P.get('deviations', [])
    out['limitations'] = REP.P.get('limitations', [])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--results-dir', default=str(RESULTS_REP))
    ap.add_argument('--out', default=str(OUT))
    ap.add_argument('--waves-out', default=str(WAVES_OUT))
    a = ap.parse_args(argv)
    res = run(a.results_dir)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float, allow_nan=False) + '\n')
    Path(a.waves_out).write_text(json.dumps(waves(a.results_dir), separators=(',', ':'), allow_nan=False))
    print(f'wrote {a.out} and {a.waves_out}')


if __name__ == '__main__':
    main()
