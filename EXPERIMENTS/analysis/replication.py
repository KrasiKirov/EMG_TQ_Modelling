"""Analysis of the replication (EXPERIMENTS/protocol/replication.json): A0 against w50 on the new people's session 2.

    python -m EXPERIMENTS.analysis.replication [--results-dir DIR]    # writes .../src/data/replication.json

Scored like study v2 (confirm.py): per position MAE / the person's scale (99th percentile of |A0's session-2
target|), a run's nMAE is the mean over positions, median over seeds. A0 against w50 is scored on the samples both
arms predict, with study v2's decision rule over every person of this study (all agree in sign, median effect at
least 5 %). A0's accuracy per person is scored on A0's own samples.

Refuses (``Refused``) when a run is missing, was made on uncommitted code, has a config other than its spec's, or
records a protocol hash other than replication.json's at the commit the run records (later deviations change the
file, not the runs).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

from EXPERIMENTS.analysis import confirm as CF, stats as ST
from EXPERIMENTS.paths import DASH_DATA, RESULTS_REP, ROOT
from EXPERIMENTS.protocol import protocol as PT
from EXPERIMENTS.tuning import replication as REP

OUT = DASH_DATA / 'replication.json'
D = 'S1toS2'
KEY = {'A0': 'FE_A0'}           # confirm._timing takes the person's scale from the arm keyed FE_A0
NAME = {v: k for k, v in KEY.items()}


class Refused(RuntimeError):
    """A replication run is missing or inconsistent; nothing is reported."""


def git_hash_at(commit: str) -> str:
    """SHA-256 of replication.json as committed at ``commit``."""
    raw = subprocess.run(['git', 'show', f'{commit}:EXPERIMENTS/protocol/replication.json'], cwd=ROOT,
                         capture_output=True, check=True).stdout
    return hashlib.sha256(raw).hexdigest()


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
    checks, data, commits, hashes, known = {}, {}, set(), set(), {}
    for (k, p, d, s), (js, _) in sorted(runs.items(), key=lambda x: x[0]):
        e = REP.P['arms'][NAME.get(k, k)]['spec']
        pv, name = js.get('provenance') or {}, f'{e} {p} {d} seed {s}'
        c = pv.get('git_commit')
        if c not in known:
            known[c] = hash_at(c)
        if pv.get('protocol_hash') != known[c]:
            raise Refused(f'{name}: made with another protocol ({pv.get("protocol_hash")}, not the file at {c})')
        if pv.get('git_dirty'):
            raise Refused(f'{name}: made on uncommitted code')
        try:
            checks[e] = CF.config_check(e, js, {'cells': {}}, name)
        except CF.Refused as err:
            raise Refused(str(err)) from err
        for f, h in (pv.get('data_sha256') or {}).items():
            data.setdefault(f, {}).setdefault(h, []).append(name)
        commits.add(c)
        hashes.add(pv.get('protocol_hash'))
    for f, by_hash in data.items():
        if len(by_hash) > 1:
            raise Refused(f'recording {f} was read with different contents')
    return {'n_runs': len(runs), 'commits': sorted(commits), 'protocol_hash': ', '.join(sorted(hashes)),
            'config_checks': dict(sorted(checks.items()))}


def run(results_dir=None, hash_at=git_hash_at) -> dict:
    rd, v2 = Path(results_dir or RESULTS_REP), PT.load()
    people, arms = REP.people(), REP.arms()
    runs = _load(rd, people, arms)
    prov = provenance_check(runs, hash_at)
    timing = CF._timing(runs)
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
    out['provenance_check'] = prov
    out['decision_rule'] = REP.P['decision_rule']
    out['deviations'] = REP.P.get('deviations', [])
    out['limitations'] = REP.P.get('limitations', [])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--results-dir', default=str(RESULTS_REP))
    ap.add_argument('--out', default=str(OUT))
    a = ap.parse_args(argv)
    res = run(a.results_dir)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float, allow_nan=False) + '\n')
    print(f'wrote {a.out}')


if __name__ == '__main__':
    main()
