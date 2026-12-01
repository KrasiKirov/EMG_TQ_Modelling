"""Sine-movement follow-up (EXPERIMENTS/protocol/replication_sine.json): scores of the replication's models on each
person's 0.1 Hz sine trials. Exploratory and descriptive: no decision rule.

    python -m EXPERIMENTS.analysis.sine [--sine-dir DIR] [--rep-dir DIR]    # writes .../src/data/sine.json and sine-waves.json

Per run and sine trial: MAE (Nm) and MAE / the person's replication scale (99th percentile of |A0's session-2
fixed-angle target|), on the samples both arms predict from 1 s after the trimmed trial start; median over seeds.
Reproduction check: each retrained run's session-2 predictions against its stored replication run (reproduced when
the largest absolute difference is at most 1e-4 Nm); runs that do not reproduce are listed and scored separately.
Error by angle (bins around the person's session-1 fixed angles, edges halfway between them) and by movement
direction (sign of the slope of the position smoothed with a centred 0.5 s moving average; slower than 0.02 rad/s
counts as neither).

Refuses (``Refused``; ``Missing`` when runs are missing) when a run is missing, a sine run records a protocol hash other than RUN_PROTOCOL_SHA256 (replication_sine.json as
the runs read it), has a config other than its spec's or recordings read with
different contents (``confirm.check_runs``), or when a registered field of replication_sine.json changed since it was
registered (its status and deviations are kept by hand).
"""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from EXPERIMENTS.analysis import confirm as CF, replication as RA, stats as ST
from EXPERIMENTS.analysis.common import MISSING, SLOTS, STEP, envelope, packed
from EXPERIMENTS.paths import DASH_DATA, PROTOCOL_DIR, RESULTS_REP, RESULTS_SINE
from EXPERIMENTS.pipeline.settings import DIRECTION as D
from EXPERIMENTS.protocol import protocol as PT
from EXPERIMENTS.tuning import replication as REP
from ML import config as MC

OUT = DASH_DATA / 'sine.json'
WAVES_OUT = DASH_DATA / 'sine-waves.json'
SCORE_FROM_S = 1.0
TOL_NM = 1e-4
SMOOTH_S = 0.5
MIN_SPEED = 0.02          # rad/s
# registered fields of replication_sine.json (protocol.registered_sha256), without the registration commit reference
REGISTERED_SHA256 = '1b73cf206b7cfc6a2f93fbf4c0353766a97a53f6086944812da1bd71ce235821'
# SHA-256 of replication_sine.json as the sine runs read it
RUN_PROTOCOL_SHA256 = '8ab595439b4bcd5fb69bff123b2459df0d77f2885f39f763668c862455479718'
PROTOCOL_REL = 'EXPERIMENTS/protocol/replication_sine.json'


class Refused(RuntimeError):
    """A sine run or its replication run is missing, or a run check failed; nothing is reported."""


class Missing(Refused):
    """Sine or replication runs are missing (as opposed to runs that fail a check)."""


def _spec(arm):
    return REP.P['arms'][arm]['spec']


def _stem(root, arm, p, s):
    return Path(root) / _spec(arm) / p / f'seed{s}'


def direction(pos, fs=MC.FS) -> np.ndarray:
    """+1 rising, -1 falling, 0 turning (slower than MIN_SPEED), from a centred SMOOTH_S moving average."""
    k = int(round(SMOOTH_S * fs))
    sm = np.convolve(pos, np.ones(k) / k, mode='same')
    v = np.gradient(sm) * fs
    out = np.sign(v).astype(int)
    out[np.abs(v) < MIN_SPEED] = 0
    edge = k // 2                                       # the average is not centred within half a window of the ends
    out[:edge] = 0
    out[-edge:] = 0
    return out


def angle_bins(angles) -> np.ndarray:
    """Bin edges halfway between the sorted distinct fixed angles (outer bins open-ended)."""
    a = np.unique(np.round(np.asarray(angles, float), 2))
    return (a[:-1] + a[1:]) / 2


def _load(sine_dir, rep_dir, people, arms, seeds):
    runs, missing = {}, []
    for arm in arms:
        for p in people:
            for s in seeds:
                st, rp = _stem(sine_dir, arm, p, s), _stem(rep_dir, arm, p, s)
                need = [Path(str(st) + '_sine.npz'), st.with_suffix('.npz'), st.with_suffix('.json'), rp.with_suffix('.npz')]
                if not all(f.exists() for f in need):
                    missing.append(f'{_spec(arm)} {p} seed {s}')
                    continue
                runs[arm, p, s] = {'sine': np.load(need[0]), 's2': np.load(need[1]), 'json': json.loads(need[2].read_text()),
                                   'rep': np.load(need[3])}
    if missing:
        raise Missing(f'{len(missing)} sine runs missing: ' + '; '.join(missing[:20]))
    return runs


def _check(runs, hash_at) -> dict:
    """confirm.check_runs over the sine runs: each records replication_sine.json's hash under 'sine'."""
    items = [(_spec(arm), p, D, s, r['json']) for (arm, p, s), r in runs.items()]
    try:
        return CF.check_runs(items, hash_at, {'cells': {}}, run_hash=lambda js: (js.get('sine') or {}).get('protocol_hash'))
    except CF.Refused as err:
        raise Refused(str(err)) from err


def run(sine_dir=None, rep_dir=None, hash_at=RUN_PROTOCOL_SHA256) -> dict:
    sine_dir, rep_dir = Path(sine_dir or RESULTS_SINE), Path(rep_dir or RESULTS_REP)
    people, arms, seeds = REP.people(), REP.arms(), REP.P['seeds']
    PT.registered_unchanged(PROTOCOL_REL, REGISTERED_SHA256, ignore=('deviations', 'status'))
    runs = _load(sine_dir, rep_dir, people, arms, seeds)
    prov = _check(runs, hash_at)

    repro = {}
    for (arm, p, s), r in runs.items():
        d = float(np.max(np.abs(r['s2']['y_pred'].astype(np.float64) - r['rep']['y_pred'].astype(np.float64))))
        repro[arm, p, s] = d
    bad = sorted([arm, p, s] for (arm, p, s), d in repro.items() if d > TOL_NM)

    scale = {p: ST.person_scale(runs['A0' if 'A0' in arms else arms[0], p, seeds[0]]['rep']['y_own_target'])
             for p in people}
    bins = {}
    for p in people:
        v = np.load(Path(str(_stem(rep_dir, arms[0], p, seeds[0])) + '_val.npz'))
        bins[p] = angle_bins(v['angle'])

    out = {'people': people, 'arms': arms, 'seeds': seeds, 'scale': scale, 'score_from_s': SCORE_FROM_S,
           'tolerance_nm': TOL_NM, 'angle_bin_edges': {p: bins[p].tolist() for p in people},
           'reproduction': {'max_abs_diff_nm': {f'{a} {p} {s}': d for (a, p, s), d in sorted(repro.items())},
                            'not_reproduced': bad},
           'sine': {}, 'fixed_angle_s2': {}, 'by_angle': {}, 'by_direction': {}}

    for p in people:
        for sess in (2, 1):
            # samples both arms predict: from max(1 s, the later first prediction) after the trimmed start
            starts = []
            for arm in arms:
                z = runs[arm, p, seeds[0]]['sine']
                m = z['session'] == sess
                starts.append(float(z['last'][m].min()) / MC.FS)
            t_from = max(SCORE_FROM_S, max(starts))
            key = f'S{sess}'
            for arm in arms:
                mae, by_a, by_d = {}, {}, {}
                for s in seeds:
                    if [arm, p, s] in bad:
                        continue
                    z = runs[arm, p, s]['sine']
                    m = z['session'] == sess
                    last, y, yp, pos = z['last'][m], z['y'][m].astype(float), z['y_pred'][m].astype(float), z['pos'][m].astype(float)
                    keep = last / MC.FS >= t_from - 1e-6
                    err = np.abs(yp - y)
                    mae[s] = float(err[keep].mean())
                    b = np.digitize(pos, bins[p])
                    by_a[s] = {int(k): float(err[keep & (b == k)].mean()) for k in np.unique(b[keep])}
                    dr = direction(pos)
                    by_d[s] = {n: float(err[keep & (dr == v)].mean()) for n, v in (('rising', 1), ('falling', -1))
                               if (keep & (dr == v)).any()}
                med = float(np.median(list(mae.values()))) if mae else None
                out['sine'].setdefault(arm, {}).setdefault(p, {})[key] = {
                    'mae_nm': mae, 'median_mae_nm': med, 'median_nmae': med / scale[p] if med is not None else None,
                    'from_s': t_from}
                if sess == 2:
                    ks = sorted({k for v in by_a.values() for k in v})
                    out['by_angle'].setdefault(arm, {})[p] = {
                        str(k): float(np.median([v[k] for v in by_a.values() if k in v])) / scale[p] for k in ks}
                    out['by_direction'].setdefault(arm, {})[p] = {
                        n: float(np.median([v[n] for v in by_d.values() if n in v])) / scale[p]
                        for n in ('rising', 'falling') if any(n in v for v in by_d.values())}
    # session-2 fixed-angle nMAE of the same runs (replication scoring, shared samples), scored from rep_dir itself
    c = RA.run(rep_dir)['comparison']
    a0 = {p: float(np.median(list(c['per_person'][p].values()))) for p in people}
    w50 = {p: float(np.median(list(c['comparator_per_person'][p].values()))) for p in people}
    out['fixed_angle_s2'] = {'A0': a0, 'w50': w50}
    out['provenance_check'] = prov
    out['deviations'] = json.loads((PROTOCOL_DIR / 'replication_sine.json').read_text()).get('deviations', [])
    return out


def waves(res: dict, sine_dir=None) -> dict:
    """Measured torque against the best and the worst seed (lowest and highest session-2 sine MAE, the seeds ``res``
    scored) on each person's session-2 sine trial, per arm; study_v2_waves' format with the sine trial as the one
    position, plus the measured ankle angle (``angle``, in units of ``angle_unit`` rad once decoded like torque).
    Curves cover the whole trial; MAE and R² are on the scored samples (from ``from_s``)."""
    sine_dir = Path(sine_dir or RESULTS_SINE)
    out = dict(slots=list(SLOTS), step=STEP, scale=0.01, missing=MISSING, direction=D, angle_unit=0.01,
               rule='best and worst = lowest and highest session-2 sine MAE over seeds', runs={})
    for arm in res['arms']:
        for p in res['people']:
            r = res['sine'][arm][p]['S2']
            cur = {}
            for s in sorted(int(k) for k in r['mae_nm']):
                z = np.load(Path(str(_stem(sine_dir, arm, p, s)) + '_sine.npz'))
                m = z['session'] == 2
                t, y, yp = z['t'][m].astype(float), z['y'][m].astype(float), z['y_pred'][m].astype(float)
                keep = z['last'][m] / MC.FS >= r['from_s'] - 1e-6
                r2 = 1 - np.sum((yp[keep] - y[keep]) ** 2) / np.sum((y[keep] - y[keep].mean()) ** 2)
                cur[s] = dict(t=t, y=y, yp=yp, ang=z['pos'][m].astype(float), mae=r['mae_nm'][str(s)] if str(s) in r['mae_nm'] else r['mae_nm'][s],
                              r2=float(r2), pos=float(z['pos'][m].mean()))
            order = sorted(cur, key=lambda s: (cur[s]['mae'], s))
            best, worst = order[0], order[-1]
            entry = dict(k=0, pos=round(cur[best]['pos'], 3), median_r2=round(float(np.median([c['r2'] for c in cur.values()])), 4),
                         best=dict(seed=best, mae=round(cur[best]['mae'], 4), r2=round(cur[best]['r2'], 4)),
                         worst=dict(seed=worst, mae=round(cur[worst]['mae'], 4), r2=round(cur[worst]['r2'], 4)))
            person = dict(seeds=len(cur), positions=[entry])
            for name, s, key in (('measured', best, 'y'), ('best', best, 'yp'), ('worst', worst, 'yp')):
                v, o = envelope(cur[s]['t'], cur[s][key])
                person[name] = packed(v)
                person[name + '_t'] = base64.b64encode(o.tobytes()).decode()
            v, o = envelope(cur[best]['t'], cur[best]['ang'] * 100)     # angle in 0.01 rad, decoded like torque
            person['angle'] = packed(v)
            person['angle_t'] = base64.b64encode(o.tobytes()).decode()
            out['runs'].setdefault(_spec(arm), {})[p] = person
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--sine-dir', default=str(RESULTS_SINE))
    ap.add_argument('--rep-dir', default=str(RESULTS_REP))
    ap.add_argument('--out', default=str(OUT))
    ap.add_argument('--waves-out', default=str(WAVES_OUT))
    a = ap.parse_args(argv)
    res = run(a.sine_dir, a.rep_dir)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float, allow_nan=False) + '\n')
    Path(a.waves_out).write_text(json.dumps(waves(res, a.sine_dir), separators=(',', ':'), allow_nan=False))
    print(f'wrote {a.out} and {a.waves_out}')


if __name__ == '__main__':
    main()
