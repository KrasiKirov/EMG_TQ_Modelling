"""The final-model comparison: the final model (carried state, 2 s window; A0, the pre-registered tuning pick) against the
runner-up (the 0.5 s reset window), on session 2, for all 8 people.

    python -m EXPERIMENTS.analysis.final_model [--out EXPERIMENTS/dashboard_react/src/data/final_model.json]

Paired by person and seed (seeds 10-14, the seeds both models have), scored on exactly the samples both models predict,
from max(score_from_s, the later first prediction of the two). Samples where the two runs' measured targets differ are
dropped: runs made after the 2026-11-23 target fix (FE_win_w50 seeds 13-14) differ from the older runs in the last ~0.1 s
of some trials. Per person: the median nMAE over seeds. Over people: exact sign-flip, Wilcoxon and sign tests, an exact
95 % interval by test inversion, exact equivalence tests (TOST) at ±5 % and ±10 %, and a people-then-seeds bootstrap.
Changes are log(final / runner-up): below 0, the final (carried 2 s) model has the lower error.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy import stats

from EXPERIMENTS.analysis import confirm as CF, replication as RP, study_v2_export as EX
from EXPERIMENTS.paths import RESULTS_V2
from EXPERIMENTS.protocol import protocol as PT

OUT = EX.OUT.parent / 'final_model.json'
# the page's model key -> its setting in study_v2 and in the replication
MODELS = {'final': ('FE_A0', 'RP_A0'), 'other': ('FE_cell_w50_full', 'RP_w50')}
BOUNDS = (0.05, 0.10)          # equivalence margins
BOOT = 20000


def _keyed(z):
    t, tr = np.asarray(z['t'], float), np.asarray(z['trial']).astype(int)
    return {(int(i), int(round(x * 100))): k for k, (i, x) in enumerate(zip(tr, t))}, t, tr


def _pair(za, zb, start, p, d, sfrom, scale):
    """nMAE of both runs (mean over trials) and per trial, on the samples both score with the same target; samples dropped"""
    ka, ta, tra = _keyed(za)
    kb, tb, trb = _keyed(zb)
    ma, mb = CF.scored_mask(ta, tra, start, p, d, sfrom), CF.scored_mask(tb, trb, start, p, d, sfrom)
    common = sorted({k for k, i in ka.items() if ma[i]} & {k for k, i in kb.items() if mb[i]})
    ia, ib = np.array([ka[k] for k in common]), np.array([kb[k] for k in common])
    ya, yb = np.asarray(za['y_own_target'], float)[ia], np.asarray(zb['y_own_target'], float)[ib]
    same = np.abs(ya - yb) < 1e-3
    ia, ib, y = ia[same], ib[same], ya[same]
    trial = np.array([k[0] for k in common])[same]
    ea = np.abs(np.asarray(za['y_pred'], float)[ia] - y)
    eb = np.abs(np.asarray(zb['y_pred'], float)[ib] - y)
    per = [(ea[trial == i].mean() / scale, eb[trial == i].mean() / scale) for i in np.unique(trial)]
    a, b = np.array(per).T
    return float(a.mean()), float(b.mean()), np.log(a / b), int((~same).sum()), len(common)


def _rows(R, A, B, timing, sfrom0, group):
    """one row per person: A = the final model, B = the runner-up"""
    start, delay, scale = timing
    out, dropped, total = [], 0, 0
    for p in sorted({p for (e, p, d, s) in R if e == A}):
        d = next(d for (e, pp, d, s) in R if e == A and pp == p)
        seeds = sorted({s for (e, pp, dd, s) in R if e == A and pp == p} & {s for (e, pp, dd, s) in R if e == B and pp == p})
        sfrom = max([sfrom0] + [round(f, 2) for (e, pp, dd, i), f in delay.items() if e in (A, B) and pp == p and dd == d])
        a, b, pos = [], [], []
        for s in seeds:
            x, y, lr, n_drop, n = _pair(R[A, p, d, s][1], R[B, p, d, s][1], start, p, d, sfrom, scale[p, d])
            a.append(x); b.append(y); pos.append(lr)
            dropped += n_drop; total += n
        pos = np.median(np.array(pos), axis=0)
        out.append(dict(person=p, group=group, seeds=seeds, final=float(np.median(a)), other=float(np.median(b)),
                        change=float(np.log(np.median(a) / np.median(b))),
                        seed_nmae=[[x, y] for x, y in zip(a, b)], seed_changes=[float(np.log(x / y)) for x, y in zip(a, b)],
                        seeds_final_lower=int(sum(x < y for x, y in zip(a, b))),
                        positions_final_lower=int((pos < 0).sum()), positions=int(pos.size)))
    return out, dropped, total


def _flip_p(d, flips, delta=0.0, side=None):
    """exact sign-flip p of mean(d - delta) = 0 over every sign pattern"""
    x = d - delta
    null = (flips * x).mean(axis=1)
    if side == 'less':
        return float(np.mean(null <= x.mean() + 1e-12))
    if side == 'greater':
        return float(np.mean(null >= x.mean() - 1e-12))
    return float(np.mean(np.abs(null) >= abs(x.mean()) - 1e-12))


def summary(rows) -> dict:
    d = np.array([r['change'] for r in rows])
    n = len(d)
    flips = np.array(list(itertools.product([1, -1], repeat=n)))
    grid = np.linspace(-0.3, 0.3, 6001)
    inside = [g for g in grid if _flip_p(d, flips, g) > 0.05]
    tost = {f'{int(b * 100)}': max(_flip_p(d, flips, -np.log1p(b), 'greater'), _flip_p(d, flips, np.log1p(b), 'less'))
            for b in BOUNDS}
    # people, then seeds within each person
    rng = np.random.default_rng(0)
    pairs = [np.array(r['seed_nmae']) for r in rows]          # each seed's (final, runner-up) nMAE
    boot = np.empty(BOOT)
    for k in range(BOOT):
        vals = []
        for i in rng.integers(0, n, n):
            x = pairs[i][rng.integers(0, len(pairs[i]), len(pairs[i]))]
            vals.append(np.log(np.median(x[:, 0]) / np.median(x[:, 1])))
        boot[k] = np.mean(vals)
    dm = np.array([np.mean(r['seed_changes']) for r in rows])
    return dict(n=n, mean=float(d.mean()), median=float(np.median(d)), final_lower=int((d < 0).sum()),
                p_flip=_flip_p(d, flips), p_wilcoxon=float(stats.wilcoxon(d, method='exact').pvalue),
                p_sign=float(stats.binomtest(int((d < 0).sum()), n, 0.5).pvalue),
                ci=[float(min(inside)), float(max(inside))], tost=tost,
                boot_ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                boot_final_lower=float(np.mean(boot < 0)),
                seeds_final_lower=sum(r['seeds_final_lower'] for r in rows), seeds=sum(len(r['seeds']) for r in rows),
                positions_final_lower=sum(r['positions_final_lower'] for r in rows), positions=sum(r['positions'] for r in rows),
                seed_mean=dict(mean=float(dm.mean()), final_lower=int((dm < 0).sum()), p_flip=_flip_p(dm, flips)))


def build(rd=None, rep_dir=None) -> dict:
    rd, protocol = Path(rd or RESULTS_V2), PT.load()
    sfrom = protocol['score_from_s']
    loaded = CF.final_runs(rd, protocol)
    st = EX.settings(rd, protocol, json.loads((rd / 'choice.json').read_text()))
    _, _, runs = EX.page_scores(rd, st, loaded)
    rows, dropped, total = _rows(runs, MODELS['final'][0], MODELS['other'][0], loaded[1], sfrom, 'study')
    rruns, _, timing, people = RP._checked(rep_dir, lambda c: RP.RUN_PROTOCOL_SHA256)
    _, _, _, by_spec = RP.page(rruns, timing, people, sfrom)
    r2, d2, t2 = _rows(by_spec, MODELS['final'][1], MODELS['other'][1], timing, sfrom, 'new')
    rows += r2
    return dict(models={'final': 'carried, 2 s window', 'other': 'reset, 0.5 s window'}, score_from_s=sfrom,
                dropped=dict(samples=dropped + d2, of=total + t2), bounds=list(BOUNDS), people=rows, all=summary(rows))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, default=OUT)
    a = ap.parse_args(argv)
    data = build()
    a.out.write_text(json.dumps(data, separators=(',', ':'), allow_nan=False), encoding='utf-8')
    s, pct = data['all'], lambda x: f'{np.expm1(x) * 100:+.1f} %'
    print(f'{a.out}: {s["n"]} people, carried vs reset {pct(s["mean"])} [{pct(s["ci"][0])}, {pct(s["ci"][1])}], '
          f'p {s["p_flip"]:.3f}, TOST ±5 % p {s["tost"]["5"]:.3f}, ±10 % p {s["tost"]["10"]:.3f}')


if __name__ == '__main__':
    main()
