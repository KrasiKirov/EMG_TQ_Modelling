"""Statistics of study v2 (decision D9): the nMAE scale, per-position scores of a run, per-person effects, a
descriptive t-interval and the decision rule.

Effect of an arm for one person = log(median nMAE of the arm over its seeds / median nMAE of the comparator).
"Differs" only when all people agree in sign and the absolute median effect is at least log(1 + min_effect);
with 6 people this is reported as "consistent across all 6 people", not as significant.
"""
from __future__ import annotations

from typing import Literal

import numpy as np
from scipy import stats as _st


def person_scale(y_measured) -> float:
    """Normalising scale of one person and target: 99th percentile of |measured target| (never a prediction)."""
    return float(np.percentile(np.abs(np.asarray(y_measured, float)), 99))



def trial_order(z) -> list[tuple[float, int]]:
    """A run's positions as (angle rounded to 3 decimals, trial), in the page's order: ascending angle, then trial
    (two trials at one angle stay apart)."""
    tr = np.asarray(z['trial'])
    ang = np.asarray(z['angle'], float) if 'angle' in z else tr.astype(float)
    return sorted((round(float(ang[tr == i][0]), 3), int(i)) for i in np.unique(tr))


def position_scores(z, scored, scale: float) -> list[tuple[float, int, float, float, float | None, float]]:
    """One run's scores per position on the ``scored`` samples, in ``trial_order``: (angle, trial, MAE (Nm),
    MAE / scale, R² or None when the target is constant, peak |measured target|)."""
    y, yp, tr = (np.asarray(z[k], float) for k in ('y_own_target', 'y_pred', 'trial'))
    rows = []
    for a, i in trial_order(z):
        m = scored & (tr == i)
        err, ym = yp[m] - y[m], y[m]
        sst = float(np.sum((ym - ym.mean()) ** 2))
        mae = float(np.mean(np.abs(err)))
        rows.append((a, i, mae, mae / scale, 1 - float(np.sum(err ** 2)) / sst if sst > 0 else None,
                     float(np.max(np.abs(ym)))))
    return rows

def person_effects(arm: dict[str, dict[int, float]], ref: dict[str, dict[int, float]]) -> dict[str, float]:
    """{person: log(median_seeds(arm) / median_seeds(ref))} for the people both have."""
    return {p: float(np.log(np.median(list(arm[p].values())) / np.median(list(ref[p].values()))))
            for p in arm if p in ref}


def t_interval(effects: dict[str, float], level: float = 0.95) -> tuple[float, float, float]:
    """(mean, lo, hi): mean of the per-person effects ± t(n - 1) · SD / √n. Descriptive only."""
    v = np.asarray(list(effects.values()), float)
    m = float(v.mean())
    half = float(_st.t.ppf(0.5 + level / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
    return m, m - half, m + half


def decide(effects: dict[str, float], min_agree: int = 6,
           min_effect: float = 0.05) -> Literal['better', 'worse', 'no clear difference']:
    """'better' (lower error) / 'worse' when at least ``min_agree`` people share the sign and the absolute median
    effect is at least log(1 + min_effect); otherwise 'no clear difference'."""
    v = np.asarray(list(effects.values()), float)
    med = float(np.median(v))
    if abs(med) < np.log1p(min_effect):
        return 'no clear difference'
    agree = int(np.sum(np.sign(v) == np.sign(med)))
    if agree < min_agree:
        return 'no clear difference'
    return 'better' if med < 0 else 'worse'


def reason(effects: dict[str, float], min_agree: int = 6,
           min_effect: float = 0.05) -> Literal['agree', 'small median', 'not all agree']:
    """Why ``decide`` gave its answer: the median is below the minimum effect, too few people share its sign, or both pass."""
    v = np.asarray(list(effects.values()), float)
    med = float(np.median(v))
    if abs(med) < np.log1p(min_effect):
        return 'small median'
    if int(np.sum(np.sign(v) == np.sign(med))) < min_agree:
        return 'not all agree'
    return 'agree'


def n_agree(effects: dict[str, float]) -> int:
    """Number of people whose effect has the sign of the median effect."""
    v = np.asarray(list(effects.values()), float)
    return int(np.sum(np.sign(v) == np.sign(np.median(v))))


def seed_effects(arm: dict[int, float], ref: dict[int, float]) -> list[float]:
    """Per-seed effects of one person: log(arm seed score / median of the reference seeds)."""
    m = float(np.median(list(ref.values())))
    return [float(np.log(arm[s] / m)) for s in sorted(arm)]
