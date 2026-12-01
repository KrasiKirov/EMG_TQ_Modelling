"""
Session split and sliding windows.

Train on session 1 (first 80 % of each trial's windows train, then validation after a one-window gap, without the
trial's last window), test on all of session 2.

A window is WINDOW steps x [GM, GL, SOL, TA, angle]; the target is the active torque at its last step. Each window
carries metadata (trial, session, angle, time, index of its last sample).
"""

import numpy as np

from ML.config import TRAIN_FRAC, WINDOW

TRAIN_SESSIONS = ('S1',)
TEST_SESSIONS = ('S2',)


def windows(feat, pos, y, window=WINDOW):
    """All windows of one trial: X (N, W, 5) of W consecutive 10 ms samples, y_last (N,), last index (N,).
    A new window starts at every sample."""
    F = np.column_stack([feat, pos[:, None]]).astype(np.float32)
    span = window - 1
    n = len(F) - span
    idx = np.arange(n)[:, None] + np.arange(window)[None, :]
    last = np.arange(n) + span
    return F[idx], y[last].astype(np.float32), last


def _meta(rec, last):
    """Per-window metadata of one trial; ``last`` = index of each window's last sample."""
    return {'trial': np.full(len(last), rec['idx']), 'angle': np.full(len(last), rec['angle']),
            'session': np.array([rec['session']] * len(last)), 't': rec['t'][last].astype(np.float32),
            'last': last}


def streams(recs, feats, targets, window=WINDOW):
    """Whole trials for the carried-state model (ML.training.carried), aligned with ``build``.

    train : one stream per training-session trial with masks that select exactly the target samples of the
            windowed model's training and validation windows in ``build`` (the trial's last sample, T - 1, is not
            a validation target), so both models learn and are checked on the same samples.
    test  : one stream per test-session trial; ``first`` = index of the first sample the windowed model scores,
            so the carried-state predictions are scored on the same samples.
    """
    span = window - 1
    out = {'train': [], 'test': []}
    for r in recs:
        F = np.column_stack([feats[r['idx']], r['pos'][:, None]]).astype(np.float32)
        y = np.asarray(targets[r['idx']], np.float64)
        T = len(F)
        if r['session'] in TRAIN_SESSIONS:
            n = T - span
            cut = span + int(n * TRAIN_FRAC)
            i = np.arange(T)
            first_val = cut + span
            out['train'].append({'X': F, 'y': y, 'rec': r, 'train_mask': (i >= span) & (i < cut),
                                 'val_mask': (i >= first_val) & (i < T - 1)})
        elif r['session'] in TEST_SESSIONS:
            out['test'].append({'X': F, 'y': y, 'rec': r, 'first': span})
    return out


def build(recs, feats, targets, window=WINDOW):
    """Train / val / test arrays: every window of every trial (a new window starts at every
    sample). Validation starts one window span after the training cut, so no validation window reuses a training
    sample, and stops before the trial's last window (the original split).

    feats, targets: {trial idx: (T, 4) EMG}, {trial idx: (T,) torque}
    """
    parts = {'train': [], 'val': [], 'test': []}
    for r in recs:
        X, y, last = windows(feats[r['idx']], r['pos'], targets[r['idx']], window)
        n = len(X)
        if r['session'] in TRAIN_SESSIONS:
            n_tr = int(n * TRAIN_FRAC)
            tr = slice(0, n_tr)
            parts['train'].append((X[tr], y[tr], _meta(r, last[tr])))
            va = slice(n_tr + window - 1, n - 1)
            parts['val'].append((X[va], y[va], _meta(r, last[va])))
        elif r['session'] in TEST_SESSIONS:
            parts['test'].append((X, y, _meta(r, last)))

    out = {}
    for p, items in parts.items():
        out[f'X_{p}'] = np.concatenate([x for x, _, _ in items])
        out[f'y_{p}'] = np.concatenate([y for _, y, _ in items])
        out[f'meta_{p}'] = {k: np.concatenate([m[k] for _, _, m in items]) for k in items[0][2]}
    return out
