"""Sine-movement follow-up (EXPERIMENTS/protocol/replication_sine.json): the replication's models also predict each
person's 0.1 Hz sine trials, after training.

The sine trials are prediction inputs only: their EMG is scaled with the run's session-1 training scale, their target is
measured torque minus the passive table at each sample's measured position (the same table as the run's), and they
never enter training, validation, early stopping or the EMG scale. Saved as <stem>_sine.npz next to the run's files.
"""
from __future__ import annotations

import json

import numpy as np

from EXPERIMENTS.paths import PROTOCOL_DIR

PROTOCOL_FILE = PROTOCOL_DIR / 'replication_sine.json'


def trial_numbers(subject: str) -> dict[str, int]:
    """{'S1': n, 'S2': n}: the person's 1-based sine trial numbers."""
    return dict(json.loads(PROTOCOL_FILE.read_text())['trials'][subject])


def add(data: dict, cfg: dict, recs: list, maps: dict) -> dict:
    """``data`` (from prepare) with the sine records ``recs`` added for prediction: data['X_extra'] (reset windows)
    or data['streams']['extra'] (carried state), and data['extra_meta'] for saving."""
    from ML.dataset import splits
    from ML.dataset.emg_norm import normalise
    from ML.preprocessing.passive_map import lookup_passive_torque, require_map
    w = cfg['window']
    _, scale = normalise(data['train_recs'], data['train_recs'], window=w)     # the run's EMG scale
    data = dict(data)
    xs, streams = [], []
    meta = {k: [] for k in ('session', 't', 'pos', 'tq', 'passive', 'y', 'last')}
    for r in recs:
        feat = r['env_raw'] / scale
        passive = lookup_passive_torque(require_map(maps[r['session']], f"sine session {r['session']}"), r['pos'])
        y = r['tq'] - passive
        if cfg['state'] == 'carry':
            last = np.arange(len(y))
            streams.append({'X': np.column_stack([feat, r['pos'][:, None]]).astype(np.float32)})
        else:
            X, _, last = splits.windows(feat, r['pos'], y, w)
            xs.append(X)
        for k, v in (('t', r['t']), ('pos', r['pos']), ('tq', r['tq']), ('passive', passive), ('y', y)):
            meta[k].append(np.asarray(v)[last])
        meta['session'].append(np.full(len(last), int(r['session'][1])))
        meta['last'].append(last)
    if cfg['state'] == 'carry':
        data['streams'] = dict(data['streams'], extra=streams)
    else:
        data['X_extra'] = np.concatenate(xs)
    data['extra_meta'] = {k: np.concatenate(v) for k, v in meta.items()}
    return data


def write(stem: str, data: dict, extra_pred) -> None:
    """<stem>_sine.npz: per predicted sample its session (1 or 2), time, position, measured torque, passive torque,
    active target and prediction (Nm)."""
    from EXPERIMENTS.pipeline.outputs import _save_npz
    pred = np.concatenate(extra_pred) if isinstance(extra_pred, list) else np.asarray(extra_pred)
    m = data['extra_meta']
    assert len(pred) == len(m['y'])
    _save_npz(stem + '_sine.npz', session=m['session'].astype(np.int8), t=m['t'].astype(np.float32),
              pos=m['pos'].astype(np.float32), tq=m['tq'].astype(np.float32), passive=m['passive'].astype(np.float32),
              y=m['y'].astype(np.float32), y_pred=pred.astype(np.float32), last=m['last'].astype(np.int32))
