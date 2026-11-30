"""
Load one subject into a "bundle" of per-trial records at 100 Hz.

active : one dict per active trial, both sessions: idx (0-based trial index), comment, session ('S1' = "test",
         'S2' = "retest"), angle (rad), t (s, t[0] = 1.0 after the start-up trim), env_raw (T, 4) envelopes
         [GM, GL, SOL, TA], pos (rad), tq (Nm)
maps   : {'S1': map, 'S2': map}: each session's passive map from its static holds (YES: the worksheet values in
         ML.config.PASSIVE_TORQUE_OVERRIDES; IES, which has no usable holds: ML.config.METADATA_PASSIVE)

Active trials and their sessions follow the original pipeline (trial comments, ML.config.TRIAL_OVERRIDES).
"""

import os

import numpy as np
from scipy.signal import decimate

from ML.config import (DATA_DIR, DOWNSAMPLE, FS_RAW, METADATA_PASSIVE, PASSIVE_TORQUE_OVERRIDES,
                       SUBJECTS, TRIAL_OVERRIDES, TRIM_END_S, TRIM_START)
from ML.preprocessing.flb_reader import read_flb
from ML.preprocessing.trials import ACTIVE_STD_THRESHOLD, POSITION_COL, TORQUE_COL, classify_trials
from ML.preprocessing.passive_map import static_hold_passive_map
from ML.preprocessing.emg_envelope import FLAT_EMG_SD, detect_emg_columns, extract_envelope, flat_emg_channels


def _decim(x):
    """1 kHz -> 100 Hz (zero-phase FIR decimation)."""
    return decimate(np.asarray(x, np.float64), DOWNSAMPLE, ftype='fir', zero_phase=True)


def _split_trials(trials, subject):
    """(passive trials, active trials, S1 trial indices, S2 trial indices), as the original pipeline splits them."""
    ov = TRIAL_OVERRIDES.get(subject, {})
    test_idx, retest_idx = ov.get('test'), ov.get('retest')
    _, passive, active = classify_trials(trials)
    if test_idx is not None or retest_idx is not None:
        forced = {i - 1 for i in (test_idx or []) + (retest_idx or [])}
        rescued = [df for df in passive if df.attrs.get('trial_index') in forced]
        passive = [df for df in passive if df.attrs.get('trial_index') not in forced]
        active = active + rescued
    active = [df for df in active if df[TORQUE_COL].std() <= ACTIVE_STD_THRESHOLD]
    if test_idx is not None or retest_idx is not None:
        # every listed trial must survive: an MVC comment or a torque SD above the threshold would drop it unseen
        lost = sorted(forced - {df.attrs.get('trial_index') for df in active})
        if lost:
            raise ValueError(f'{subject}: listed trial(s) {[i + 1 for i in lost]} in ML.config.TRIAL_OVERRIDES are not '
                             f'usable active trials (MVC comment or torque SD above {ACTIVE_STD_THRESHOLD} Nm)')
    if test_idx is not None and retest_idx is not None:
        s1 = {i - 1 for i in test_idx}
        s2 = {i - 1 for i in retest_idx}
    else:
        s1, s2, unl = set(), set(), set()
        for df in active:
            i, sess = df.attrs.get('trial_index'), df.attrs.get('session')
            (s2 if sess == 'retest' else s1 if sess == 'test' else unl).add(i)
        if not s1 and s2 and unl:
            s1 = unl
    return passive, active, s1, s2


def _process_active(df, emg_cols, session):
    """One active trial at 100 Hz, without the first TRIM_START samples and the last TRIM_END_S seconds.

    Inputs (envelopes, angle) are plain 1-in-10 samples of forward-only signals, so no input uses later data. The
    torque target is down-sampled with a zero-phase filter over the whole trial and then trimmed, so every kept target
    value has real torque on both sides of its ~0.1 s filter.
    """
    env1k = np.column_stack([extract_envelope(df[c].values) for c in emg_cols])
    pos = df[POSITION_COL].values
    tq = df[TORQUE_COL].values
    s = TRIM_START
    e = len(tq) - int(round(TRIM_END_S * FS_RAW))
    env, p = env1k[s:e:DOWNSAMPLE], pos[s:e:DOWNSAMPLE].astype(np.float64)
    assert s % DOWNSAMPLE == 0
    q = _decim(tq)[s // DOWNSAMPLE:]            # down-sample, then trim: no target sits at a filter edge
    n = min(len(env), len(p), len(q))
    t = (s + np.arange(n) * DOWNSAMPLE) / FS_RAW
    return {
        'idx': int(df.attrs.get('trial_index')), 'comment': df.attrs.get('comment', ''),
        'session': session, 'angle': float(np.mean(p[:n])), 't': t,
        'env_raw': env[:n],
        'pos': p[:n], 'tq': q[:n],
    }


def _passive_maps(subject, passive_trials):
    """{'S1': map, 'S2': map}. Worksheet values (PASSIVE_TORQUE_OVERRIDES) replace the static holds; a subject with
    no hold in either session uses its METADATA_PASSIVE table, if it has one."""
    ov = PASSIVE_TORQUE_OVERRIDES.get(subject)
    if ov:
        return {'S1': sorted(ov['test']), 'S2': sorted(ov.get('retest', ov['test']))}
    p1 = [df for df in passive_trials if df.attrs.get('session') != 'retest']
    p2 = [df for df in passive_trials if df.attrs.get('session') == 'retest']
    m1 = static_hold_passive_map(p1)
    m2 = static_hold_passive_map(p2) if p2 else m1
    if not m1 and not m2 and subject in METADATA_PASSIVE:
        m1, m2 = sorted(METADATA_PASSIVE[subject]), sorted(METADATA_PASSIVE[subject])
    return {'S1': m1, 'S2': m2}


def _recording(subject):
    """(path of the subject's recording, its channel order); the file must exist."""
    if subject not in SUBJECTS:
        raise ValueError(f'{subject}: not in ML.config.SUBJECTS')
    fn, sid = SUBJECTS[subject]
    path = os.path.join(DATA_DIR, fn)
    if not os.path.exists(path):
        raise FileNotFoundError(f'{path} (set EMG_DATA_DIR to the folder holding {fn})')
    return path, sid


def load_subject(subject):
    """The processed bundle for ``subject`` (see the module docstring and ``_process_active``), built from the
    recording on every call (about 0.2 s)."""
    path, sid = _recording(subject)
    trials = read_flb(path, subject_id=sid)
    passive, active, s1, s2 = _split_trials(trials, subject)
    emg_cols = detect_emg_columns(active[0])
    flat = flat_emg_channels([df for df in active if df.attrs.get('trial_index') in s1 | s2], emg_cols)
    if flat:
        raise ValueError(f'{subject}: no EMG signal in {flat} (raw SD below {FLAT_EMG_SD} in every trial)')

    recs = []
    for df in active:
        i = df.attrs.get('trial_index')
        if i in s1 or i in s2:
            recs.append(_process_active(df, emg_cols, 'S1' if i in s1 else 'S2'))
    recs.sort(key=lambda r: r['idx'])

    bundle = {'subject': subject, 'active': recs, 'maps': _passive_maps(subject, passive)}
    return bundle


def load_trials(subject, numbers):
    """Records of the 1-based trials ``numbers`` ({session: trial number}) of ``subject``, processed like the active
    trials but not split; for prediction only (the sine-movement follow-up)."""
    path, sid = _recording(subject)
    trials = read_flb(path, subject_id=sid)
    dfs = {sess: trials[n - 1] for sess, n in numbers.items()}
    emg_cols = detect_emg_columns(next(iter(dfs.values())))
    flat = flat_emg_channels(list(dfs.values()), emg_cols)
    if flat:
        raise ValueError(f'{subject}: no EMG signal in {flat} (raw SD below {FLAT_EMG_SD} in every trial)')
    return [_process_active(df, emg_cols, sess) for sess, df in dfs.items()]
