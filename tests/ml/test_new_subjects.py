"""The people recorded in Nov 2026 and used (KDN, KLL, OH): their trial split and passive tables.

MDR and MM (16 Nov 2026) are left out: no EMG was recorded.

Their files hold MVC trials, isometric torque trials and one 0.1 Hz sine-movement trial per session, with no relaxed
holds; the trial comments name positions unreliably, so sessions are set by trial number (ML.config.TRIAL_OVERRIDES).
The data test runs only where the recordings are (EMG_DATA_DIR or data/subjects).
"""
import os

import numpy as np
import pytest

from ML import config as C
from ML.dataset import bundle as B

NEW = ['KDN', 'KLL', 'OH']
# (session-1 trials, session-2 trials, session-1 distinct angles), 1-based trial numbers
SPLIT = {'KDN': (9, 8, 8), 'KLL': (8, 8, 8), 'OH': (7, 8, 7)}


def test_new_subjects_registered_with_default_channels():
    for s in NEW:
        assert C.SUBJECTS[s][1] == 'default'
    assert C.SUBJECTS['OH'][0] == 'OH_101126.flb'


def test_sessions_set_by_trial_number_and_disjoint():
    for s in NEW:
        ov = C.TRIAL_OVERRIDES[s]
        assert (len(ov['test']), len(ov['retest'])) == SPLIT[s][:2], s
        assert not set(ov['test']) & set(ov['retest'])
    assert 14 not in C.TRIAL_OVERRIDES['KDN']['test']            # cut short: 22.2 s of 90 s
    assert {12, 13} <= set(C.TRIAL_OVERRIDES['KDN']['test'])     # both -0.20 rad trials kept


def test_passive_from_metadata_except_oh():
    for s in ['KDN', 'KLL']:
        m = C.METADATA_PASSIVE[s]
        assert len(m) == 8 and m == sorted(m)
    assert C.METADATA_PASSIVE['KDN'][0] == (-0.5, 5.0)
    assert 'OH' not in C.METADATA_PASSIVE


def test_people_without_emg_left_out():
    for s in ['MDR', 'MM']:
        assert s not in C.SUBJECTS and s not in C.TRIAL_OVERRIDES and s not in C.METADATA_PASSIVE


def _data_dir():
    d = os.environ.get('EMG_DATA_DIR', C.DATA_DIR)
    return d if all(os.path.exists(os.path.join(d, C.SUBJECTS[s][0])) for s in NEW) else None


@pytest.mark.skipif(_data_dir() is None, reason='new recordings not present')
@pytest.mark.parametrize('s', NEW)
def test_loaded_sessions_are_isometric_trials(s, tmp_path, monkeypatch):
    monkeypatch.setattr(B, 'DATA_DIR', _data_dir())
    monkeypatch.setattr(B, 'CACHE_DIR', str(tmp_path))
    b = B.load_subject(s, use_cache=False)
    s1 = [r for r in b['active'] if r['session'] == 'S1']
    s2 = [r for r in b['active'] if r['session'] == 'S2']
    n1, n2, k1 = SPLIT[s]
    assert (len(s1), len(s2)) == (n1, n2)
    assert len({round(r['angle'], 2) for r in s1}) == k1
    assert all(np.isfinite(r['angle']) for r in b['active'])
    if s != 'OH':
        assert b['maps']['S1'] == b['maps']['S2'] == C.METADATA_PASSIVE[s]
