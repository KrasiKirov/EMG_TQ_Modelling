import json

import numpy as np
import pytest

from EXPERIMENTS.analysis import replication as RA
from EXPERIMENTS.pipeline import provenance as PV
from EXPERIMENTS.pipeline.settings import load_config
from EXPERIMENTS.tuning import replication as REP

PEOPLE = REP.people()
SEEDS = REP.P['seeds']
SPEC = {arm: REP.P['arms'][arm]['spec'] for arm in REP.arms()}     # {'w50': 'RP_w50', 'A0': 'RP_A0'}
HASH = 'h' * 64


def hash_at(commit):
    return HASH


@pytest.fixture
def rep(tmp_path):
    """Synthetic replication runs: error 0.1 x factor[arm] (x person_factor[(arm, person)]); w50 first predicts
    0.49 s into each trial, A0 from the first sample. Configs are the real specs' configs."""
    rd = tmp_path / 'results_rep'

    def make(factor=None, person_factor=None, skip=None, edit=None, diverged=(), at_limit=()):
        factor, person_factor, edit = factor or {}, person_factor or {}, edit or {}
        rng = np.random.default_rng(0)
        t = np.tile(np.arange(1200) / 100, 2)
        trial = np.repeat([0, 2], 1200)
        for arm, e in SPEC.items():
            cfg = load_config(e)[1]
            w = 50 if arm == 'w50' else 1
            for p in PEOPLE:
                for s in SEEDS:
                    if skip == (e, p, s):
                        continue
                    out = rd / e / p / 'S1toS2'
                    out.mkdir(parents=True, exist_ok=True)
                    keep = t >= (w - 1) / 100 - 1e-6
                    y = 10 * np.sin(t / 3 + trial)
                    err = 0.1 * factor.get(arm, 1.0) * person_factor.get((arm, p), 1.0) * (1 + 0.01 * rng.normal())
                    yp = y + err * 10 * rng.choice([-1, 1], len(y))
                    np.savez(out / f'seed{s}.npz', y_own_target=y[keep], y_pred=yp[keep], trial=trial[keep],
                             t=t[keep], angle=(trial / 10.0)[keep], session=np.full(keep.sum(), 2))
                    nan = (arm, p, s) in diverged
                    js = {'experiment': e, 'subject': p, 'seed': s, 'config': cfg, 'config_hash': PV.config_hash(cfg),
                          'train_s': 600.0 * w,
                          'train_info': {'epochs': 60, 'max_epochs': 400,
                                         'best_epoch': 400 if (arm, p, s) in at_limit else 40,
                                         'best_val_loss': float('nan') if nan else 1.0},
                          'provenance': {'git_commit': 'c' * 40, 'git_dirty': False, 'protocol_hash': HASH,
                                         'data_sha256': {f'{p}.flb': 'd' * 64}}}
                    for (ea, pa, sa), f in edit.items():
                        if (ea, pa, sa) == (e, p, s):
                            f(js)
                    (out / f'seed{s}.json').write_text(json.dumps(js))
        return rd
    return make


def test_refuses_when_a_run_is_missing(rep):
    with pytest.raises(RA.Refused, match='RP_w50 KLL seed 13'):
        RA.run(rep(skip=('RP_w50', 'KLL', 13)), hash_at=hash_at)


def test_refuses_a_run_made_with_another_protocol_version(rep):
    rd = rep(edit={('RP_A0', 'KLL', 10): lambda js: js['provenance'].update(protocol_hash='x' * 64)})
    with pytest.raises(RA.Refused, match='RP_A0 KLL S1toS2 seed 10: made with another protocol'):
        RA.run(rd, hash_at=hash_at)


def test_refuses_a_run_on_uncommitted_code(rep):
    rd = rep(edit={('RP_w50', 'KDN', 12): lambda js: js['provenance'].update(git_dirty=True)})
    with pytest.raises(RA.Refused, match='uncommitted'):
        RA.run(rd, hash_at=hash_at)


def test_refuses_a_run_whose_config_differs_from_its_spec(rep):
    def change(js):
        js['config'] = dict(js['config'], lr=0.1)
        js['config_hash'] = PV.config_hash(js['config'])
    with pytest.raises(RA.Refused, match='differs from spec RP_A0'):
        RA.run(rep(edit={('RP_A0', 'KDN', 14): change}), hash_at=hash_at)


def test_a0_lower_for_everyone_is_better(rep):
    out = RA.run(rep(factor={'A0': 0.8}), hash_at=hash_at)
    c = out['comparison']
    assert (c['arm'], c['comparator']) == ('A0', 'w50')
    assert c['decision'] == 'better'
    assert c['effect'] == pytest.approx(np.log(0.8), abs=0.03)
    assert out['min_agree'] == len(PEOPLE)


def test_one_person_against_means_no_clear_difference(rep):
    out = RA.run(rep(factor={'A0': 0.8}, person_factor={('A0', 'KLL'): 1.5}), hash_at=hash_at)
    assert out['comparison']['decision'] == 'no clear difference'


def test_comparison_scored_from_the_later_first_prediction(rep):
    out = RA.run(rep(), hash_at=hash_at)
    assert out['comparison']['score_from_s'] == {p: 1.0 for p in PEOPLE}     # w50's 0.49 s is before 1 s
    assert out['a0']['score_from_s'] == {p: 1.0 for p in PEOPLE}


def test_a0_accuracy_per_person_with_scale_for_nm(rep):
    out = RA.run(rep(factor={'A0': 0.5}), hash_at=hash_at)
    a0 = out['a0']
    assert sorted(a0['nmae']['KDN']) == SEEDS
    assert a0['median_nmae']['KDN'] == pytest.approx(0.05 * 10 / out['scale']['KDN'], rel=0.05)
    assert out['scale']['KDN'] == pytest.approx(np.percentile(np.abs(10 * np.sin(np.tile(np.arange(1200) / 100, 2) / 3
                                                                                  + np.repeat([0, 2], 1200))), 99),
                                               rel=0.01)


def test_diverged_and_epoch_limit_runs_listed(rep):
    out = RA.run(rep(diverged={('w50', 'KLL', 11)}, at_limit={('A0', 'KDN', 12)}), hash_at=hash_at)
    assert out['diverged']['w50'] == {'n': 1, 'of': 5 * len(PEOPLE), 'runs': [['KLL', 11]]}
    assert out['diverged']['A0']['n'] == 0
    assert out['epoch_limit'] == {'A0': [['KDN', 12]], 'w50': []}


def test_provenance_lists_commits_and_the_runs_protocol_hash(rep):
    out = RA.run(rep(), hash_at=hash_at)
    pc = out['provenance_check']
    assert pc['n_runs'] == 2 * len(PEOPLE) * len(SEEDS)
    assert pc['protocol_hash'] == HASH and pc['commits'] == ['c' * 40]
    assert pc['config_checks'] == {'RP_A0': 'spec', 'RP_w50': 'spec'}
