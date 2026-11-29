import json

import numpy as np
import pytest

from EXPERIMENTS.analysis import window_sweep as WA
from EXPERIMENTS.protocol import protocol as PT
from EXPERIMENTS.tuning import window_sweep as WS

PEOPLE = PT.load()['people']
RESET = WS.P['arms']['reset']


def _length(arm):
    return RESET.get(arm) or WS.P['arms']['carry'][arm]


@pytest.fixture
def sweep(tmp_path):
    """Synthetic sweep runs: error 0.1 x factor[arm] (x person_factor[(arm, person)]); reset windows first predict
    one window span into the trial, carried state from the first sample."""
    rd = tmp_path / 'results_v2'

    def make(factor=None, person_factor=None, skip=None, diverged=(), lr3=False):
        factor, person_factor = factor or {}, person_factor or {}
        rng = np.random.default_rng(0)
        t = np.tile(np.arange(1200) / 100, 2)
        trial = np.repeat([0, 2], 1200)
        runs = [(a, e, s) for a, lst in WS.sources().items() for e, s in lst]
        if lr3:
            runs += [('lr3', 'FE_win_w1000_lr3', s) for s in (10, 11, 12)]
        for arm, e, s in runs:
            reset = arm in RESET or arm == 'lr3'
            w = 1000 if arm == 'lr3' else _length(arm) if reset else 20
            for p in PEOPLE:
                if skip == (e, p, s) or (arm == 'lr3' and p != 'CH'):
                    continue
                out = rd / e / p / 'S1toS2'
                out.mkdir(parents=True, exist_ok=True)
                keep = t >= (w - 1) / 100 - 1e-6
                y = 10 * np.sin(t / 3 + trial)
                err = 0.1 * factor.get(arm, 1.0) * person_factor.get((arm, p), 1.0) * (1 + 0.01 * rng.normal())
                yp = y + err * 10 * rng.choice([-1, 1], len(y))
                np.savez(out / f'seed{s}.npz', y_own_target=y[keep], y_pred=yp[keep], trial=trial[keep], t=t[keep],
                         angle=(trial / 10.0)[keep], session=np.full(keep.sum(), 2))
                nan = (arm, p, s) in diverged
                cfg = {'window': w} if reset else {'window': 20, 'state': 'carry', 'chunk': _length(arm)}
                (out / f'seed{s}.json').write_text(json.dumps({
                    'config': cfg, 'train_s': 600.0 * w / 50,
                    'train_info': {'epochs': 60, 'best_epoch': 0 if nan else 40,
                                   'best_val_loss': float('nan') if nan else 1.0,
                                   **({'updates': 1000} if reset else {})}}))
        (rd / 'choice.json').write_text('{}')
        return rd
    return make


def test_refuses_when_a_run_is_missing(sweep):
    rd = sweep(skip=('FE_win_w500', 'CH', 14))
    with pytest.raises(WA.Refused, match='FE_win_w500 CH seed 14'):
        WA.run(rd)


def test_reset_window_worse_for_everyone_is_worse(sweep):
    out = WA.run(sweep(factor={'w200': 1.3}))
    c = out['families']['WS1']['w200']
    assert c['decision'] == 'worse'
    assert c['comparator'] == 'w50'
    assert c['effect'] == pytest.approx(np.log(1.3), abs=0.03)
    assert out['families']['WS1']['w100']['decision'] == 'no clear difference'


def test_one_person_against_means_no_clear_difference(sweep):
    out = WA.run(sweep(factor={'w1000': 1.3}, person_factor={('w1000', 'HM'): 0.7}))
    assert out['families']['WS1']['w1000']['decision'] == 'no clear difference'


def test_carried_vs_reset_pairs_score_carry_against_reset(sweep):
    out = WA.run(sweep(factor={'w100': 1.2}))
    c = out['families']['WS3']['carry100 vs w100']
    assert (c['arm'], c['comparator']) == ('carry100', 'w100')
    assert c['decision'] == 'better'
    assert out['families']['WS2']['carry100']['comparator'] == 'carry200'


def test_pairs_scored_from_the_later_first_prediction(sweep):
    out = WA.run(sweep())
    assert out['families']['WS1']['w1000']['score_from_s'] == {p: pytest.approx(9.99) for p in PEOPLE}
    assert out['families']['WS2']['carry50']['score_from_s'] == {p: 1.0 for p in PEOPLE}
    assert out['score_from_s'] == {p: pytest.approx(9.99) for p in PEOPLE}       # the descriptive curve's shared start


def test_reused_runs_are_read_from_their_own_experiments(sweep):
    out = WA.run(sweep())
    assert out['sources']['w50'][:3] == [['FE_cell_w50_full', 10], ['FE_cell_w50_full', 11], ['FE_cell_w50_full', 12]]
    assert sorted(out['descriptive']['w50']['CH']) == [10, 11, 12, 13, 14]
    assert out['lengths_s'] == {'w50': 0.5, 'w100': 1.0, 'w200': 2.0, 'w500': 5.0, 'w1000': 10.0, 'carry50': 0.5,
                                'carry100': 1.0, 'carry200': 2.0, 'carry500': 5.0, 'carry1000': 10.0}


def test_diverged_runs_counted_and_restored_epoch_reported(sweep):
    out = WA.run(sweep(diverged={('w1000', 'CH', 10), ('w1000', 'EG', 12)}))
    d = out['diverged']
    assert d['w1000']['n'] == 2 and d['w1000']['of'] == 30
    assert d['w1000']['runs'] == [['CH', 10, 45], ['EG', 12, 45]]            # restored epoch = epochs - patience 15
    assert d['w50']['n'] == 0


def test_lr3_followup_absent_until_its_runs_exist(sweep):
    assert WA.run(sweep())['followup'] is None


def test_lr3_followup_compared_with_the_same_seeds(sweep):
    out = WA.run(sweep(factor={'lr3': 0.8}, lr3=True, diverged={('lr3', 'CH', 11), ('w1000', 'CH', 10)}))
    f = out['followup']
    assert f['person'] == 'CH' and f['seeds'] == [10, 11, 12]
    assert f['diverged'] == {'lr3': 1, 'w1000': 1}
    assert f['median_nmae']['lr3'] / f['median_nmae']['w1000'] == pytest.approx(0.8, abs=0.03)


def test_runtime_per_arm(sweep):
    rt = WA.run(sweep())['runtime']
    assert rt['w1000']['median_min'] == pytest.approx(200.0)
    assert rt['w50']['median_updates'] == 1000


def test_written_file_is_strict_json(sweep, tmp_path):
    """carried-state runs record no update count; the page's JSON parser refuses NaN"""
    out = tmp_path / 'ws.json'
    WA.main(['--results-dir', str(sweep()), '--out', str(out)])
    def refuse(c):
        raise ValueError(c)
    res = json.loads(out.read_text(), parse_constant=refuse)
    assert res['runtime']['carry100']['median_updates'] is None
    assert res['runtime']['w50']['median_updates'] == 1000
