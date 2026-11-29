import json

import numpy as np
import pytest

from EXPERIMENTS.analysis import confirm as CF, study_v2_export as EX
from EXPERIMENTS.pipeline import spec as SPEC
from EXPERIMENTS.protocol import protocol as PT
from EXPERIMENTS.tuning import window_sweep as WS

PEOPLE = PT.load()['people']


def _runs(rd, ids, seeds=(0,), n=8000):
    rng = np.random.default_rng(0)
    for e in ids:
        for p in PEOPLE:
            for s in seeds:
                d = rd / e / p / 'S1toS2'
                d.mkdir(parents=True, exist_ok=True)
                y = rng.normal(0, 5, n)
                trial = np.repeat(np.arange(8), n // 8)
                t = np.tile(1.0 + np.arange(n // 8) / 100, 8)
                np.savez(d / f'seed{s}.npz', y_own_target=y, y_pred=y + 0.3, trial=trial, t=t, angle=trial / 10)
                np.savez(d / f'seed{s}_val.npz', y=y[:400], y_pred=y[:400] + 0.1, common=np.ones(400, bool))
                (d / f'seed{s}.json').write_text(json.dumps({'config': {'units': 8}, 'config_hash': 'a' * 16,
                                                             'provenance': {'git_commit': 'c', 'host': 'box.example.home'},
                                                             'train_info': {'n_params': 10}}))


def test_export_before_a0_has_no_session2(tmp_path):
    rd = tmp_path / 'results_v2'
    _runs(rd, ['TS2_R1_w20_full_d0', 'TS2_R1_w20_full_d1'])
    out = EX.build(rd)
    assert out['confirm'] is None
    assert all('positions' not in r for r in out['runs'].values())
    assert out['tuning']['w20_full']['R1']['d0']['val_nmae']['CH'] > 0


def test_every_run_has_reproduce_fields(tmp_path):
    rd = tmp_path / 'results_v2'
    _runs(rd, ['TS2_R1_w20_full_d0'], seeds=(0, 1))
    out = EX.build(rd)
    assert len(out['runs']) == 2 * len(PEOPLE)
    for r in out['runs'].values():
        assert {'spec', 'subject', 'direction', 'seed', 'config_hash', 'command'} <= set(r)
        assert r['command'].startswith('python -m EXPERIMENTS.pipeline.run --exp TS2_R1_w20_full_d0')


def test_export_leaves_out_host(tmp_path):
    rd = tmp_path / 'results_v2'
    _runs(rd, ['TS2_R1_w20_full_d0'])
    out = EX.build(rd)
    for r in out['runs'].values():
        assert 'host' not in r['provenance'] and r['provenance']['git_commit'] == 'c'


def _final(rd, cfg_dir, bad=None):
    """A complete synthetic set of study v2 final runs (what confirm needs), A0 = the carry_2s winner, whose seeds
    10-12 live in FE_cell_carry_2s. Trials start at 1.0 s; a w-step window first predicts (w - 1) x 10 ms later.
    ``bad``: a trial whose predictions are 5x noisier, for every run."""
    P = PT.load()
    fs, cells = P['final_seeds'], {c: v for c, v in P['cells'].items() if not v['gated']}
    net = {'units': 64, 'layers': 1, 'dropout': 0.02, 'lr': 0.005}
    arms = {f'FE_cell_{c}': (dict(net, window=v['window'], **({'state': 'carry', 'chunk': v['chunk']} if 'state' in v
                                                             else {'train_stride': v['train_stride'], 'batch': 64})),
                             fs['cell']) for c, v in cells.items()}
    arms['FE_A0'] = (dict(arms['FE_cell_carry_2s'][0]), [s for s in fs['A0'] if s not in fs['cell']])
    arms['FE_A1'] = ({'model': 'ridge_lagged', 'window': 51}, [10])
    arms['FE_A2'] = ({'window': 20, 'train_stride': 1, 'units': 8, 'layers': 2, 'dropout': 0.3, 'lr': 0.003,
                      'batch': 64}, fs['A2'])
    arms['FE_A3'] = (dict(arms['FE_A0'][0], passive='none'), fs['A3'])
    rng = np.random.default_rng(1)
    t = np.tile(1.0 + np.arange(600) / 100, 4)
    trial = np.repeat([0, 2, 4, 6], 600)
    angle = np.repeat([-0.3, 0.1, -0.1, 0.2], 600)
    y = 10 * np.sin(t / 2 + trial)
    for e, (changes, seeds) in arms.items():
        changes = dict({'model': 'lstm', 'passive': 'static'}, **changes)
        (cfg_dir / f'{e}.json').write_text(json.dumps({'id': e, 'title': e, 'changes': changes}))
        keep = t >= 1.0 + (changes['window'] - 1) / 100 - 1e-6
        for p in PEOPLE:
            for s in seeds:
                d = rd / e / p / 'S1toS2'
                d.mkdir(parents=True, exist_ok=True)
                yp = y + rng.normal(0, 1, len(y)) * np.where(trial == bad, 5.0, 1.0)
                np.savez(d / f'seed{s}.npz', y_own_target=y[keep], y_pred=yp[keep], trial=trial[keep], t=t[keep],
                         angle=angle[keep])
                np.savez(d / f'seed{s}_val.npz', y=y[:400], y_pred=yp[:400], common=np.ones(400, bool))
                (d / f'seed{s}.json').write_text(json.dumps({
                    'config_hash': 'a' * 16, 'train_s': 100.0 + s, 'versions': {'numpy': '2'},
                    'train_info': {'best_epoch': 40 + s, 'epochs': 55 + s, 'n_params': 999},
                    'provenance': {'git_commit': 'c', 'host': 'box.example.home', 'versions': {'numpy': '2'}}}))
    (rd / 'choice.json').write_text(json.dumps({'A0': 'TS2_R1_carry_2s_d5',
                                                'cell_winners': {'carry_2s': 'TS2_R1_carry_2s_d5'}}))
    return rd


@pytest.fixture
def final(tmp_path, monkeypatch):
    cfg_dir = tmp_path / 'configs'
    cfg_dir.mkdir()
    monkeypatch.setattr(SPEC, 'CONFIGS', cfg_dir)
    rd = _final(tmp_path / 'results_v2', cfg_dir)
    return rd, EX.build(rd, with_confirm=False)


def test_final_scores_use_confirm_samples(final):
    rd, out = final
    runs, (start, _, scale), sfrom = CF.final_runs(rd)
    e, p, s = 'FE_cell_w100_full', 'EG', 11
    z = runs[e, p, 'S1toS2', s][1]
    y, yp, t, tr = (np.asarray(z[k], float) for k in ('y_own_target', 'y_pred', 't', 'trial'))
    f = out['final'][e][p]
    j = f['seeds'].index(s)
    assert f['positions'] == sorted(f['positions']) == [-0.3, -0.1, 0.1, 0.2]
    for k, i in enumerate([0, 4, 2, 6]):                                   # trials in ascending angle
        m = CF.scored_mask(t, tr, start, p, 'S1toS2', sfrom[p]['S1toS2']) & (tr == i)
        assert m.sum() < (tr == i).sum()
        err = yp[m] - y[m]
        assert abs(f['nmae'][k][j] - np.mean(np.abs(err)) / scale[p, 'S1toS2']) < 1e-12
        assert abs(f['mae'][k][j] - np.mean(np.abs(err))) < 1e-12
        assert abs(f['r2'][k][j] - (1 - np.sum(err ** 2) / np.sum((y[m] - y[m].mean()) ** 2))) < 1e-12
        assert abs(f['peak'][k] - np.max(np.abs(y[m]))) < 1e-12
    assert out['score_from_s'] == sfrom
    assert f['train_s'] == {'10': 110.0, '11': 111.0, '12': 112.0}


def test_final_train_info(final):
    _, out = final
    assert out['final']['FE_cell_w100_full']['EG']['train'] == {
        str(s): {'best_epoch': 40 + s, 'epochs': 55 + s, 'n_params': 999} for s in (10, 11, 12)}


def test_a0_is_one_setting_with_cell_seeds(final):
    _, out = final
    assert 'FE_A0' in out['settings'] and 'FE_cell_carry_2s' not in out['settings']
    assert 'FE_cell_carry_2s' not in out['final']
    assert len(out['settings']) == 9 and set(out['final']) == set(out['settings'])     # 18 study settings less 9 overlap cells
    assert all(out['final']['FE_A0'][p]['seeds'] == list(range(10, 20)) for p in PEOPLE)
    assert out['final']['FE_A1']['CH']['seeds'] == [10]


def test_settings_params(final):
    st = final[1]['settings']
    w = st['FE_cell_w50_full']
    assert (w['kind'], w['cell'], w['model'], w['window_s'], w['state'], w['target']) == \
        ('cell', 'w50_full', 'lstm', 0.5, 'reset', 'active')
    assert (w['units'], w['layers'], w['batch']) == (64, 1, 64)
    c = st['FE_cell_carry_5s']
    assert (c['state'], c['chunk_s'], c['window_s']) == ('carry', 5.0, 0.2)
    assert not any('overlap' in v for v in st.values())
    a0 = st['FE_A0']
    assert (a0['kind'], a0['cell'], a0['state'], a0['chunk_s'], a0['batch']) == ('A0', 'carry_2s', 'carry', 2.0, None)
    assert st['FE_A3']['target'] == 'total' and st['FE_A3']['kind'] == 'A3'
    a1 = st['FE_A1']
    assert (a1['model'], a1['cell'], a1['state'], a1['units']) == ('ridge_lagged', None, None, None)
    a2 = st['FE_A2']
    assert (a2['cell'], a2['state'], a2['units'], a2['layers']) == (None, 'reset', 8, 2)
    assert all(v['title'] for v in st.values())


def test_no_legacy_and_no_host(final):
    _, out = final
    assert 'legacy' not in out
    assert all('host' not in r['provenance'] and 'positions' not in r for r in out['runs'].values())
    assert out['versions'] == [{'numpy': '2'}]


def test_tuning_has_params(tmp_path):
    rd = tmp_path / 'results_v2'
    _runs(rd, ['TS2_R1_w20_full_d0'])
    p = EX.build(rd)['tuning']['w20_full']['R1']['d0']['params']
    assert set(p) == {'units', 'layers', 'dropout', 'lr', 'batch'} and p['units'] > 0


def test_size_budget(tmp_path):
    rd = tmp_path / 'results_v2'
    (rd).mkdir()
    (rd / 'choice.json').write_text('{}')
    ids = [f'TS2_R1_w20_full_d{i}' for i in range(9)] + [f'FE_cell_w{w}_full' for w in (20, 50, 100)]
    _runs(rd, ids, seeds=(10, 11, 12, 13, 14))
    out = tmp_path / 'study_v2.json'
    EX.write(EX.build(rd, with_confirm=False), out)
    size = out.stat().st_size
    # this is ~1/6 of the real run count; scaled up x6 it must stay within the 12 MB budget
    assert size * 6 <= EX.SIZE_BUDGET, size


def test_export_during_tuning_skips_unfinished(tmp_path):
    rd = tmp_path / 'results_v2'
    _runs(rd, ['TS2_R1_w20_full_d0', 'TS2_R1_w20_full_d1'])
    for f in (rd / 'TS2_R1_w20_full_d1' / 'YES').rglob('*'):
        if f.is_file():
            f.unlink()
    out = EX.build(rd)
    assert out['tuning']['w20_full']['R1']['d1']['incomplete'] is True
    assert out['tuning']['w20_full']['R1']['d0']['val_nmae']['YES'] > 0


def test_carried_title_has_no_window_length():
    # a carried-state run trains on whole chunks; its 0.2 s 'window' only aligns the scored samples
    st = {'state': 'carry', 'window_s': 0.2, 'chunk_s': 2.0, 'overlap': None, 'cell': 'carry_2s'}
    assert EX._title('A0', st) == 'A0 (chosen): carried state, 2 s chunks'
    assert EX._title('cell', dict(st, chunk_s=5.0)) == 'carried state, 5 s chunks'


def test_overlap_cells_left_out(final):
    """The page keeps full-overlap windows only (decision of 24 Nov): no overlap cell is a setting or in the tuning."""
    _, out = final
    assert not [e for e in out['settings'] if '_o' in e.split('_cell_')[-1]]
    assert set(out['final']) == set(out['settings'])


def test_overlap_tuning_runs_left_out(tmp_path):
    rd = tmp_path / 'results_v2'
    _runs(rd, ['TS2_R1_w20_o50_d0', 'TS2_R1_w20_full_d0'])
    assert set(EX.build(rd)['tuning']) == {'w20_full'}


def _sweep(rd, cfg_dir, skip=None):
    """The window sweep's own runs (FE_win_*), 13 s trials: a reset w-step window first predicts (w - 1) x 10 ms in."""
    rng = np.random.default_rng(2)
    t = np.tile(1.0 + np.arange(1300) / 100, 4)
    trial = np.repeat([0, 2, 4, 6], 1300)
    angle = np.repeat([-0.3, 0.1, -0.1, 0.2], 1300)
    y = 10 * np.sin(t / 2 + trial)
    for arm, lst in WS.sources().items():
        for e, s in lst:
            if not e.startswith('FE_win_'):
                continue
            n = WS.P['arms']['reset'].get(arm) or WS.P['arms']['carry'][arm]
            reset = arm in WS.P['arms']['reset']
            ch = dict({'model': 'lstm', 'passive': 'static', 'units': 64, 'layers': 1, 'dropout': 0.02, 'lr': 0.005},
                      **({'window': n, 'train_stride': 1, 'batch': 64} if reset else {'window': 20, 'state': 'carry', 'chunk': n}))
            (cfg_dir / f'{e}.json').write_text(json.dumps({'id': e, 'title': e, 'changes': ch}))
            keep = t >= 1.0 + (ch['window'] - 1) / 100 - 1e-6
            for p in PEOPLE:
                if skip == (e, p, s):
                    continue
                d = rd / e / p / 'S1toS2'
                d.mkdir(parents=True, exist_ok=True)
                np.savez(d / f'seed{s}.npz', y_own_target=y[keep], y_pred=(y + rng.normal(0, 1, len(y)))[keep],
                         trial=trial[keep], t=t[keep], angle=angle[keep])
                (d / f'seed{s}.json').write_text(json.dumps({
                    'config_hash': 'b' * 16, 'train_s': 200.0, 'versions': {'numpy': '2'},
                    'train_info': {'best_epoch': 30, 'epochs': 45, 'n_params': 999}, 'provenance': {'git_commit': 'c'}}))


@pytest.fixture
def swept(tmp_path, monkeypatch):
    cfg_dir = tmp_path / 'configs'
    cfg_dir.mkdir()
    monkeypatch.setattr(SPEC, 'CONFIGS', cfg_dir)
    rd = _final(tmp_path / 'results_v2', cfg_dir)
    _sweep(rd, cfg_dir)
    return rd, cfg_dir


def test_sweep_runs_replace_the_tuned_cells_they_duplicate(swept):
    out = EX.build(swept[0], with_confirm=False)
    st = out['settings']
    for e in ('FE_cell_w100_full', 'FE_cell_carry_5s', 'FE_cell_carry_10s'):
        assert e not in st
    new = ['FE_win_w100', 'FE_win_w200', 'FE_win_w500', 'FE_win_w1000',
           'FE_win_carry50', 'FE_win_carry100', 'FE_win_carry500', 'FE_win_carry1000']
    assert set(new) <= set(st) and len(st) == 14 and set(out['final']) == set(st)
    w = st['FE_win_w200']
    assert (w['kind'], w['cell'], w['state'], w['window_s'], w['title']) == ('sweep', 'w50_full', 'reset', 2.0, '2 s window')
    c = st['FE_win_carry100']
    assert (c['kind'], c['cell'], c['state'], c['chunk_s'], c['title']) == \
        ('sweep', 'carry_2s', 'carry', 1.0, 'carried state, 1 s chunks')
    # the 0.5 s window is the sweep's arm: its cell's seeds 10-12 plus FE_win_w50's 13-14
    assert all(out['final']['FE_cell_w50_full'][p]['seeds'] == [10, 11, 12, 13, 14] for p in PEOPLE)
    assert all(out['final']['FE_win_w1000'][p]['seeds'] == [10, 11, 12, 13, 14] for p in PEOPLE)


def test_each_setting_scored_from_its_own_first_prediction(swept):
    out = EX.build(swept[0], with_confirm=False)
    sf = out['score_from']
    assert set(sf) == set(out['settings'])
    assert sf['FE_A0']['CH'] == out['score_from_s']['CH']['S1toS2'] == 1.0
    assert sf['FE_win_w1000']['CH'] == 9.99 and sf['FE_win_w200']['CH'] == 1.99
    assert sf['FE_win_carry1000']['CH'] == 1.0 and sf['FE_cell_w50_full']['CH'] == 1.0
    z = np.load(swept[0] / 'FE_win_w1000' / 'CH' / 'S1toS2' / 'seed10.npz')
    f = out['final']['FE_win_w1000']['CH']
    k = f['positions'].index(-0.3)
    m = (z['trial'] == 0) & (z['t'] - 1.0 >= 9.99 - 1e-6)
    y, yp = z['y_own_target'][m], z['y_pred'][m]
    assert abs(f['mae'][k][0] - np.mean(np.abs(yp - y))) < 1e-12


def test_incomplete_sweep_arm_keeps_the_tuned_cell(tmp_path, monkeypatch):
    cfg_dir = tmp_path / 'configs'
    cfg_dir.mkdir()
    monkeypatch.setattr(SPEC, 'CONFIGS', cfg_dir)
    rd = _final(tmp_path / 'results_v2', cfg_dir)
    _sweep(rd, cfg_dir, skip=('FE_win_w100', 'HM', 12))
    st = EX.build(rd, with_confirm=False)['settings']
    assert 'FE_cell_w100_full' in st and 'FE_win_w100' not in st and 'FE_win_w200' in st
