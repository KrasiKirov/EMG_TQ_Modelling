import json

from EXPERIMENTS import paths as PA
from EXPERIMENTS.pipeline import run as RUN, spec as SPEC
from EXPERIMENTS.pipeline.settings import strip_retired
from EXPERIMENTS.protocol import protocol as PT
from EXPERIMENTS.tuning import replication as RP
from ML import config as C


def test_specs_copy_their_source_unchanged(tmp_path):
    for i in ('FE_A0', 'FE_cell_w50_full', 'FE_win_w100', 'FE_win_w200', 'FE_win_w500', 'FE_win_carry100'):
        (tmp_path / f'{i}.json').write_text((SPEC.CONFIGS / f'{i}.json').read_text())
    ids = RP.write(tmp_path)
    assert ids == ['RP_A0', 'RP_w50', 'RP_w100', 'RP_w200', 'RP_w500', 'RP_carry100']
    for arm, a in RP.P['arms'].items():
        got = json.loads((tmp_path / f'{a["spec"]}.json').read_text())['changes']
        assert got == strip_retired(dict(SPEC.load(a['from'], tmp_path).changes)), arm


def test_runs_belong_to_the_replication_study():
    st = PT.study_of('RP_A0')
    assert st.name == 'replication' and st.protocol_file.name == 'replication.json'
    assert RUN.results_root('RP_w500') == str(PA.RESULTS_REP)
    assert PT.study_of('FE_A0').name == 'study_v2'


def test_jobs_150_longest_first():
    j = RP.jobs(RP.P['people'], RP.ORDER)                # every registered arm
    assert len(j) == 150
    assert [x[0] for x in j[:25]] == ['RP_w500'] * 25
    assert [x[0] for x in j[-25:]] == ['RP_carry100'] * 25
    assert {x[2] for x in j} == {'S1toS2'} and {x[3] for x in j} == {10, 11, 12, 13, 14}


def test_people_without_passive_values_are_left_out(monkeypatch):
    monkeypatch.delitem(C.METADATA_PASSIVE, 'OH', raising=False)
    assert RP.people() == ['KDN', 'KLL']                          # MDR and MM: no EMG recorded, not in ML.config
    monkeypatch.setitem(C.METADATA_PASSIVE, 'OH', [(-0.1, 1.0)])
    assert RP.people() == ['KDN', 'KLL', 'OH']


def test_jobs_follow_the_latest_deviation_that_names_arms(monkeypatch):
    dev = [{'date': '2026-11-29', 'what': 'two arms', 'seen': 'none', 'decided_by': 'the user', 'arms': ['A0', 'w50']}]
    monkeypatch.setitem(RP.P, 'deviations', dev)
    j = RP.jobs(['KDN', 'KLL'])
    assert len(j) == 2 * 2 * 5
    assert [x[0] for x in j[:10]] == ['RP_w50'] * 10 and [x[0] for x in j[-10:]] == ['RP_A0'] * 10
    assert RP.arms() == ['w50', 'A0']


def test_committed_deviation_runs_a0_and_w50_only():
    assert RP.arms() == ['w50', 'A0']
    assert len(RP.jobs(RP.P['people'])) == 2 * 5 * 5
