"""Measured torque against the best and the worst seed at every position, for the two kept models and all 8 people.

    python -m EXPERIMENTS.analysis.raw_waves [--out EXPERIMENTS/dashboard_react/src/data/raw-waves.json]

Same file format as study-v2-waves.json (study_v2_waves), with every scored position of each person in angle order
instead of the 2 worst. Models: the carried model (FE_A0; RP_A0 for the new subjects) and the 0.5 s window
(FE_cell_w50_full; RP_w50). Best and worst = the seeds with the highest and the lowest R² at that position, among the
seeds both models have (10-14; FE_A0 also has 15-19), so the two models' best and worst come from the same number of seeds.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from EXPERIMENTS.analysis import confirm as CF, replication as RP, study_v2_export as EX, study_v2_waves as WV
from EXPERIMENTS.analysis.common import MISSING, SLOTS, STEP
from EXPERIMENTS.paths import RESULTS_V2
from EXPERIMENTS.protocol import protocol as PT

OUT = EX.OUT.parent / 'raw-waves.json'
# the page's model key -> its setting in study_v2 and in the replication
MODELS = {'carried': ('FE_A0', 'RP_A0'), 'reset': ('FE_cell_w50_full', 'RP_w50')}


def _only(f: dict, seeds) -> dict:
    """a person's page scores restricted to the given seeds (the per-position lists keep their seed columns)"""
    keep = [j for j, s in enumerate(f['seeds']) if s in set(seeds)]
    out = dict(f, seeds=[f['seeds'][j] for j in keep])
    for k in ('r2', 'mae', 'nmae'):
        out[k] = [[row[j] for j in keep] for row in f[k]]
    return out


def build(rd=None, rep_dir=None) -> dict:
    rd, protocol = Path(rd or RESULTS_V2), PT.load()
    d = protocol['primary_direction']
    out = dict(slots=list(SLOTS), step=STEP, scale=0.01, missing=MISSING, direction=d,
               rule='every scored position in angle order; best and worst = highest and lowest R² there',
               runs={m: {} for m in MODELS})
    # the study's 6 people
    loaded = CF.final_runs(rd, protocol, live_only=True)
    st = EX.settings(rd, protocol, json.loads((rd / 'choice.json').read_text()))
    final, _, runs = EX.page_scores(rd, st, loaded)
    for m, (e, _) in MODELS.items():
        out['runs'][m].update({p: WV._person(_only(f, final[MODELS['reset'][0]][p]['seeds']), runs, e, p, d, every=True)
                               for p, f in final[e].items()})
    # the new subjects
    rruns, _, timing, people = RP._checked(rep_dir, RP.RUN_PROTOCOL_SHA256)
    rfinal, _, by_spec = RP.page(rruns, timing, people, protocol['score_from_s'])
    for m, (_, e) in MODELS.items():
        out['runs'][m].update({p: WV._person(_only(f, rfinal[MODELS['reset'][1]][p]['seeds']), by_spec, e, p, RP.D, every=True)
                               for p, f in rfinal[e].items()})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, default=OUT)
    a = ap.parse_args(argv)
    data = build()
    a.out.write_text(json.dumps(data, separators=(',', ':'), allow_nan=False), encoding='utf-8')
    n = {m: {p: len(v['positions']) for p, v in per.items()} for m, per in data['runs'].items()}
    print(f'{a.out}: positions per person {n}, {a.out.stat().st_size / 2 ** 20:.1f} MiB')


if __name__ == '__main__':
    main()
