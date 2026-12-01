"""One dashboard data file for study v2: EXPERIMENTS/dashboard_react/src/data/study_v2.json.

    python -m EXPERIMENTS.analysis.study_v2_export

  tuning        cell -> round -> config -> session-1 validation nMAE per person (full block and D24 targets; the full
                block also per seed), R² per person and position on the validation block, and the config's network
                parameters (reads seedN_val.npz)
  confirm       the confirmatory analysis (analysis/confirm.py)
  settings      the page's final settings and what defines each: A0, the full-overlap cell winners and the window
                sweep's arms (protocol/window_sweep.json; one fixed network per memory type). A1, A2 and A3 are left
                out (the page does not show them; confirm still compares them), and so are overlap cells (decision of
                24 Nov). A sweep arm replaces the tuned cell of the same memory and length once all its runs exist,
                and the 0.5 s window gets the sweep's seeds 13-14 (FE_win_w50).
  final         per setting and person, per position (ascending angle) x seed: MAE (Nm), nMAE and R² on session 2,
                the peak |measured target| there, and each seed's training time. Study settings are scored on
                confirm's own samples (from the shared start ``score_from_s``); a sweep arm from max(that start, its
                own first prediction) (``score_from``: per setting and person). A0's seeds 10-12 are its cell
                winner's runs, so that cell is not a separate setting.
  commits       per setting, the commits its runs were made on (8 characters); A0 also lists those of the cell-winner
                runs it shares (seeds up to 12)
  machine, versions  the computer the runs trained on and the software versions they reported
Size budget: 12 MB.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from EXPERIMENTS.analysis import common as CM, confirm as CF
from EXPERIMENTS.pipeline import spec as SPEC
from EXPERIMENTS.paths import DASH_DATA, RESULTS_V2
from EXPERIMENTS.protocol import protocol as PT
from EXPERIMENTS.tuning import select as SEL, window_sweep as WS

OUT = DASH_DATA / 'study_v2.json'
RUNNER_UP_CELL = 'w50_full'      # the 0.5 s window's tuning cell: a final model, with A0 (analysis/final_model.py)
SIZE_BUDGET = 12_000_000
SEED_RE = re.compile(r'^seed(\d+)\.json$')
NET = ('units', 'layers', 'dropout', 'lr', 'batch')
OVERLAP_CELL = re.compile(r'_o\d+$')            # retired overlap cells (w20_o75, ...): not on the page
THREADS = 1                                      # threads per run (every run's provenance)


def _seeds(d: Path, val=False):
    pat = re.compile(r'^seed(\d+)_val\.npz$') if val else SEED_RE
    return sorted(int(m.group(1)) for f in d.iterdir() if (m := pat.match(f.name)))


def _changes(exp: str, rd: Path) -> dict | None:
    """The spec's changes; for a retired overlap cell with no spec on main (2026-11-24), the config
    stored with its first run. None when neither exists."""
    try:
        return SPEC.load(exp).changes
    except SPEC.SpecError:
        pass
    for f in sorted(Path(rd).glob(f'{exp}/*/*/seed*.json')):
        cfg = json.loads(f.read_text()).get('config')
        if cfg:
            return cfg
    return None


def _params(exp: str, rd: Path) -> dict | None:
    ch = _changes(exp, rd)
    return {k: ch.get(k) for k in NET} if ch is not None else None


def _val_r2(exp: str, seeds, people, rd: Path) -> dict:
    """person → {'positions': angles in the page's order, 'r2': [[R² per seed] per position]} on the validation block
    (seedN_val.npz), R² within each trial as on the Runs tab."""
    out = {}
    for p in people:
        positions, r2 = None, None
        for s in seeds:
            z = np.load(Path(rd) / exp / p / SEL.DIRECTION / f'seed{s}_val.npz')
            y, yp, tr = (np.asarray(z[k], float) for k in ('y', 'y_pred', 'trial'))
            order = trial_order(z)
            if positions is None:
                positions, r2 = [a for a, _ in order], [[] for _ in order]
            for k, (_, i) in enumerate(order):
                m = tr == i
                sst = float(np.sum((y[m] - y[m].mean()) ** 2))
                r2[k].append(round(1 - float(np.sum((yp[m] - y[m]) ** 2)) / sst, 4) if sst > 0 else None)
        out[p] = {'positions': positions, 'r2': r2}
    return out


def tuning(rd: Path) -> dict:
    out = {}
    people = PT.load()['people']
    for d in sorted(rd.glob('TS2_*')):
        _, rnd, rest = d.name.split('_', 2)
        cell, name = rest.rsplit('_', 1)
        if OVERLAP_CELL.search(cell) or not any((d / p / SEL.DIRECTION).is_dir() for p in people):
            continue
        seeds = sorted({x for p in people if (d / p / SEL.DIRECTION).is_dir()
                        for x in _seeds(d / p / SEL.DIRECTION, val=True)})
        if not seeds:
            continue
        try:
            tables, cov = SEL.load_val([d.name], seeds, people, rd)
        except FileNotFoundError:                       # still running: shown as unfinished
            out.setdefault(cell, {}).setdefault(rnd, {})[name] = {'id': d.name, 'seeds': seeds, 'incomplete': True,
                                                                  'params': _params(d.name, rd)}
            continue
        # each seed on its own: the coarse and fine rounds ranked configs on seed 0 alone (select.best_r1, r3_ids)
        by_seed = {str(s): SEL.load_val([d.name], [s], people, rd)[0]['full'][d.name] for s in seeds}
        out.setdefault(cell, {}).setdefault(rnd, {})[name] = {
            'id': d.name, 'seeds': seeds, 'val_nmae': tables['full'][d.name], 'val_nmae_by_seed': by_seed,
            'val_nmae_common': tables['common'][d.name], 'n_common': cov[d.name], 'params': _params(d.name, rd),
            'val_r2': _val_r2(d.name, seeds, people, rd)}
    return out


def _title(kind: str, st: dict, cell: str | None = None) -> str:
    if kind == 'A1':
        return 'A1: lagged ridge'
    if kind == 'A2':
        return "A2: last semester's network (8×2)"
    if kind == 'A3':
        return 'A3: the carried model trained on total torque'
    if st['state'] == 'carry':
        # named by its training window; the state runs through the whole trial
        what = f"carried state, {st['chunk_s']:g} s window"
    else:
        what = f"{st['window_s']:g} s window"
    if kind == 'A0':
        return f'{what} (final)'
    # the 0.5 s window: the other final model (analysis/final_model.py)
    return f'{what} (final)' if kind == 'cell' and cell == RUNNER_UP_CELL else what


def _setting(e: str, ch: dict, kind: str, cell: str | None) -> dict:
    ridge = ch.get('model', 'lstm') != 'lstm'
    carry = ch.get('state') == 'carry'
    st = {'kind': kind, 'cell': cell, 'model': ch.get('model', 'lstm'),
          'window_s': round(int(ch['window']) * int(ch.get('input_step', 1)) / 100, 3),
          'state': None if ridge else 'carry' if carry else 'reset',
          'chunk_s': round(int(ch['chunk']) / 100, 3) if carry else None,
          'target': 'total' if ch.get('passive') == 'none' else 'active',
          **{k: None if ridge else ch.get(k) for k in NET}}      # a ridge run's stored config keeps the LSTM defaults
    return {'title': _title(kind, st, cell), **st}


def sweep_arms(rd: Path, people) -> dict[str, list[tuple[str, int]]]:
    """The window sweep's arms whose runs all exist, by page id: the 0.5 s window is FE_cell_w50_full (its own seeds
    plus FE_win_w50's), each other arm its FE_win_ spec. The 2 s chunk arm is A0, already a setting."""
    out = {}
    for arm, lst in WS.sources().items():
        if arm == 'carry200':
            continue
        if all((rd / e / p / SEL.DIRECTION / f'seed{s}.npz').exists() for e, s in lst for p in people):
            out['FE_cell_w50_full' if arm == 'w50' else lst[-1][0]] = list(lst)
    return out


def settings(rd: Path, protocol: dict, choice: dict) -> dict:
    """The page's final settings, A0 first: what defines each (from its spec and the protocol cell)."""
    cell0 = CF.a0_cell(choice)
    exps = list(CF._expected(rd, protocol))
    ids = ['FE_A0'] + [e for e in exps if e.startswith('FE_cell_') and e != f'FE_cell_{cell0}'
                       and not OVERLAP_CELL.search(e)]
    out = {}
    for e in ids:
        ch = _changes(e, rd)
        if ch is None:
            continue
        kind = 'cell' if e.startswith('FE_cell_') else e[3:]
        cell = e[len('FE_cell_'):] if kind == 'cell' else cell0 if kind == 'A0' else None
        out[e] = _setting(e, ch, kind, cell)
    for e in sweep_arms(rd, protocol['people']):
        if e in out:
            continue
        st = _setting(e, _changes(e, rd), 'sweep', None)
        st['cell'] = cell0 if st['state'] == 'carry' else 'w50_full'      # the network each sweep family reuses
        same = [k for k, v in out.items() if v['kind'] == 'cell' and v['state'] == st['state']
                and (v['chunk_s'] == st['chunk_s'] if st['state'] == 'carry' else v['window_s'] == st['window_s'])]
        for k in same:                                  # the sweep's fixed-network run replaces the tuned cell
            del out[k]
        out[e] = st
    return out


def trial_order(z) -> list[tuple[float, int]]:
    """A run's positions as (angle rounded to 3 decimals, trial), in the page's order: ascending angle, then trial
    (two trials at one angle stay apart)."""
    tr = np.asarray(z['trial'])
    ang = np.asarray(z['angle'], float) if 'angle' in z else tr.astype(float)
    return sorted((round(float(ang[tr == i][0]), 3), int(i)) for i in np.unique(tr))


def _add(out: dict, pid: str, p: str, s: int, js: dict, z, scored, scale: float):
    """One run's per-position scores on the ``scored`` samples, appended to ``out[pid][p]``."""
    y, yp, tr = (np.asarray(z[k], float) for k in ('y_own_target', 'y_pred', 'trial'))
    rows = []
    for a, i in trial_order(z):
        m = scored & (tr == i)
        err, ym = yp[m] - y[m], y[m]
        sst = float(np.sum((ym - ym.mean()) ** 2))
        mae = float(np.mean(np.abs(err)))
        rows.append((a, i, mae, mae / scale, 1 - float(np.sum(err ** 2)) / sst if sst > 0 else None,
                     float(np.max(np.abs(ym)))))
    f = out.setdefault(pid, {}).setdefault(p, {'positions': [r[0] for r in rows], '_trials': [r[1] for r in rows],
                                               'seeds': [], 'mae': [[] for _ in rows], 'nmae': [[] for _ in rows],
                                               'r2': [[] for _ in rows], 'peak': [r[5] for r in rows],
                                               'train_s': {}, 'train': {}})
    if f['_trials'] != [r[1] for r in rows]:
        raise ValueError(f'{pid} {p} seed {s}: positions differ from the other seeds')
    f['seeds'].append(s)
    for k, r in enumerate(rows):
        f['mae'][k].append(r[2])
        f['nmae'][k].append(r[3])
        f['r2'][k].append(r[4])
    f['train_s'][str(s)] = js.get('train_s')
    ti = js.get('train_info') or {}
    f['train'][str(s)] = {k: ti.get(k) for k in ('best_epoch', 'epochs', 'n_params')}


def _done(out: dict) -> dict:
    for per in out.values():
        for f in per.values():
            f.pop('_trials', None)
    return out


def final_scores(rd: Path, loaded=None) -> tuple[dict, dict]:
    """({page id: {person: positions, seeds, mae/nmae/r2 [position][seed], peak [position], train_s {seed},
    train {seed: best_epoch, epochs, n_params}}},
    the shared scoring start) on confirm's own samples. ``loaded`` is ``confirm.final_runs``'s result."""
    rd = Path(rd)
    runs, (start, _, scale), sfrom = loaded or CF.final_runs(rd)
    cell0 = CF.a0_cell(json.loads((rd / 'choice.json').read_text()))
    d1 = PT.load()['primary_direction']
    out = {}
    for e, p, d, s in sorted(runs):
        if d != d1 or e == f'FE_cell_{cell0}':          # A0's seeds 10-12 are these runs (read as FE_A0)
            continue
        js, z = runs[e, p, d, s]
        scored = CF.scored_mask(z['t'], z['trial'], start, p, d, sfrom[p][d])
        _add(out, e, p, s, js, z, scored, scale[p, d])
    return _done(out), sfrom


def page_scores(rd: Path, settings_: dict, loaded=None) -> tuple[dict, dict, dict]:
    """(final, score_from {page id: {person: s}}, every run read {(spec, person, direction, seed): (json, npz)}) for
    the page's settings: the study's (final_scores) and the window sweep's arms, each arm scored from
    max(the study's start, its own first prediction)."""
    rd, protocol = Path(rd), PT.load()
    loaded = loaded or CF.final_runs(rd)
    final, sfrom = final_scores(rd, loaded)
    runs = dict(loaded[0])
    d = protocol['primary_direction']
    sweep = {pid: lst for pid, lst in sweep_arms(rd, protocol['people']).items() if pid in settings_}
    own = {}
    for pid, lst in sweep.items():
        for e, s in lst:
            for p in protocol['people']:
                k = (e, p, d, s)
                if k not in runs:
                    stem = rd / e / p / d / f'seed{s}'
                    runs[k] = (json.loads(stem.with_suffix('.json').read_text()),
                               np.load(stem.with_suffix('.npz')))
                own.setdefault(pid, []).append(k)
    start, delay, scale = CF._timing(runs) if own else loaded[1]
    out_from = {e: {p: sfrom[p][d] for p in sfrom} for e in final}
    for pid, keys in own.items():
        arm_from = {}
        for (e, p, dd, i), f in delay.items():
            if (e, p, dd) in {(k[0], k[1], k[2]) for k in keys}:
                arm_from[p] = max(arm_from.get(p, sfrom[p][d]), round(f, 2))
        out_from[pid] = arm_from
        final.pop(pid, None)                            # the 0.5 s window: all five seeds scored together
        for k in sorted(keys, key=lambda k: (k[1], k[3])):
            e, p, dd, s = k
            js, z = runs[k]
            runs.setdefault((pid, p, dd, s), runs[k])     # also under its page id (FE_win_w50's seeds 13-14)
            _add(final, pid, p, s, js, z, CF.scored_mask(z['t'], z['trial'], start, p, dd, arm_from[p]),
                 loaded[1][2][p, dd])
    final = {e: v for e, v in _done(final).items() if e in settings_}
    return final, {e: v for e, v in out_from.items() if e in settings_}, runs


def _versions(runs) -> list:
    seen = []
    for js, _ in runs.values():
        v = js.get('versions') or (js.get('provenance') or {}).get('versions')
        if v and v not in seen:
            seen.append(v)
    return seen


def commits(rd: Path, settings_: dict) -> dict:
    """{page id: sorted 8-character commits of its runs}; FE_A0 adds its cell winner's seeds 10-12."""
    out = {}
    for f in sorted(rd.glob('*/*/*/seed*.json')):
        e, s = f.parts[-4], int(SEED_RE.match(f.name).group(1))
        ids = [e] if e in settings_ else []
        cell = settings_.get('FE_A0', {}).get('cell')
        if cell and e == f'FE_cell_{cell}' and s <= 12:
            ids.append('FE_A0')
        if ids:
            c = ((json.loads(f.read_text()).get('provenance') or {}).get('git_commit') or '')[:8]
            for i in ids:
                out.setdefault(i, set()).add(c)
    return {i: sorted(v) for i, v in sorted(out.items())}


def build(rd=None, with_confirm=True, machine_raw=None) -> dict:
    """``machine_raw``: common.read_machine() of the computer the runs trained on (main passes it)."""
    rd = Path(rd or RESULTS_V2)
    out = {'tuning': tuning(rd) if rd.exists() else {}, 'confirm': None, 'settings': {}, 'final': {},
           'score_from_s': {}, 'score_from': {}, 'commits': {}, 'versions': [],
           'machine': CM.machine(machine_raw, PT.load()['budget']['workers'], THREADS) if machine_raw else None}
    protocol = PT.load()
    out['settings'] = settings(rd, protocol, json.loads((rd / 'choice.json').read_text()))
    out['commits'] = commits(rd, out['settings'])
    try:
        loaded = CF.final_runs(rd, protocol)
    except CF.Refused as e:
        loaded, out['confirm'] = None, {'refused': str(e)}
    if loaded:
        out['final'], out['score_from'], _ = page_scores(rd, out['settings'], loaded)
        out['score_from_s'] = loaded[2]
        out['versions'] = _versions(loaded[0])
        if with_confirm:
            try:
                out['confirm'] = CF.run(rd)
            except CF.Refused as e:
                out['confirm'] = {'refused': str(e)}
    return out


def write(data: dict, out=OUT) -> int:
    text = json.dumps(data, separators=(',', ':'), default=float, allow_nan=False)
    if len(text) > SIZE_BUDGET:
        raise ValueError(f'study_v2.json would be {len(text) / 1e6:.1f} MB, over the {SIZE_BUDGET / 1e6:.0f} MB budget')
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(text + '\n')
    return len(text)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(OUT))
    a = ap.parse_args(argv)
    n = write(build(machine_raw=CM.read_machine()), a.out)
    print(f'wrote {a.out} ({n / 1e6:.2f} MB)')


if __name__ == '__main__':
    main()
