"""
How a recording will be read, before anyone trains on it: channels, trial types, sessions, passive torque, flat EMG.

    python -m ML.dataset.check_subject KDN                                  # a person in ML.config.SUBJECTS
    python -m ML.dataset.check_subject --file data/subjects/X.flb           # a recording not registered yet
    python -m ML.dataset.check_subject --file X.flb --channel-order IES01

With --file only the trial comments decide (no SUBJECTS entry, no overrides). Exit code 1 if any WARNING or ERROR.
"""

import argparse

import numpy as np

from ML.config import METADATA_PASSIVE, PASSIVE_TORQUE_OVERRIDES, TRIAL_OVERRIDES
from ML.dataset.bundle import _passive_maps, _split_trials, load_subject, recording
from ML.preprocessing.emg_envelope import detect_emg_columns, flat_emg_channels
from ML.preprocessing.flb_reader import _read_header, read_flb
from ML.preprocessing.trials import ACTIVE_STD_THRESHOLD, POSITION_COL, TORQUE_COL, classify_trials


def _sessions(trials, key, lines):
    """Per-trial lines and session totals; returns (passive, active kept, s1, s2) as the bundle splits them."""
    mvc, passive, active = classify_trials(trials)
    kind = {df.attrs['trial_index']: k for k, dfs in (('MVC', mvc), ('passive', passive), ('active', active))
            for df in dfs}
    lines.append(f'Trials: {len(trials)} (MVC {len(mvc)}, passive {len(passive)}, active {len(active)})')
    passive, kept, s1, s2 = _split_trials(trials, key)
    kept_idx = {df.attrs['trial_index'] for df in kept}

    lines.append(f'  {"#":>3}  {"comment":<34} {"type":<8} {"comment":<8} {"used":<4} {"angle":>7} {"dur":>7}')
    for df in trials:
        i = df.attrs['trial_index']
        used = 'S1' if i in s1 else 'S2' if i in s2 else '-'
        note = ''
        if kind[i] == 'active' and i not in kept_idx:
            note = f'  dropped: torque SD above {ACTIVE_STD_THRESHOLD:g} Nm'
        elif kind[i] == 'passive' and i in kept_idx:
            note = '  listed in TRIAL_OVERRIDES: used as active'
        pos = df[POSITION_COL]
        dur = np.isfinite(pos).sum() * df.attrs['domainIncr']         # recorded part; the rest is NaN
        if np.isfinite(pos).sum() < len(df):
            note += f'  NaN after {dur:.1f} s of {len(df) * df.attrs["domainIncr"]:.1f} s'
        comment = df.attrs.get('comment', '').strip()[:34]
        lines.append(f'  {i + 1:>3}  {comment:<34} {kind[i]:<8} {df.attrs.get("session") or "-":<8} {used:<4} '
                     f'{np.nanmean(pos):>7.3f} {dur:>6.1f}s{note}')

    for name, idx in (('S1', s1), ('S2', s2)):
        lines.append(f'{name}: {len(idx)} trials ({", ".join(str(i + 1) for i in sorted(idx))})')
    ov = TRIAL_OVERRIDES.get(key, {})
    if 'test' in ov and 'retest' in ov:
        lines.append('NOTE: sessions from TRIAL_OVERRIDES in ML/config.py (the comments are not used for them)')
    else:
        unl = sorted(i for i in kept_idx if trials[i].attrs.get('session') is None)
        if unl:
            where = 'were put in session 1' if set(unl) <= s1 else 'are not used'
            lines.append(f'WARNING: {len(unl)} active trials have no session in their comment and {where}: '
                         f'{", ".join(str(i + 1) for i in unl)}; if that is wrong, list each session\'s trials '
                         f'in TRIAL_OVERRIDES')
    for name, idx in (('S1', s1), ('S2', s2)):
        if not idx:
            lines.append(f'WARNING: session {name} has no trials')
    return passive, kept, s1, s2


def _passive(key, passive, lines):
    if key in PASSIVE_TORQUE_OVERRIDES:
        lines.append('Passive torque: worksheet (PASSIVE_TORQUE_OVERRIDES)')
        return
    maps = _passive_maps(key, passive)
    if not maps['S1'] and not maps['S2']:
        lines.append('WARNING: no passive torque (no static relaxed holds and no METADATA_PASSIVE entry)')
    elif key in METADATA_PASSIVE and maps['S1'] == sorted(METADATA_PASSIVE[key]):
        lines.append(f'Passive torque: METADATA_PASSIVE ({len(maps["S1"])} angles)')
    else:
        lines.append(f'Passive torque: static holds (S1: {len(maps["S1"])} angles, S2: {len(maps["S2"])} angles)')
        for name in ('S1', 'S2'):
            if not maps[name]:
                lines.append(f'WARNING: no passive torque in session {name}')


def _header_names(path, order, lines):
    """The channel names in the first trial's header, and a NOTE when the header names none (the reader then assumes
    the standard order, which nothing in the file can confirm)."""
    with open(path, 'rb') as f:
        names = (_read_header(f) or {}).get('chanName', [])
    named = bool(names) and all(c not in ('DEFAULT', '') for c in names)
    ignored = '  (not used: IES01 order)' if named and order.upper() == 'IES01' else ''
    lines.append('Header channel names: ' + (', '.join(names) + ignored if named else 'none'))
    if not named:
        lines.append(f'NOTE: the file header names no channels, so the {order} channel order is assumed: check the '
                     'Channels line against the recording sheet')


def report(subject=None, file=None, channel_order='default'):
    """(lines to print, ok) for a registered ``subject`` or an unregistered ``file``; ok is False on any WARNING or
    ERROR line."""
    lines = []
    try:
        if subject is not None:
            path, order = recording(subject)
        else:
            path, order = file, channel_order
        lines.append(f'File: {path} (channel order {order})')
        trials = read_flb(path, subject_id=order)
        if not trials:
            raise ValueError('no trials in the file')
        _header_names(path, order, lines)
        lines.append('Channels: ' + ', '.join(c for c in trials[0].columns if c != 'time'))
        for col in (POSITION_COL, TORQUE_COL):
            if col not in trials[0].columns:
                raise ValueError(f'no {col!r} channel: rename it in _CANONICAL_NAMES in ML/preprocessing/flb_reader.py')
        key = subject or ''                     # '' matches no override
        passive, kept, s1, s2 = _sessions(trials, key, lines)
        _passive(key, passive, lines)
        emg = detect_emg_columns(trials[0])
        lines.append('EMG channels: ' + ', '.join(emg))
        used = [df for df in kept if df.attrs['trial_index'] in s1 | s2]
        flat = flat_emg_channels(used, emg) if used else []
        lines.append(f'WARNING: no EMG signal in {flat}' if flat else 'EMG: every channel has signal')
    except (ValueError, OSError) as e:
        lines.append(f'ERROR: {e}')
        if subject is not None and 'not in ML.config.SUBJECTS' in str(e):
            lines.append('(for a recording not registered yet: --file path/to/X.flb)')
        return lines, False

    if subject is not None:
        try:
            lines.append(f'load_subject: OK, {len(load_subject(subject)["active"])} active trials')
        except (ValueError, OSError) as e:
            lines.append(f'load_subject: ERROR: {e}')
    return lines, not any('WARNING' in l or 'ERROR' in l for l in lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('subject', nargs='?', help='a person in ML.config.SUBJECTS')
    ap.add_argument('--file', help='an .flb recording not registered yet')
    ap.add_argument('--channel-order', default='default', choices=['default', 'IES01'],
                    help='with --file: IES01 for the IES/HM channel order')
    a = ap.parse_args(argv)
    if (a.subject is None) == (a.file is None):
        ap.error('give a subject or --file, not both')
    lines, ok = report(a.subject, a.file, a.channel_order)
    print('\n'.join(lines))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
