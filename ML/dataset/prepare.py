"""Build the windowed train / validation / test data for one subject (used by EXPERIMENTS/pipeline/run.py).

Steps: build the subject bundle from the recording, scale the EMG on training data, build the target (measured torque minus the passive
torque of the trial's own session), cut windows.
"""

from ML.preprocessing.passive_map import lookup_passive_torque, require_map
from ML.dataset import splits
from ML.dataset.bundle import load_subject
from ML.dataset.emg_norm import normalise


def prepare(subject, cfg):
    """Return (data, details): the windowed arrays of splits.build and a summary of the choices made.

    cfg: passive ('static' or 'none'), window (steps), state ('reset' or 'carry').
    """
    bundle = load_subject(subject)
    recs = bundle['active']
    train_recs = [r for r in recs if r['session'] in splits.TRAIN_SESSIONS]
    window = cfg['window']

    feats, emg_scale = normalise(train_recs, recs, window=window)
    if cfg['passive'] == 'none':              # total torque: nothing subtracted
        targets = {r['idx']: r['tq'].copy() for r in recs}
    else:
        maps = {s: require_map(bundle['maps'].get(s, []), f'{subject} {s}') for s in sorted({r['session'] for r in recs})}
        targets = {r['idx']: r['tq'] - lookup_passive_torque(maps[r['session']], r['pos']) for r in recs}
    data = splits.build(recs, feats, targets, window=window)
    if cfg['state'] == 'carry':
        data['streams'] = splits.streams(recs, feats, targets, window=window)
    data['trial_len'] = {r['idx']: len(r['t']) for r in recs}
    data['train_recs'] = train_recs
    data['emg_scale'] = emg_scale             # per-channel divisor, saved with the model (EXPERIMENTS/pipeline/model_file.py)
    data['passive_maps'] = bundle['maps']     # (angle, torque) per session, saved with the model
    details = {'passive': {'kind': cfg['passive']}, 'emg': {'kind': 'trainmax', 'scale_part': 'train'},
               'n_windows': {p: int(len(data[f'y_{p}'])) for p in ('train', 'val', 'test')}}
    return data, details
