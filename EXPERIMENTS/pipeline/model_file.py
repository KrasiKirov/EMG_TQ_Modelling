"""
The model file a run saves next to its results: <stem>.pkl, a pickled dict with the trained Keras model and what is
needed to use it on new data (input order, EMG scale, passive torque maps, scores, versions). Written by run.py.

    import pickle
    obj = pickle.load(open('EXPERIMENTS/runs/FE_A0/JM/seed10.pkl', 'rb'))
    obj['model'], obj['how_to_predict'], obj['inputs']['emg_scale']

Check: the model read back from the file must give the run's own predictions on the first session-2 trial
(within CHECK_NM); otherwise the run fails with no model file (an earlier run's is removed too) and keeps its results.
"""
import os
import pickle
import platform

import numpy as np

CHANNELS = ['GM', 'GL', 'SOL', 'TA']
CHECK_NM = 1e-3


def length_steps(cfg):
    """Window length (reset) or training window (carried state), in 10 ms steps."""
    return cfg['window'] if cfg['state'] == 'reset' else cfg['chunk'] or cfg['window']


def build(cfg, n_features, weights):
    """The run's network with its trained weights loaded."""
    if cfg['state'] == 'carry':
        from ML.training.carried import build_seq
        model = build_seq(n_features, cfg['units'], cfg['layers'], cfg['dropout'])
    else:
        from ML.models.lstm import build_lstm
        model = build_lstm(cfg['window'], n_features, cfg['units'], cfg['layers'], cfg['dropout'])
    model.load_weights(weights)
    return model


def predict_trial(model, cfg, data, trial):
    """(rows of data['y_test'] in this session-2 trial, the model's predictions for those rows)."""
    meta = data['meta_test']
    rows = np.where(meta['trial'] == trial)[0]
    if cfg['state'] == 'reset':
        return rows, model.predict(data['X_test'][rows], verbose=0, batch_size=4096).ravel()
    from ML.training.carried import run_streams
    s = next(s for s in data['streams']['test'] if s['rec']['idx'] == trial)
    p = run_streams(model, np.asarray(s['X'], np.float32)[None], chunk=max(length_steps(cfg), 200))[0]
    return rows, p[meta['last'][rows]]


def describe(model, cfg, data, res, pred):
    """The dict saved in the model file."""
    import keras
    import tensorflow as tf
    steps = length_steps(cfg)
    length_s = steps / 100
    total = cfg['passive'] == 'none'
    y = data['y_test'].astype(np.float64)
    return {
        'model': model,
        'subject': res['subject'],
        'kind': 'reset windows' if cfg['state'] == 'reset' else 'carried state',
        'length_s': length_s,
        'how_to_predict': (
            f'input (n, {steps}, 5): windows of the last {length_s:g} s at 100 Hz; output (n, 1): torque at each '
            'window\'s last sample' if cfg['state'] == 'reset' else
            'model([x, h0, c0, ...]) with x (1, T, 5) at 100 Hz and zero (1, units) start states for each LSTM layer; '
            'feed the trial in windows, passing the returned states on as NumPy arrays (np.asarray); output (1, T, 1) '
            'torque per sample. '
            f'Trained on {length_s:g} s windows with the state carried between them.'),
        'inputs': {
            'order': CHANNELS + ['ankle angle (rad)'],
            'rate_hz': 100,
            'emg_envelope': '1 kHz raw EMG: band-pass 30-300 Hz (Butterworth 4), full-wave rectify, low-pass 2 Hz '
                            '(Butterworth 2), all causal (ML/preprocessing/emg_envelope.py); then every 10th sample',
            'emg_scale': dict(zip(CHANNELS, map(float, data['emg_scale']))),
            'emg_scale_note': 'divide each envelope by its value here (its maximum over the session-1 training part)',
        },
        'output': 'total torque (Nm)' if total else
                  'active torque (Nm) = measured torque - passive torque at the same angle',
        'passive_torque_maps': {s: [(float(a), float(t)) for a, t in m] for s, m in data['passive_maps'].items()},
        'passive_note': '(angle rad, torque Nm) per session, linear between points (ML/preprocessing/passive_map.py)'
                        + ('; not used by this model' if total else '; add it back to get total torque'),
        'config': cfg, 'spec': res['experiment'], 'seed': res['seed'],
        'scores': {'val_mae_nm': res['train_info']['val_mae'],
                   'session2_mae_nm': float(np.mean(np.abs(pred - y))),
                   'session2_note': 'mean absolute error over all session-2 samples; the dashboard reports nMAE'},
        'checks': {},
        'versions': {'python': platform.python_version(), 'tensorflow': tf.__version__, 'keras': keras.__version__,
                     'numpy': np.__version__},
        'provenance': res['provenance'],
    }


def write_model(stem, weights, data, cfg, res, pred):
    """Write <stem>.pkl from the run's saved weights and check it; returns the check's max difference (Nm)."""
    model = build(cfg, data['X_test'].shape[2], weights)
    obj = describe(model, cfg, data, res, pred)
    trial = int(data['meta_test']['trial'][0])
    path, tmp = f'{stem}.pkl', f'{stem}.pkl.tmp'
    with open(tmp, 'wb') as f:
        pickle.dump(obj, f)
    with open(tmp, 'rb') as f:
        back = pickle.load(f)['model']
    rows, mine = predict_trial(back, cfg, data, trial)
    diff = float(np.max(np.abs(mine - pred[rows])))
    if not diff <= CHECK_NM:
        os.remove(tmp)
        if os.path.exists(path):                 # an earlier run's model would not match these results
            os.remove(path)
        raise SystemExit(f'{path}: the saved model differs from the run by {diff} Nm on trial {trial}; not saved')
    obj['checks']['saved_model_vs_run_max_abs_nm'] = diff
    obj['checks']['checked_on'] = f'session-2 trial {trial}'
    with open(tmp, 'wb') as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)
    return diff
