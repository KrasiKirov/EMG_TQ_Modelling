"""Training for one prepared run: the two fitters (windowed LSTM, carried-state LSTM). Called by run.py."""
import numpy as np


def fit_carry(data, cfg, seed, save_weights=None):
    """state='carry': train ML.training.carried on whole trials; return test predictions on the same samples
    (and in the same order) as the windowed model's data['y_test'] / data['meta_test']."""
    from ML.training import carried as ST
    train, test = data['streams']['train'], data['streams']['test']
    preds, info = ST.fit_predict_carry(train, test, chunk=cfg['chunk'] or cfg['window'], units=cfg['units'],
                                       layers=cfg['layers'], dropout=cfg['dropout'], seed=seed, lr=cfg['lr'],
                                       extra=data['streams'].get('extra'), save_weights=save_weights)
    vs = {s['rec']['idx']: v for s, v in zip(train, info.pop('val_streams'))}
    mv = data['meta_val']
    val_pred = np.array([vs[int(i)][j] for i, j in zip(mv['trial'], mv['last'])], np.float64)
    info.update(val_pred=val_pred, val_mae=float(np.mean(np.abs(val_pred - data['y_val']))))
    by_trial = {s['rec']['idx']: (s, pr) for s, pr in zip(test, preds)}
    meta = data['meta_test']
    pred = np.empty(len(meta['trial']))
    for i in np.unique(meta['trial']):
        rows = np.where(meta['trial'] == i)[0]
        s, pr = by_trial[int(i)]
        pred[rows] = pr[meta['last'][rows]]
        assert np.allclose(np.asarray(s['y'])[meta['last'][rows]], data['y_test'][rows])
    return pred, info


def fit(data, cfg, seed, *, save_weights=None):
    """Fit the model ``cfg`` asks for on ``data`` (from ML.dataset.prepare): returns (test predictions,
    info). info['val_pred'] holds the validation predictions."""
    from ML.training import windowed as RT
    if cfg['state'] == 'carry':
        return fit_carry(data, cfg, seed, save_weights=save_weights)
    return RT.fit_predict(data, cfg['units'], cfg['layers'], cfg['dropout'], seed=seed, lr=cfg['lr'],
                          batch=cfg['batch'], save_weights=save_weights)
