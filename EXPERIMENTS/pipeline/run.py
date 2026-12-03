"""
Run ONE experiment configuration for one subject and one seed, trained on session 1 and tested on session 2.

    python -m EXPERIMENTS.pipeline.run --exp FE_A0 --subject JM \
        --seed 0 --threads 1

The configuration is read from EXPERIMENTS/configs/<exp>.json: the defaults in settings.BASE updated with the spec's
"changes".

Data building, passive torque, EMG scaling and the training loops come from ML/dataset and ML/training. The training schedule is ML.config.TRAINING (Nadam
0.003, batch 64, at most 400 epochs, learning rate x 0.5 after 6 flat epochs, early stop after 15); a spec may set
lr and batch.

Outputs: EXPERIMENTS/runs/<exp>/<subject>/seed<k>.{npz,json}, or DIR/... with --out-root DIR, and the trained
model as seed<k>.pkl (model_file.py; --no-model skips it).
Every run writes there, whatever its spec; the registered studies' results folders are never written. Runs of a
pre-registered study's specs (EXPERIMENTS/protocol/protocol.STUDIES: ids TS2_ / FE_ / RP_) also record the hash of
the study's protocol file and follow its rules. Every run records its provenance (commit, recordings' SHA-256)
and config hash.
--sine (replication runs) also predicts the person's sine trials after training (pipeline/sine.py).

Settings: settings.py. Model building and fitting: fitters.py. Saving: outputs.py.
"""
import argparse
import os
import time

from EXPERIMENTS import paths as P
from EXPERIMENTS.pipeline.fitters import fit
from EXPERIMENTS.pipeline.settings import DIRECTION, load_config
from EXPERIMENTS.protocol.protocol import STUDIES, study_of

RCFG_KEYS = ('passive', 'window', 'state')     # the settings ML.dataset.prepare reads


def protocol_hash(protocol_file=STUDIES['study_v2'].protocol_file):
    from EXPERIMENTS.pipeline.provenance import sha256_file
    h = sha256_file(str(protocol_file))
    if h is None:
        raise SystemExit(f'study runs need the protocol file {protocol_file}')
    return h


def _sine_records(subject):
    """The person's two sine trials (EXPERIMENTS/protocol/replication_sine.json), processed like the active trials."""
    from EXPERIMENTS.pipeline import sine as SN
    return SN.load_trials(subject, SN.trial_numbers(subject))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', required=True)
    ap.add_argument('--subject', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--save-weights', action='store_true', help='also save the trained weights next to the results')
    ap.add_argument('--no-model', action='store_true', help='do not save the model file (seed<k>.pkl)')
    ap.add_argument('--out-root', default=None,
                    help='write this run under DIR/<exp>/... instead of EXPERIMENTS/runs')
    ap.add_argument('--sine', action='store_true',
                    help='also predict the person\'s sine trials (replication_sine.json)')
    a = ap.parse_args(argv)
    a.direction = DIRECTION          # always session 1 → session 2; not an option

    from EXPERIMENTS.pipeline import provenance as PV
    spec, cfg = load_config(a.exp)
    st = study_of(a.exp)
    prov = PV.collect(threads=a.threads, protocol_hash=protocol_hash(st.protocol_file) if st else None,
                      subject=a.subject)

    import tensorflow as tf
    try:
        tf.config.threading.set_intra_op_parallelism_threads(a.threads)
        tf.config.threading.set_inter_op_parallelism_threads(max(1, a.threads))
    except RuntimeError:          # TensorFlow already started in this process: keep its settings
        pass

    from ML.dataset.prepare import prepare

    t0 = time.time()
    data, details = prepare(a.subject, {k: cfg[k] for k in RCFG_KEYS})
    if st:
        from EXPERIMENTS.pipeline.common_targets import check_common_targets
        try:
            check_common_targets(data['train_recs'])
        except ValueError as e:
            raise SystemExit(f'{a.subject}: {e}')
    if a.sine:
        from EXPERIMENTS.pipeline import sine as SN
        from ML.dataset import bundle as BD
        data = SN.add(data, cfg, _sine_records(a.subject), BD.load_subject(a.subject)['maps'])
    t_prep = time.time() - t0
    root = a.out_root or str(P.RUNS)
    out = os.path.join(root, a.exp, a.subject)
    os.makedirs(out, exist_ok=True)
    stem = os.path.join(out, f'seed{a.seed}')
    weights = f'{stem}.weights.h5' if a.save_weights or not a.no_model else None   # the model file is built from it
    pred, info = fit(data, cfg, a.seed, save_weights=weights)
    t_train = time.time() - t0 - t_prep

    val_pred = info.pop('val_pred')
    extra_pred = info.pop('extra_pred', None)
    res = {'experiment': a.exp, 'subject': a.subject, 'direction': a.direction, 'seed': a.seed,
           'config': cfg, 'hypothesis': spec.get('hypothesis'), 'details': details,
           'train_info': info,
           'n_windows': {p: int(len(data[f'y_{p}'])) for p in ('train', 'val', 'test')},
           'prep_s': t_prep, 'train_s': t_train, 'config_hash': PV.config_hash(cfg), 'provenance': prov}
    if a.sine:
        res['sine'] = {'protocol_hash': protocol_hash(SN.PROTOCOL_FILE)}
    from EXPERIMENTS.pipeline.outputs import write_run
    write_run(stem, data, pred, val_pred, res)
    if a.sine:
        SN.write(stem, data, extra_pred)
    model_note = ''
    if a.no_model:
        if os.path.exists(f'{stem}.pkl'):        # an earlier run's model would not match these results
            os.remove(f'{stem}.pkl')
    else:
        from EXPERIMENTS.pipeline.model_file import write_model
        try:
            model_note = f', model saved (check {write_model(stem, weights, data, cfg, res, pred):.1e} Nm)'
        finally:                                  # the weights go even when the check fails
            if not a.save_weights:
                os.remove(weights)
    print(f'[{a.exp} {a.subject} {a.direction} s{a.seed}] {info["epochs"]} ep (best {info.get("best_epoch", "-")}) '
          f'{t_train:.0f}s{model_note}', flush=True)


if __name__ == '__main__':
    main()
