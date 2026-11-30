"""
Run ONE experiment configuration for one subject and one seed, trained on session 1 and tested on session 2.

    python -m EXPERIMENTS.pipeline.run --exp FE_A0 --subject JM \
        --seed 0 --threads 1

The configuration is read from EXPERIMENTS/configs/<exp>.json: the defaults in settings.BASE updated with the spec's
"changes".

Data building, passive torque, EMG scaling and the training loops come from ML/dataset and ML/training. As in the original split,
the last validation window of every training trial is dropped. The training schedule is ML.config.TRAINING (Nadam
0.003, batch 64, at most 400 epochs, learning rate x 0.5 after 6 flat epochs, early stop after 15); a spec may set
lr and batch.

Outputs: EXPERIMENTS/results/<exp>/<subject>/<direction>/seed<k>.{npz,json}
Runs of a pre-registered study (EXPERIMENTS/protocol/protocol.STUDIES; study v2: ids TS2_ / FE_) write to the
study's folder (EXPERIMENTS/results_v2/) instead and record the hash of the study's protocol file. Every run records
its provenance (commit, uncommitted code, recordings' SHA-256) and config hash; the analyses refuse a run made on
uncommitted code, but the run itself always starts. --out-root DIR writes this run under DIR
instead (checks; the study's rules still apply). --sine (replication runs) also predicts the person's sine trials
after training (pipeline/sine.py) and writes to EXPERIMENTS/results_sine.

Settings: settings.py. Model building and fitting: fitters.py. Saving: outputs.py.
"""
import argparse
import os
import time

from EXPERIMENTS import paths as P
from EXPERIMENTS.pipeline.fitters import drop_last_val_window, fit
from EXPERIMENTS.pipeline.settings import DIRECTION, load_config
from EXPERIMENTS.protocol.protocol import STUDIES, study_of

RESULTS = str(P.RESULTS)
RESULTS_V2 = str(P.RESULTS_V2)
RCFG_KEYS = ('passive', 'window', 'state')     # the settings ML.dataset.prepare reads


def results_root(exp):
    """Results folder of a spec: its study's folder, or EXPERIMENTS/results for runs outside a study."""
    st = study_of(exp)
    if st is None:
        return RESULTS
    return RESULTS_V2 if st.results == P.RESULTS_V2 else str(st.results)


def protocol_hash(protocol_file=STUDIES['study_v2'].protocol_file):
    from EXPERIMENTS.pipeline.provenance import sha256_file
    h = sha256_file(str(protocol_file))
    if h is None:
        raise SystemExit(f'study runs need the protocol file {protocol_file}')
    return h


def _sine_records(subject):
    """The person's two sine trials (EXPERIMENTS/protocol/replication_sine.json), processed like the active trials."""
    from EXPERIMENTS.pipeline import sine as SN
    from ML.dataset.bundle import load_trials
    return load_trials(subject, SN.trial_numbers(subject))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', required=True)
    ap.add_argument('--subject', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--save-weights', action='store_true', help='also save the trained weights next to the results')
    ap.add_argument('--out-root', default=None,
                    help='write this run under DIR/<exp>/... instead of the results folder (checks)')
    ap.add_argument('--sine', action='store_true',
                    help='also predict the person\'s sine trials (replication_sine.json); writes to results_sine')
    a = ap.parse_args(argv)
    a.direction = DIRECTION          # always session 1 → session 2; not an option

    from EXPERIMENTS.pipeline import provenance as PV
    spec, cfg = load_config(a.exp)
    st = study_of(a.exp)
    prov = PV.collect(threads=a.threads, protocol_hash=protocol_hash(st.protocol_file) if st else None,
                      subject=a.subject, spec_path=os.path.join(str(P.CONFIGS), f'{a.exp}.json'))

    import tensorflow as tf
    try:
        tf.config.threading.set_intra_op_parallelism_threads(a.threads)
        tf.config.threading.set_inter_op_parallelism_threads(max(1, a.threads))
    except RuntimeError:          # TensorFlow already running in this process (tests): keep its settings
        pass

    from ML.dataset.prepare import prepare

    t0 = time.time()
    data, details = prepare(a.subject, {k: cfg[k] for k in RCFG_KEYS})
    if st:
        from ML.dataset.splits import check_common_targets
        try:
            check_common_targets(data['train_recs'])
        except ValueError as e:
            raise SystemExit(f'{a.subject}: {e}')
    data = drop_last_val_window(data)
    if a.sine:
        from EXPERIMENTS.pipeline import sine as SN
        from ML.dataset import bundle as BD
        data = SN.add(data, cfg, _sine_records(a.subject), BD.load_subject(a.subject)['maps'])
    t_prep = time.time() - t0
    root = a.out_root or (str(P.RESULTS_SINE) if a.sine else results_root(a.exp))
    out = os.path.join(root, a.exp, a.subject, a.direction)
    os.makedirs(out, exist_ok=True)
    pred, info = fit(data, cfg, a.seed,
                      save_weights=os.path.join(out, f'seed{a.seed}.weights.h5') if a.save_weights else None,
                      protocol_file=st.protocol_file if st else STUDIES['study_v2'].protocol_file)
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
    write_run(os.path.join(out, f'seed{a.seed}'), data, pred, val_pred, res)
    if a.sine:
        SN.write(os.path.join(out, f'seed{a.seed}'), data, extra_pred)
    print(f'[{a.exp} {a.subject} {a.direction} s{a.seed}] {info["epochs"]} ep (best {info.get("best_epoch", "-")}) {t_train:.0f}s',
          flush=True)


if __name__ == '__main__':
    main()
