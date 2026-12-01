"""The starting weights each seed gives: EXPERIMENTS/dashboard_react/src/data/seed_weights.json.

    python -m EXPERIMENTS.analysis.seed_weights

For each network size the dashboard shows (64 x 1 and last semester's 8 x 2) and each seed 10-19, builds the network
the way training does (set_random_seed, then build) and records the SHA-256 of its starting weights (same hash as
train_info.init_weights_sha256) and a few of the values. Building draws no data, so nothing is trained.
The reset builder and the carried builder are both built and must give the same weights; the window length and any
dropout rate above 0 do not change them (checked at two rates). A dropout of exactly 0 would give other weights (its
layer then draws no seed); no run uses 0.
"""
from __future__ import annotations

import json
import os

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

from EXPERIMENTS import paths as P

OUT = P.EXP / 'dashboard_react' / 'src' / 'data' / 'seed_weights.json'
NETWORKS = {'64x1': (64, 1), '8x2': (8, 2)}
SEEDS = range(10, 20)
DROPOUTS = (0.004, 0.3)                           # the lowest and highest rates the dashboard's runs use
N_FEATURES = 5


def main(argv=None):
    import numpy as np
    import tensorflow as tf
    from ML.models.lstm import build_lstm
    from ML.training.carried import build_seq
    from ML.training.weights import weights_sha256
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)

    out = {'versions': {'tensorflow': tf.__version__, 'numpy': np.__version__}, 'networks': {}}
    for name, (units, layers) in NETWORKS.items():
        rows = {}
        for seed in SEEDS:
            built = []
            for d in DROPOUTS:
                tf.keras.utils.set_random_seed(seed)
                built.append(build_lstm(50, N_FEATURES, units, layers, d))
                tf.keras.utils.set_random_seed(seed)
                built.append(build_seq(N_FEATURES, units, layers, d))
            reset = built[0]
            sha = weights_sha256(reset)
            if any(weights_sha256(m) != sha for m in built):
                raise SystemExit(f'seed_weights: {name} seed {seed}: the builders or dropout rates start differently')
            w = reset.get_weights()
            bias = w[2]                                  # first LSTM layer: gates in Keras order i, f, c, o
            if not (np.all(bias[units:2 * units] == 1) and np.all(np.delete(bias, np.s_[units:2 * units]) == 0)):
                raise SystemExit(f'seed_weights: {name} seed {seed}: unexpected starting biases')
            rows[seed] = {'sha256': sha, 'input_first': [round(float(v), 5) for v in w[0][0, :3]],
                          'output_first': [round(float(v), 5) for v in w[-2][:3, 0]]}
        out['networks'][name] = {'units': units, 'layers': layers, 'n_params': int(reset.count_params()),
                                 'shapes': [list(a.shape) for a in reset.get_weights()], 'seeds': rows}
    OUT.write_text(json.dumps(out, indent=1) + '\n')
    print(f'wrote {OUT}')


if __name__ == '__main__':
    main()
