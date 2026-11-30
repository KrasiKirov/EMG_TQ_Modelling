"""Study v2's common validation targets (decision D24): the session-1 validation targets that every window length up
to 10 s has, so validation scores of different lengths compare on the same samples. run.py checks them for study runs;
outputs.py saves the mask as ``common`` in each run's _val.npz. Moved from ML/dataset/splits.py on 2026-11-30."""

import numpy as np

from ML.config import FS, TRAIN_FRAC

COMMON_MAX_WINDOW = 1000   # steps: the longest window of study v2 (10 s at 10 ms)
COMMON_MIN_S = 5.0         # s of common validation targets every training trial must have


def common_start(T):
    """First target index every window length up to COMMON_MAX_WINDOW validates on, so comparisons across lengths use
    the same targets: the first validation target of the longest window (its training cut plus one window span)."""
    span = COMMON_MAX_WINDOW - 1
    return 2 * span + int((T - span) * TRAIN_FRAC)


def common_mask(meta, lengths):
    """Boolean mask over validation rows: True for targets shared by every window length.
    lengths: {trial idx: number of samples in the trial}."""
    start = np.array([common_start(lengths[int(i)]) for i in meta['trial']])
    return np.asarray(meta['last']) >= start


def check_common_targets(recs):
    """Raise ValueError naming the trial if any training trial has < COMMON_MIN_S seconds of common validation targets
    (the last validation window of each trial is dropped, so targets end at T - 2)."""
    for r in recs:
        T = len(r['t'])
        avail = (T - 1 - common_start(T)) / FS
        if avail < COMMON_MIN_S:
            raise ValueError(f"trial {r['idx']} ({r['session']}, angle {r['angle']:.3f} rad) has {avail:.1f} s of "
                             f"common validation targets, fewer than {COMMON_MIN_S} s")
