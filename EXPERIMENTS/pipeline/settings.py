"""Run settings: the defaults every spec starts from, the values each setting may take, and loading a spec.

Changing BASE changes config_hash for every spec. Final runs are checked against the config stored with them
(analysis/confirm.py), not a hash recomputed from BASE, so a change here does not invalidate saved results.

Retired settings (RETIRED): run records made before they were retired still store them, at the one value the pipeline
now always uses; strip_retired drops them so those records compare with today's specs. Specs no longer list them, and
a spec that does is refused as an unknown setting. The removed code is in the git history before each date.
  2026-11-24 (full overlap only): train_stride and epoch_windows
  2026-11-26 (plain MSE only): balance
  2026-11-26 (consecutive 10 ms samples only): input_step
  2026-11-26 (never set by any spec): pf_extra and rest_weight
  2026-11-26 (study v2 values only): emg, scale_part, shuffle, extra_input, trim_end_s,
             lp_order, val_gap, metadata_passive, train_protocol and clipnorm
  2026-11-26 (causal envelope only): envelope
  2026-11-29: every spec rewritten without them
"""
from __future__ import annotations

from EXPERIMENTS.pipeline.spec import SpecError, load

BASE = dict(passive='static', units=8, layers=2, dropout=0.3, model='lstm', window=20, lr=None, state='reset',
            chunk=None, batch=None)

RETIRED = frozenset({'train_stride', 'epoch_windows', 'balance', 'input_step', 'pf_extra', 'rest_weight', 'emg',
                     'scale_part', 'shuffle', 'extra_input', 'trim_end_s', 'lp_order', 'val_gap', 'metadata_passive',
                     'train_protocol', 'clipnorm', 'envelope'})

# every run learns from session 1 and predicts session 2 (study v2 is S1→S2 only); also the results folder name
DIRECTION = 'S1toS2'


# the values each setting with a fixed set of choices may take
ALLOWED = {
    'passive': ('static', 'none'),
    'model': ('lstm',),        # 'ridge_lagged' (study v2 A1) removed 2026-11-30
    'state': ('reset', 'carry'),
}


def validate(cfg: dict) -> None:
    """Raise SpecError naming the setting if ``cfg`` has an unknown key or a value the pipeline does not run."""
    unknown = sorted(set(cfg) - set(BASE))
    if unknown:
        retired = [k for k in unknown if k in RETIRED]
        raise SpecError(f'unknown setting(s) {", ".join(unknown)}' +
                        (f' ({", ".join(retired)}: retired, see RETIRED in pipeline/settings.py)' if retired else ''))
    for key, values in ALLOWED.items():
        if cfg[key] not in values:
            raise SpecError(f'{key} must be one of {values}, got {cfg[key]!r} (other options were removed in '
                            'November 2026)')


def strip_retired(cfg: dict) -> dict:
    """``cfg`` without the retired settings."""
    return {k: v for k, v in cfg.items() if k not in RETIRED}


def load_config(exp, configs=None):
    """(raw spec dict, run settings = BASE updated with the spec's changes), validated."""
    s = load(exp, configs)
    cfg = dict(BASE, **s.changes)
    validate(cfg)
    return s.raw, cfg
