"""
Read .flb binary files into one Trial (named float64 columns plus metadata) per trial.

FLB binary format (reverse-engineered from flbio.m / flb2mat.m):
  Each trial block:
    [int32]  flb_version  (2, 3, or 4)
    [int32]  nDim
    [int32]  nReal        (number of realizations, usually 1)
    [int32]  nChan        (number of channels, usually 6)
    [int32]  chanLen      (number of samples per channel)
    [int32]  chanFormat   (2 = int16, 4 = float32)
    [int32]  stringLen
    [char×stringLen] domainName
    [float32] domainIncr  (sampling interval in seconds)
    [float32] domainStart
    [int32]  commentLen
    [char×commentLen] comment   (or 'DEFAULT' if commentLen == 0)
    for each channel:
        [int32]  nameLen
        [char×nameLen] chanName  (or 'DEFAULT' if nameLen == 0)
    [float64 × nChan] chanMin
    [float64 × nChan] chanMax
    [float32 or int16 × (chanLen × nChan × nReal)] raw data
        → reshaped to (chanLen, nChan, nReal), column-major order

Channel layout (all subjects except IES01):
    Ch1 = POS  — ankle angle (rad)
    Ch2 = TQ   — torque (Nm)
    Ch3 = GM   — Gastrocnemius Medial EMG (mV)
    Ch4 = GL   — Gastrocnemius Lateral EMG (mV)
    Ch5 = SOL  — Soleus EMG (mV)
    Ch6 = TA   — Tibialis Anterior EMG (mV)
"""

import struct
import os
import numpy as np


# Channel name map (MATLAB is 1-indexed, Python 0-indexed)
DEFAULT_CHANNEL_NAMES = ['position', 'torque', 'gm', 'gl', 'sol', 'ta']

# IES01 subject has a different channel order in the raw file
IES01_CHANNEL_ORDER = [0, 1, 3, 5, 4, 2]   # reorder to: pos, tq, gm, gl, sol, ta

# Short names to the canonical column names used throughout the pipeline.
_CANONICAL_NAMES = {
    'pos': 'position',
    'tq': 'torque',
    'mg_emg': 'gm',       # medial gastrocnemius
    'lg_emg': 'gl',       # lateral gastrocnemius
    'sol_emg': 'sol',      # soleus
    'ta_emg': 'ta',        # tibialis anterior
}


def _read_int32(f):
    raw = f.read(4)
    if not raw:
        return None
    if len(raw) != 4:
        raise IOError('Truncated FLB integer/header.')
    return struct.unpack('<i', raw)[0]


def _read_float32(f):
    return struct.unpack('<f', f.read(4))[0]


def _read_float64(f):
    return struct.unpack('<d', f.read(8))[0]


def _read_string(f, length):
    if length is None or length < 0:
        raise IOError('Invalid or truncated FLB string length.')
    if length == 0:
        return 'DEFAULT'
    raw = f.read(length)
    if len(raw) != length:
        raise IOError('Truncated FLB string.')
    return raw.decode('latin-1', errors='replace')


class Trial:
    """One trial: ``trial[name]`` is a (T,) float64 column, ``columns`` lists the names in order, ``attrs`` holds the
    metadata, ``len(trial)`` is the number of samples and ``rows(start, stop)`` a slice of every column."""

    def __init__(self, columns, attrs=None):
        self._cols = dict(columns)
        self.columns = list(self._cols)
        self.attrs = dict(attrs or {})

    def __getitem__(self, name):
        return self._cols[name]

    def __len__(self):
        return len(next(iter(self._cols.values())))

    def rows(self, start, stop=None):
        return Trial({k: v[start:stop] for k, v in self._cols.items()}, self.attrs)


# One trial header (flbrdet equivalent)

def _read_header(f):
    """Read the header of the next trial. Returns None at EOF."""
    flb_version = _read_int32(f)
    if flb_version is None:
        return None  # clean EOF

    if flb_version not in (2, 3, 4):
        raise ValueError(f"Unsupported FLB version: {flb_version}")

    h = {'version': flb_version}
    if flb_version == 2:            # version 2 has no nDim / nReal fields
        h['nDim'], h['nReal'] = 2, 1
    else:                           # versions 3 and 4 (written by flbwdet)
        h['nDim'] = _read_int32(f)
        h['nReal'] = _read_int32(f)
    h['nChan']       = _read_int32(f)
    h['chanLen']     = _read_int32(f)
    h['chanFormat']  = _read_int32(f)
    str_len          = _read_int32(f)
    h['domainName']  = _read_string(f, str_len)
    h['domainIncr']  = _read_float32(f)
    h['domainStart'] = _read_float32(f)
    comment_len      = _read_int32(f)
    h['comment']     = _read_string(f, comment_len)
    h['chanName']    = []
    for _ in range(h['nChan']):
        name_len = _read_int32(f)
        h['chanName'].append(_read_string(f, name_len))
    h['chanMin'] = [_read_float64(f) for _ in range(h['nChan'])]
    h['chanMax'] = [_read_float64(f) for _ in range(h['nChan'])]
    return h


# One trial's data block (flbrdata equivalent)

def _read_data(f, h):
    """Read the raw data block for a trial given its header dict."""
    if any(not isinstance(h[k], int) or h[k] <= 0
           for k in ('nChan', 'chanLen', 'nReal')):
        raise ValueError('Invalid FLB dimensions.')
    if h['nReal'] != 1:
        raise ValueError('Multiple FLB realizations require explicit selection; refusing to discard data.')
    n_samples = h['nChan'] * h['chanLen'] * h['nReal']

    if h['chanFormat'] == 4:
        dtype = np.dtype('<f4')
        itemsize = 4
    elif h['chanFormat'] == 2:
        dtype = np.dtype('<i2')
        itemsize = 2
    else:
        raise ValueError(f"Unknown chanFormat: {h['chanFormat']}")

    raw = f.read(n_samples * itemsize)
    if len(raw) < n_samples * itemsize:
        raise IOError("Unexpected end of file while reading data block.")

    arr = np.frombuffer(raw, dtype=dtype).astype(np.float64)
    # MATLAB reshape: (chanLen, nChan, nReal), column-major (Fortran order)
    arr = arr.reshape((h['chanLen'], h['nChan'], h['nReal']), order='F')
    return arr[:, :, 0]   # shape: (chanLen, nChan)


def read_flb(filepath, subject_id='default'):
    """
    All trials of an FLB file as Trials with columns ['time', 'position', 'torque', 'gm', 'gl', 'sol', 'ta'] and
    attrs trial_index, domainIncr (sampling interval, s), comment and source_file.
    subject_id 'IES01' applies that subject's channel order.
    """
    trials = []

    with open(filepath, 'rb') as f:
        trial_idx = 0
        while True:
            h = _read_header(f)
            if h is None:
                break   # clean EOF

            data = _read_data(f, h)   # (chanLen, nChan)

            # sampling interval (s) from the header
            Ts = float(h['domainIncr'])
            if not np.isfinite(Ts) or Ts <= 0:
                raise ValueError('FLB sampling interval must be finite and positive.')
            n_samples = data.shape[0]
            time = h['domainStart'] + np.arange(n_samples) * Ts

            # Reorder channels for IES01
            if subject_id.upper() == 'IES01':
                if data.shape[1] != 6:
                    raise ValueError('IES channel mapping expects exactly six channels.')
                data = data[:, IES01_CHANNEL_ORDER]
                # After the reorder the data follow DEFAULT_CHANNEL_NAMES; the file's header names are ignored.
                col_names = DEFAULT_CHANNEL_NAMES
            else:
                # Use channel names from the file header if available, else defaults
                file_chan_names = h.get('chanName', [])
                if file_chan_names and all(c not in ('DEFAULT', '') for c in file_chan_names):
                    col_names = [c.lower().replace(' ', '_') for c in file_chan_names]
                else:
                    col_names = DEFAULT_CHANNEL_NAMES

            # Normalize to canonical names (e.g. 'pos' -> 'position')
            col_names = [_CANONICAL_NAMES.get(c, c) for c in col_names]

            if len(col_names) != data.shape[1] or len(set(col_names)) != len(col_names):
                raise ValueError('Channel mapping must name every channel uniquely.')
            cols = {'time': time, **{name: data[:, k] for k, name in enumerate(col_names)}}
            trials.append(Trial(cols, {'trial_index': trial_idx, 'domainIncr': Ts, 'comment': h['comment'],
                                       'source_file': os.path.basename(filepath)}))
            trial_idx += 1
    return trials
