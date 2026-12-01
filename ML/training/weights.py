"""Fingerprint of a model's weights: one SHA-256 over every weight array, in layer order."""
import hashlib

import numpy as np


def weights_sha256(model) -> str:
    """SHA-256 of the model's weights (float32 bytes, in model.get_weights() order); reads them only, so it draws
    no random numbers and does not change training."""
    h = hashlib.sha256()
    for w in model.get_weights():
        a = np.ascontiguousarray(w, dtype=np.float32)
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()
