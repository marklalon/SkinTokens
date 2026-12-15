"""Skeleton checks shared by the decoder and CPU post-processing."""

import numpy as np

from src.errors import GenerationError


def validate(joints, parents, names):
    """TokenizerPart emits the root first, then each parent before its children."""
    n = len(joints) if joints.ndim else 0
    if (n < 2 or joints.shape != (n, 3) or not np.isfinite(joints).all()
            or not np.any(joints != joints[0]) or names is None or len(names) != n):
        raise GenerationError("invalid skeleton joints")
    if (parents.shape != (n,) or parents.dtype.kind not in "iu" or parents[0] != -1
            or (parents[1:] < 0).any() or (parents[1:] >= np.arange(1, n)).any()):
        raise GenerationError("invalid skeleton hierarchy")
