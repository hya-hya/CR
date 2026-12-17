"""Deterministic scratch-only holdout. No historically scored test replay enters it."""

import hashlib
import numpy as np


def replay_group(rows):
    # Group duplicate histories even when an unobservable opponent coordinate differs.
    visible = rows[rows[:, 0] >= 2]
    visible[visible[:, 1] == 1, 2] = 0
    return hashlib.sha256(visible).digest()


def scratch_partition(z, n, canonical, salt):
    train, dev, _historical_test = canonical
    starts = n.cumsum() - n
    mask = np.zeros(len(train), dtype=bool)
    prefix = salt.to_bytes(8, "big")
    for k, i in enumerate(train):
        group = replay_group(z[starts[i]:starts[i] + n[i]])
        h = hashlib.sha256(prefix + group).digest()
        mask[k] = int.from_bytes(h[:8], "big") % 40 == 0
    if not mask.any() or mask.all():
        raise ValueError("scratch holdout split is empty")
    return train[~mask], dev, train[mask]
