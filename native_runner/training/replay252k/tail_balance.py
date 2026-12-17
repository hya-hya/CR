"""Training-only frequency estimates for the first play of each side's cards."""

import numpy as np


def first_play_counts(z, n, train_ids, vocab):
    chosen = np.zeros(len(n), dtype=bool)
    chosen[train_ids] = True
    match = np.repeat(np.arange(len(n)), n)
    card, side = z[:, 0], z[:, 1]
    keep = chosen[match] & (card >= 2)
    keys = ((match[keep] * 2 + side[keep] - 1) * vocab + card[keep])
    return np.bincount(np.unique(keys) % vocab, minlength=vocab)


def tail_weights(counts, strength):
    weights = np.ones(len(counts), dtype=np.float32)
    known = counts > 0
    if known.any() and strength:
        f = counts[known]
        limited = np.clip((np.median(f) / f) ** strength, 0.5, 2.0)
        weights[known] = limited / np.average(limited, weights=f)
    return weights


def rare_cards(counts):
    present = np.flatnonzero(counts)
    order = present[np.lexsort((present, counts[present]))]
    rare = np.zeros(len(counts), dtype=bool)
    rare[order[: len(order) // 4]] = True
    return rare
