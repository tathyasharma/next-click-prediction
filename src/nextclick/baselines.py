"""Baselines that a neural model has to beat to be worth its cost."""
import numpy as np
from numba import njit, prange


class Popularity:
    """Most clicked items in the training window."""

    def fit(self, items, offsets, vocab_size, start=None):
        self.top = np.argsort(-np.bincount(items, minlength=vocab_size + 1)[1:], kind="stable")[:20] + 1
        return self

    def recommend(self, hist, hist_off, now=None):
        return np.tile(self.top, (len(hist_off) - 1, 1))


@njit(cache=True)
def _pairs(items, offsets):
    n = len(items) - (len(offsets) - 1)
    a, b = np.empty(n, np.int64), np.empty(n, np.int64)
    j = 0
    for s in range(len(offsets) - 1):
        for i in range(offsets[s], offsets[s + 1] - 1):
            a[j], b[j] = items[i], items[i + 1]
            j += 1
    return a[:j], b[:j]


class Markov:
    """What people clicked right after the current item, by count."""

    def fit(self, items, offsets, vocab_size, start=None):
        a, b = _pairs(items, offsets)
        key, count = np.unique(a * (vocab_size + 1) + b, return_counts=True)
        a, b = key // (vocab_size + 1), key % (vocab_size + 1)
        order = np.lexsort((-count, a))
        a, b = a[order], b[order]
        self.table = np.zeros((vocab_size + 1, 20), np.int64)
        first = np.searchsorted(a, a)
        rank = np.arange(len(a)) - first
        keep = rank < 20
        self.table[a[keep], rank[keep]] = b[keep]
        return self

    def recommend(self, hist, hist_off, now=None):
        return self.table[hist[hist_off[1:] - 1]]


@njit(cache=True)
def _index(items, offsets, vocab_size):
    """Item -> sessions containing it, newest first (sessions are stored oldest first)."""
    last = np.full(vocab_size + 1, -1, np.int64)
    ptr = np.zeros(vocab_size + 2, np.int64)
    for s in range(len(offsets) - 1):
        for i in range(offsets[s], offsets[s + 1]):
            if last[items[i]] != s:
                last[items[i]] = s
                ptr[items[i] + 1] += 1
    ptr = np.cumsum(ptr)
    fill, inv = ptr[:-1].copy(), np.empty(ptr[-1], np.int32)
    last[:] = -1
    for s in range(len(offsets) - 2, -1, -1):
        for i in range(offsets[s], offsets[s + 1]):
            it = items[i]
            if last[it] != s:
                last[it] = s
                inv[fill[it]] = s
                fill[it] += 1
    return ptr, inv


@njit(parallel=True, cache=True)
def _knn(hist, hoff, now, items, offsets, start, ptr, inv, idf, k, m, decay_days, hist_decay):
    n = len(hoff) - 1
    out = np.zeros((n, 20), np.int64)
    for q in prange(n):
        sim, lastpos = {0: 0.0}, {0: 0}
        h = hist[hoff[q]:hoff[q + 1]][-15:]
        L, seen = len(h), {0: True}
        for back in range(L):
            it = h[L - 1 - back]
            if it in seen:
                continue
            seen[it] = True
            w = hist_decay ** back * idf[it]
            for p in range(ptr[it], min(ptr[it + 1], ptr[it] + m)):
                s = inv[p]
                if s in sim:
                    sim[s] += w
                else:
                    sim[s] = w
                    lastpos[s] = it          # most recent shared item
        ns = len(sim)
        ids, val = np.empty(ns, np.int64), np.empty(ns)
        j = 0
        for s, v in sim.items():
            if v > 0:
                ids[j] = s
                val[j] = v * np.exp(-(now[q] - start[s]) / 86_400_000 / decay_days)
                j += 1
        ids, val = ids[:j], val[:j]
        order = np.argsort(-val)[:k]
        score = {0: 0.0}
        for o in order:
            s, anchor = ids[o], lastpos[ids[o]]
            a, b = offsets[s], offsets[s + 1]
            pos = b
            for i in range(a, b):
                if items[i] == anchor:
                    pos = i
            for i in range(a, b):
                if i == pos:
                    continue
                gain = val[o] / (abs(i - pos) if i > pos else 2.0 * (pos - i))
                score[items[i]] = score.get(items[i], 0.0) + gain
        c_items, c_val = np.empty(len(score), np.int64), np.empty(len(score))
        j = 0
        for it, v in score.items():
            c_items[j], c_val[j] = it, v
            j += 1
        c_val[c_items == 0] = -1
        top = np.argsort(-c_val)[:20]
        for r in range(len(top)):
            if c_val[top[r]] > 0:
                out[q, r] = c_items[top[r]]
    return out


class SessionKNN:
    """Weighted session nearest neighbours, in the spirit of V-SKNN / VSTAN.

    Finds past sessions sharing items with this one (recent items and rare items
    count more, old sessions count less) and recommends what sat near the match.
    """

    def __init__(self, k=200, m=1000, decay_days=10.0, hist_decay=0.7):
        self.p = (k, m, decay_days, hist_decay)

    def fit(self, items, offsets, vocab_size, start):
        self.items, self.offsets, self.start = items, offsets, start
        self.ptr, self.inv = _index(items, offsets, vocab_size)
        self.idf = np.log(len(start) / (1 + np.diff(self.ptr))).astype(np.float64)
        return self

    def recommend(self, hist, hist_off, now):
        return _knn(hist, hist_off, now, self.items, self.offsets, self.start,
                    self.ptr, self.inv, self.idf, *self.p)
