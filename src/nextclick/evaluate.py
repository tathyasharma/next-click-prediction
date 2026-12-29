"""One scoring path shared by every method, so no method gets easier rules.

Each click after the first is a prediction. Clicks on items a method has never
seen are counted as misses ("all clicks"); the usual filtered number that ignores
them is reported alongside ("known items").
"""
import numpy as np


def load(path):
    return dict(np.load(path))


def restrict(d, n_items):
    """Drop clicks on items that were not in the vocabulary yet, then sessions left too short.

    Stored ids come from the final vocabulary, so without this a day's data would
    mention products that only qualified later.
    """
    sess = np.repeat(np.arange(len(d["start"])), np.diff(d["offsets"]))
    keep = d["items"] <= n_items
    size = np.bincount(sess[keep], minlength=len(d["start"]))
    keep &= size[sess] >= 2
    ok = size >= 2
    return {"items": d["items"][keep], "offsets": np.r_[0, np.cumsum(size[ok])], "start": d["start"][ok]}


def cases(ev, vocab_size):
    """Expand sessions into (history of known items, target) pairs."""
    hist, off, target, sess, now = [], [0], [], [], []
    it, o = ev["items"], ev["offsets"]
    for s in range(len(o) - 1):
        seq = it[o[s]:o[s + 1]]
        known = [int(x) for x in seq if 0 < x <= vocab_size]
        seen = 0
        for i in range(len(seq) - 1):
            seen += 0 < seq[i] <= vocab_size
            hist.extend(known[:seen][-20:])
            off.append(len(hist))
            target.append(int(seq[i + 1]))
            sess.append(s)
            now.append(ev["start"][s])
    target = np.array(target)
    return {"hist": np.array(hist, np.int64), "off": np.array(off, np.int64), "target": target,
            "sess": np.array(sess), "now": np.array(now, np.int64),
            "known": (target > 0) & (target <= vocab_size)}


def run(recommend, c, fallback):
    """Top-20 for every case; cases with no usable history get the popular list."""
    has = np.diff(c["off"]) > 0
    lengths = np.diff(c["off"])[has]
    top = np.tile(fallback, (len(has), 1))
    top[has] = recommend(c["hist"], np.r_[0, np.cumsum(lengths)], c["now"][has])
    return top


def hits(top, c):
    """Per-prediction hit@20 and reciprocal rank."""
    eq = (top == c["target"][:, None]) & c["known"][:, None]
    hit = eq.any(1)
    return hit.astype(float), np.where(hit, 1.0 / (eq.argmax(1) + 1), 0.0)


def metrics(top, c):
    h, rr = hits(top, c)
    k = c["known"]
    return {"recall@20": h.mean(), "mrr@20": rr.mean(),
            "recall@20_known": h[k].mean(), "mrr@20_known": rr[k].mean(), "n": len(h)}


def bootstrap_diff(a, b, groups, n=1000, seed=0):
    """95% interval for mean(a)-mean(b), resampling whole sessions, not single clicks."""
    _, g = np.unique(groups, return_inverse=True)
    d, size = np.bincount(g, a - b), np.bincount(g)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(d), len(d))
        out.append(d[i].sum() / size[i].sum())
    return float((a - b).mean()), *map(float, np.percentile(out, [2.5, 97.5]))
