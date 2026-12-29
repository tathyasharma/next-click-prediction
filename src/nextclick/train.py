"""Train on past sessions, pick the epoch on the validation day, never look at test."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .evaluate import cases, load, metrics, restrict, run
from .models import MAX_LEN, NextClick


def batches(d, size, rng):
    """Sessions of similar length together, so little compute goes to padding."""
    o = d["offsets"]
    n = np.minimum(o[1:] - o[:-1], MAX_LEN + 1)
    order = np.lexsort((rng.random(len(n)), n))
    chunks = [order[i:i + size] for i in range(0, len(order), size)]
    rng.shuffle(chunks)
    for c in chunks:
        width = n[c].max()
        x = np.zeros((len(c), width), np.int64)
        for r, s in enumerate(c):
            seq = d["items"][o[s + 1] - n[s]:o[s + 1]]
            x[r, :len(seq)] = seq
        yield torch.from_numpy(x)


def sampled_loss(model, h, y, q, n_neg):
    """Sampled softmax with the log-Q correction.

    Scoring all ~17k items at every step is most of the training cost. Instead each
    batch shares n_neg negatives drawn by popularity; subtracting log(expected count)
    undoes the bias that this sampling would otherwise put into the scores.
    """
    neg = torch.multinomial(q, n_neg, replacement=True)
    logq = torch.log(q * n_neg)
    pos = (h * model.emb.weight[y]).sum(1) + model.bias[y] - logq[y]
    s = h @ model.emb.weight[neg].T + model.bias[neg] - logq[neg]
    s = s.masked_fill(neg[None, :] == y[:, None], -1e9)  # the true item is not its own negative
    return F.cross_entropy(torch.cat([pos[:, None], s], 1), torch.zeros(len(y), dtype=torch.long))


def fit_epoch(model, d, n_items, opt, rng, batch=256, sched=None, n_neg=2048):
    model.train()
    freq = torch.from_numpy(np.bincount(d["items"], minlength=n_items + 1)[:n_items + 1] + 1.0).float() ** 0.75
    freq[0] = 0
    q = freq / freq.sum()
    total = count = 0
    for b in batches(d, batch, rng):
        x, y = b[:, :-1], b[:, 1:]
        mask = y > 0
        h, target = model.encode(x)[mask], y[mask]
        if n_neg:
            loss = sampled_loss(model, h, target, q, n_neg)
        else:
            loss = F.cross_entropy(model.score(h, n_items), target - 1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if sched:
            sched.step()
        total += loss.item() * int(mask.sum())
        count += int(mask.sum())
    return total / count


def recommender(model, n_items, batch=1024):
    @torch.no_grad()
    def f(hist, off, now=None):
        model.eval()
        out = []
        for i in range(0, len(off) - 1, batch):
            rows = range(i, min(i + batch, len(off) - 1))
            x = np.zeros((len(rows), MAX_LEN), np.int64)
            length = np.zeros(len(rows), np.int64)
            for r, q in enumerate(rows):
                h = hist[off[q]:off[q + 1]][-MAX_LEN:]
                x[r, :len(h)], length[r] = h, len(h)
            x = x[:, :length.max()]
            s = model(torch.from_numpy(x), torch.from_numpy(length), n_items)
            out.append(s.topk(20).indices.numpy() + 1)
        return np.concatenate(out)
    return f


def save(model, path, **extra):
    torch.save({"config": model.config, "state": model.state_dict(), **extra}, path)


def load_model(path):
    ck = torch.load(path, weights_only=True)
    model = NextClick(**ck["config"])
    model.load_state_dict(ck["state"])
    return model.eval(), ck


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["gru", "transformer"])
    p.add_argument("--data", default="data")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--layers", type=int, default=1)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out")
    p.add_argument("--fresh", action="store_true",
                   help="reference run: full retrain on the 14 days just before the last test day")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    stats = json.load(open(f"{a.data}/stats.json"))
    train, day = load(f"{a.data}/train.npz"), 0
    n_items = stats["train_items"]
    if a.fresh:
        day = 7
        n_items = stats["days"][7]["vocab_before"]
        train = restrict(recent_window(a.data, 7), n_items)
    capacity = len(np.load(f"{a.data}/vocab.npy"))
    model = NextClick(a.kind, capacity, layers=a.layers)
    freq = np.bincount(train["items"], minlength=capacity + 1)[:capacity + 1] + 1.0
    with torch.no_grad():  # start from item popularity rather than from nothing
        model.bias.copy_(torch.from_numpy(np.log(freq / freq.sum())).float())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    steps = a.epochs * (len(train["start"]) // 256 + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    val = cases(load(f"{a.data}/eval_{day}.npz"), n_items)
    fallback = np.argsort(-np.bincount(train["items"], minlength=n_items + 1)[1:])[:20] + 1
    out = Path(a.out or f"artifacts/{a.kind}.pt")
    out.parent.mkdir(exist_ok=True)
    best, log, t0 = -1, [], time.time()
    for e in range(a.epochs):
        loss = fit_epoch(model, train, n_items, opt, rng, sched=sched)
        # The fresh run has no validation day of its own: it keeps the last epoch and reports nothing here.
        m = {} if a.fresh else {k: float(v) for k, v in metrics(run(recommender(model, n_items), val, fallback), val).items()}
        log.append({"epoch": e + 1, "loss": loss, "minutes": (time.time() - t0) / 60, **m})
        print(json.dumps(log[-1]), flush=True)
        if a.fresh or m["mrr@20"] > best:
            best = m.get("mrr@20", 0)
            save(model, out, epoch=e + 1)
    Path("results").mkdir(exist_ok=True)
    json.dump(log, open(f"results/train_{out.stem}.json", "w"), indent=2)


def recent_window(data, day, train_days=14):
    """The last `train_days` days known before test day `day`."""
    parts = [load(f"{data}/train.npz")] + [load(f"{data}/update_{d}.npz") for d in range(day)]
    items = np.concatenate([x["items"] for x in parts])
    lengths = np.concatenate([np.diff(x["offsets"]) for x in parts])
    start = np.concatenate([x["start"] for x in parts])
    offsets = np.r_[0, np.cumsum(lengths)]
    lo = np.searchsorted(start, start.max() // 86_400_000 * 86_400_000 - (train_days - 1) * 86_400_000)
    return {"items": items[offsets[lo]:], "offsets": offsets[lo:] - offsets[lo], "start": start[lo:]}


if __name__ == "__main__":
    main()
