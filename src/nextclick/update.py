"""Daily warm-start update: fine-tune yesterday's model on yesterday's clicks.

The embedding table is allocated with spare rows, and new items only ever take
new ids, so nothing has to be rebuilt when the catalogue grows.
"""
import argparse
import copy
import json
import time

import numpy as np
import torch

from .evaluate import load, restrict
from .train import fit_epoch, load_model, save


def warm_start_new_items(model, day, old_n, new_n):
    """A new item starts as the average of the items it was clicked next to."""
    if new_n <= old_n:
        return
    items, o = day["items"], day["offsets"]
    around = {i: [] for i in range(old_n + 1, new_n + 1)}
    for s in range(len(o) - 1):
        seq = items[o[s]:o[s + 1]]
        fresh = seq[(seq > old_n) & (seq <= new_n)]
        if len(fresh):
            old = seq[seq <= old_n]
            for f in fresh:
                around[int(f)].extend(old.tolist())
    with torch.no_grad():
        mean = model.emb.weight[1:old_n + 1].mean(0)
        for i, nb in around.items():
            model.emb.weight[i] = model.emb.weight[nb].mean(0) if nb else mean
            model.bias[i] = model.bias[1:old_n + 1].median()


def daily_update(model, day, old_n, new_n, epochs=2, lr=5e-4, seed=0):
    torch.manual_seed(seed)
    model = copy.deepcopy(model)
    warm_start_new_items(model, day, old_n, new_n)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        fit_epoch(model, day, new_n, opt, rng)
    return model.eval()


def main():
    """Walk forward through the test week. The model for day d has seen clicks up to day d-1 only."""
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["gru", "transformer"])
    p.add_argument("--data", default="data")
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    stats = json.load(open(f"{a.data}/stats.json"))
    model, n = load_model(f"artifacts/{a.kind}.pt")[0], stats["train_items"]
    for d in range(1, 8):
        new_n, t = stats["days"][d]["vocab_before"], time.time()
        model = daily_update(model, restrict(load(f"{a.data}/update_{d - 1}.npz"), new_n), n, new_n, seed=d)
        n = new_n
        save(model, f"artifacts/{a.kind}_live_{d}.pt", n_items=n, seconds=time.time() - t)
        print(d, n, round(time.time() - t, 1), flush=True)


if __name__ == "__main__":
    main()
