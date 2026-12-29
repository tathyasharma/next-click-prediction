"""Produces every number in the README: python -m nextclick.experiment"""
import json
import shutil

import numpy as np

from .baselines import Markov, Popularity, SessionKNN
from .evaluate import bootstrap_diff, cases, hits, load, metrics, restrict, run
from .train import load_model, recent_window, recommender

KNN = dict(k=300, m=1000, decay_days=15.0, hist_decay=0.5)  # chosen on validation MRR@20, 24 settings


def fit_baselines(d, n):
    a = (d["items"], d["offsets"], n, d["start"])
    return {"Popularity": Popularity().fit(*a), "Markov": Markov().fit(*a), "Session-kNN": SessionKNN(**KNN).fit(*a)}


def main(data="data"):
    stats = json.load(open(f"{data}/stats.json"))
    days, n0 = stats["days"], stats["train_items"]
    train = load(f"{data}/train.npz")
    frozen = fit_baselines(train, n0)
    popular = frozen["Popularity"].top
    nets = {"GRU": load_model("artifacts/gru.pt")[0], "Transformer": load_model("artifacts/transformer.pt")[0]}
    methods = {k: v.recommend for k, v in frozen.items()} | {k: recommender(m, n0) for k, m in nets.items()}

    # 1. Validation: this is where the model to deploy gets picked.
    c = cases(load(f"{data}/eval_0.npz"), n0)
    val = {k: metrics(run(f, c, popular), c) for k, f in methods.items()}
    best = max(nets, key=lambda k: val[k]["mrr@20"])
    print("picked", best, flush=True)

    # 2. Seven test days: frozen models vs the picked network and kNN refreshed every day.
    per_day, pooled = {}, {}
    seconds = []
    for d in range(1, 8):
        n = days[d]["vocab_before"]
        live, ck = load_model(f"artifacts/{best.lower()}_live_{d}.pt")  # made by nextclick.update
        assert ck["n_items"] == n
        seconds.append(ck["seconds"])
        win = restrict(recent_window(data, d), n)
        fresh_base = fit_baselines(win, n)
        ev = load(f"{data}/eval_{d}.npz")
        frozen_c, live_c = cases(ev, n0), cases(ev, n)
        runs = {k: (frozen_c, run(f, frozen_c, popular)) for k, f in methods.items()}
        pop_now = fresh_base["Popularity"].top
        runs[f"{best} + daily update"] = (live_c, run(recommender(live, n), live_c, pop_now))
        runs["Session-kNN + daily refresh"] = (live_c, run(fresh_base["Session-kNN"].recommend, live_c, pop_now))
        runs["Markov + daily refresh"] = (live_c, run(fresh_base["Markov"].recommend, live_c, pop_now))
        if d == 7:
            try:
                ref = load_model("artifacts/gru_fresh.pt")[0]
                runs["GRU full retrain (day 7 only)"] = (live_c, run(recommender(ref, n), live_c, pop_now))
            except FileNotFoundError:
                print("no full-retrain checkpoint; skipping that row")
        for k, (cc, top) in runs.items():
            per_day.setdefault(k, {})[d] = metrics(top, cc)
            h, rr = hits(top, cc)
            pooled.setdefault(k, []).append((h, rr, cc["known"], d * 1_000_000 + cc["sess"]))
        print(d, {k: round(v[d]["recall@20"], 3) for k, v in per_day.items() if d in v}, flush=True)

    table, arr = {}, {}
    for k, parts in pooled.items():
        h, rr, kn, g = map(np.concatenate, zip(*parts))
        arr[k] = (h, rr, g)
        table[k] = {"recall@20": h.mean(), "mrr@20": rr.mean(), "recall@20_known": h[kn].mean(),
                    "mrr@20_known": rr[kn].mean(), "n": len(h)}

    def diff(a, b):
        ra, rb = bootstrap_diff(arr[a][0], arr[b][0], arr[a][2]), bootstrap_diff(arr[a][1], arr[b][1], arr[a][2])
        return {"recall@20": ra, "mrr@20": rb}
    other = next(k for k in nets if k != best)
    live_name = f"{best} + daily update"
    diffs = {f"{a} vs {b}": diff(a, b) for a, b in [
        (best, "Session-kNN"), (best, "Markov"), (best, other), (live_name, best),
        (live_name, "Session-kNN + daily refresh"), (live_name, "Markov + daily refresh")]}
    out = {"picked": best, "validation": val, "test_pooled": table, "test_by_day": per_day,
           "differences_95ci": diffs, "daily_update_seconds": seconds}
    shutil.copy(f"artifacts/{best.lower()}_live_7.pt", "artifacts/live.pt")
    json.dump(out, open("results/results.json", "w"), indent=2, default=float)
    print(json.dumps({"test": table, "diffs": diffs, "sec": seconds}, indent=1, default=float))


if __name__ == "__main__":
    main()
