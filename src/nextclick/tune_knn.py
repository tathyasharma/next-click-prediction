"""Grid search for the kNN baseline on the validation day. An untuned baseline proves nothing."""
import itertools
import json

from .baselines import Popularity, SessionKNN
from .evaluate import cases, load, metrics, run


def main():
    n = json.load(open("data/stats.json"))["train_items"]
    t, c = load("data/train.npz"), cases(load("data/eval_0.npz"), n)
    pop = Popularity().fit(t["items"], t["offsets"], n).top
    knn, rows = SessionKNN().fit(t["items"], t["offsets"], n, t["start"]), []
    for p in itertools.product([100, 300, 1000], [1000, 3000], [5.0, 15.0], [0.5, 0.8]):
        knn.p = p
        rows.append({"k": p[0], "m": p[1], "decay_days": p[2], "hist_decay": p[3], **metrics(run(knn.recommend, c, pop), c)})
    rows.sort(key=lambda r: -r["mrr@20"])
    json.dump(rows, open("results/knn_tuning.json", "w"), indent=1, default=float)
    print(rows[0])


if __name__ == "__main__":
    main()
