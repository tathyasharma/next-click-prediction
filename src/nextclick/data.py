"""Raw clicks -> time-split sessions.

Everything that needs fitting (the item vocabulary) uses training days only.
Test days come strictly after validation, which comes strictly after training.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pc

DAY = 86_400_000  # milliseconds


def load_raw(path):
    table = pc.read_csv(
        path,
        read_options=pc.ReadOptions(column_names=["session", "ts", "item", "cat"]),
        convert_options=pc.ConvertOptions(
            include_columns=["session", "ts", "item"],
            column_types={"session": pa.int64(), "item": pa.int64(), "ts": pa.timestamp("ms", tz="UTC")},
        ),
    )
    df = table.to_pandas()
    df["ts"] = df["ts"].astype("datetime64[ms, UTC]").astype("int64")
    return df


def window(df, start_day, end_day, last_day):
    """Clicks of sessions that START in [last_day-start_day, last_day-end_day] (days before the end)."""
    lo, hi = (last_day - start_day) * DAY, (last_day - end_day + 1) * DAY
    return df[(df.start >= lo) & (df.start < hi)]


def filter_train(df, min_item=5, min_len=2):
    counts = df.item.value_counts()
    df = df[df.item.isin(counts.index[counts >= min_item])]
    return df[df.groupby("session").item.transform("size") >= min_len]


def grow_vocab(vocab, clicks, min_item=5):
    """Append items that became common enough today. Existing ids never move,
    so yesterday's embedding table stays valid after an update."""
    counts = clicks.item.value_counts()
    new = np.setdiff1d(counts.index[counts >= min_item].values, vocab)
    return np.r_[vocab, new]


def encode(df, vocab, drop_unknown):
    """Map items to 1..V. Unknown items become 0, or are dropped for training data."""
    order = np.argsort(vocab)
    pos = np.minimum(np.searchsorted(vocab, df.item.values, sorter=order), len(vocab) - 1)
    idx = order[pos]
    ids = np.where(vocab[idx] == df.item.values, idx + 1, 0)
    out = pd.DataFrame({"session": df.session.values, "ts": df.ts.values, "item": ids})
    if drop_unknown:
        out = out[out.item > 0]
    return out[out.groupby("session").item.transform("size") >= 2]


def pack(df):
    """Flat arrays + offsets, sessions ordered by start time."""
    df = df.sort_values(["session", "ts"], kind="stable")
    sess = df.session.values
    cut = np.flatnonzero(np.r_[True, sess[1:] != sess[:-1]])
    offsets = np.r_[cut, len(df)]
    items, ts = df["item"].values.astype(np.int32), df.ts.values
    order = np.argsort(ts[cut], kind="stable")
    new_items = np.concatenate([items[offsets[i]:offsets[i + 1]] for i in order])
    lengths = np.diff(offsets)[order]
    return {"items": new_items, "offsets": np.r_[0, np.cumsum(lengths)].astype(np.int64),
            "start": ts[cut][order]}


def sample_sessions(d, n, seed):
    total = len(d["start"])
    if total <= n:
        return d
    keep = np.sort(np.random.default_rng(seed).choice(total, n, replace=False))
    o = d["offsets"]
    lengths = (o[1:] - o[:-1])[keep]
    return {"items": np.concatenate([d["items"][o[i]:o[i + 1]] for i in keep]),
            "offsets": np.r_[0, np.cumsum(lengths)].astype(np.int64), "start": d["start"][keep]}


def build(df, out, train_days=14, test_days=7, per_day=5000):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    # The log stops at 03:00 UTC on its last day, so that partial day is left out.
    last = int(df.start.max() // DAY) - 1
    train = filter_train(window(df, test_days + train_days, test_days + 1, last))
    vocab = np.sort(train.item.unique())
    base = vocab
    np.savez(out / "train.npz", **pack(encode(train, vocab, True)))
    stats = {"train_clicks": len(train), "train_sessions": int(train.session.nunique()),
             "train_items": len(vocab), "days": []}
    # Day 0 is validation; days 1..test_days are test.
    for d in range(test_days + 1):
        today = window(df, test_days - d, test_days - d, last)
        # Scoring keeps unknown clicks: a model that cannot name an item must be marked wrong.
        # Ids come from the final vocabulary; "known on day d" is id <= vocab_sizes[d].
        known_before = len(vocab)
        vocab = grow_vocab(vocab, today)
        stats["days"].append({
            "day": d, "date": str(pd.to_datetime((last - test_days + d) * DAY, unit="ms").date()),
            "vocab_before": known_before,
            "clicks_on_items_unseen_in_train": float(1 - np.isin(today.item.values, base).mean())})
    for d, row in enumerate(stats["days"]):
        today = window(df, test_days - d, test_days - d, last)
        np.savez(out / f"update_{d}.npz", **pack(encode(today, vocab, True)))
        ev = sample_sessions(pack(encode(today, vocab, False)), per_day, d)
        np.savez(out / f"eval_{d}.npz", **ev)
        row["eval_sessions"] = len(ev["start"])
        row["eval_predictions"] = int(len(ev["items"]) - len(ev["start"]))
    np.save(out / "vocab.npy", vocab)
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw")
    p.add_argument("--out", default="data")
    p.add_argument("--train-days", type=int, default=14)
    a = p.parse_args()
    raw = load_raw(a.raw)
    raw["start"] = raw.groupby("session").ts.transform("min")
    print(json.dumps(build(raw, a.out, a.train_days), indent=2))
