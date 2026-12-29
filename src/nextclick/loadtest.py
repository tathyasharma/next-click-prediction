"""Replay real test sessions over HTTP: python -m nextclick.loadtest --url http://127.0.0.1:8000"""
import argparse
import http.client
import json
import threading
import time
from urllib.parse import urlparse

import numpy as np

from .evaluate import load


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--clients", type=int, default=4)
    p.add_argument("--requests", type=int, default=4000)
    a = p.parse_args()
    d, vocab = load("data/eval_7.npz"), np.load("data/vocab.npy")
    bodies = []
    for s in range(len(d["start"])):
        seq = d["items"][d["offsets"][s]:d["offsets"][s + 1]]
        raw = [int(vocab[i - 1]) if i else -1 for i in seq]
        bodies += [json.dumps({"clicks": raw[:j]}) for j in range(1, len(raw))]
    bodies = bodies[:a.requests]
    u, lat, errors = urlparse(a.url), [], []

    def client(part):
        c = http.client.HTTPConnection(u.hostname, u.port)
        for b in part:
            t = time.perf_counter()
            c.request("POST", "/recommend", b, {"Content-Type": "application/json"})
            r = c.getresponse()
            r.read()
            lat.append(time.perf_counter() - t)
            if r.status != 200:
                errors.append(r.status)
    threads = [threading.Thread(target=client, args=(bodies[i::a.clients],)) for i in range(a.clients)]
    t0 = time.perf_counter()
    [t.start() for t in threads]
    [t.join() for t in threads]
    wall = time.perf_counter() - t0
    ms = np.array(lat) * 1e3
    print(json.dumps({"clients": a.clients, "requests": len(ms), "errors": len(errors), "rps": len(ms) / wall,
                      "p50_ms": np.percentile(ms, 50), "p95_ms": np.percentile(ms, 95), "p99_ms": np.percentile(ms, 99)}, default=float))


if __name__ == "__main__":
    main()
