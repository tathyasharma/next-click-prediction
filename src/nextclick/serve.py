"""HTTP service. The caller sends the session so far; the server keeps no user state.

/stats exposes the share of clicks on items the model does not know. That is the
number that predicted the accuracy drop in testing, and unlike accuracy it needs
no labels, so it can page someone the same day.
"""
import os
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

from .runtime import MAX_LEN, session

ART = Path(os.environ.get("NEXTCLICK_ARTIFACTS", "artifacts"))
UNKNOWN_ALERT = 0.10
state = {}


class Request(BaseModel):
    clicks: list[int] = Field(max_length=500, description="item ids clicked so far, oldest first")
    k: int = Field(default=20, ge=1, le=20)


class Response(BaseModel):
    items: list[int]
    source: str
    unknown_clicks: int


@asynccontextmanager
async def lifespan(app):
    meta = np.load(ART / "serving_meta.npz")
    state.update(sess=session(str(ART / os.environ.get("NEXTCLICK_MODEL", "model.onnx"))), vocab=meta["vocab"],
                 index={int(v): i + 1 for i, v in enumerate(meta["vocab"])}, popular=meta["popular"],
                 lat=deque(maxlen=10_000), recent=deque(maxlen=10_000), lock=threading.Lock(), n=0)
    yield


app = FastAPI(title="nextclick", lifespan=lifespan)


@app.post("/recommend", response_model=Response)
def recommend(r: Request):
    t = time.perf_counter()
    known = [state["index"][c] for c in r.clicks if c in state["index"]]
    if known:
        h = known[-MAX_LEN:]
        x = np.zeros((1, MAX_LEN), np.int64)
        x[0, :len(h)] = h
        top = state["sess"].run(["items"], {"x": x, "lengths": np.array([len(h)], np.int64)})[0][0]
        source = "model"
    else:  # empty session, or nothing in it we have ever seen
        top, source = state["popular"], "popular"
    items = state["vocab"][top[:r.k] - 1].tolist()
    with state["lock"]:
        state["n"] += 1
        state["lat"].append(time.perf_counter() - t)
        if r.clicks:  # only the newest click, so a long session is not counted repeatedly
            state["recent"].append(r.clicks[-1] not in state["index"])
    return Response(items=items, source=source, unknown_clicks=len(r.clicks) - len(known))


@app.get("/health")
def health():
    return {"status": "ok", "items": len(state["vocab"])}


@app.get("/stats")
def stats():
    with state["lock"]:
        lat, recent, n = list(state["lat"]), list(state["recent"]), state["n"]
    share = float(np.mean(recent)) if recent else 0.0
    return {"requests": n, "handler_ms_p50": float(np.percentile(lat, 50) * 1e3) if lat else None,
            "handler_ms_p99": float(np.percentile(lat, 99) * 1e3) if lat else None,
            "unknown_item_share": share, "stale_model_alert": len(recent) >= 500 and share > UNKNOWN_ALERT}
