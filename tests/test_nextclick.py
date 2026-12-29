import numpy as np
import pandas as pd
import pytest
import torch

from nextclick.baselines import Markov, Popularity, SessionKNN
from nextclick.data import encode, grow_vocab, pack
from nextclick.evaluate import bootstrap_diff, cases, hits, metrics, restrict, run
from nextclick.models import NextClick
from nextclick.train import recommender
from nextclick.update import daily_update, warm_start_new_items

SESS = {"items": np.array([1, 2, 3, 1, 2, 4, 1, 2, 3], np.int32), "offsets": np.array([0, 3, 6, 9]),
        "start": np.array([0, 1000, 2000])}


def test_growing_vocab_never_moves_existing_ids():
    vocab = np.array([10, 30])
    clicks = pd.DataFrame({"item": [20] * 5 + [40] * 4 + [30] * 9})
    assert grow_vocab(vocab, clicks).tolist() == [10, 30, 20]


def test_encode_keeps_or_drops_unknown_items():
    df = pd.DataFrame({"session": [1, 1, 1], "ts": [0, 1, 2], "item": [30, 99, 20]})
    vocab = np.array([10, 30, 20])
    assert encode(df, vocab, False).item.tolist() == [2, 0, 3]
    assert encode(df, vocab, True).item.tolist() == [2, 3]


def test_pack_orders_sessions_by_time_and_clicks_within_them():
    df = pd.DataFrame({"session": [1, 1, 2, 2], "ts": [50, 40, 5, 6], "item": [1, 2, 3, 4]})
    d = pack(df)
    assert d["items"].tolist() == [3, 4, 2, 1]
    assert d["start"].tolist() == [5, 40]


def test_unknown_target_is_a_miss_and_never_enters_history():
    ev = {"items": np.array([1, 0, 2]), "offsets": np.array([0, 3]), "start": np.array([0])}
    c = cases(ev, 5)
    assert c["target"].tolist() == [0, 2] and c["known"].tolist() == [False, True]
    assert c["hist"].tolist() == [1, 1]  # the unknown click is skipped in the second history
    top = np.tile(np.arange(20), (2, 1))  # even a list that contains the 0 id must not score
    assert hits(top, c)[0].tolist() == [0, 1]
    assert metrics(top, c)["recall@20_known"] == 1


def test_history_never_contains_the_target_or_later_clicks():
    ev = {"items": np.array([1, 2, 3, 4]), "offsets": np.array([0, 4]), "start": np.array([0])}
    c = cases(ev, 9)
    for q, t in enumerate(c["target"]):
        assert c["hist"][c["off"][q]:c["off"][q + 1]].tolist() == list(range(1, t))


def test_restrict_removes_items_from_the_future():
    d = {"items": np.array([1, 9, 2, 9, 3, 1, 2]), "offsets": np.array([0, 3, 5, 7]), "start": np.array([5, 6, 7])}
    r = restrict(d, 3)
    assert r["items"].tolist() == [1, 2, 1, 2] and r["offsets"].tolist() == [0, 2, 4] and r["start"].tolist() == [5, 7]


def test_markov_ranks_by_transition_count():
    m = Markov().fit(SESS["items"], SESS["offsets"], 4)
    assert m.recommend(np.array([2]), np.array([0, 1]))[0, :3].tolist() == [3, 4, 0]


def test_knn_recommends_from_matching_sessions():
    m = SessionKNN().fit(SESS["items"], SESS["offsets"], 4, SESS["start"])
    m.idf[:] = 1  # three sessions is too few for a meaningful idf
    top = m.recommend(np.array([1, 2]), np.array([0, 2]), np.array([3000]))[0]
    assert top[0] == 3 and 4 in top and 0 not in top[:3]


def test_empty_history_falls_back_to_popular():
    ev = {"items": np.array([0, 1]), "offsets": np.array([0, 2]), "start": np.array([0])}
    pop = Popularity().fit(SESS["items"], SESS["offsets"], 30)
    top = run(lambda h, o, n: np.zeros((len(o) - 1, 20), int), cases(ev, 30), pop.top)
    assert top[0].tolist() == pop.top.tolist()


@pytest.mark.parametrize("kind", ["gru", "transformer"])
def test_models_cannot_see_the_future_or_padding(kind):
    torch.manual_seed(0)
    m = NextClick(kind, 30, dim=16).eval()
    a, b = torch.tensor([[1, 2, 3, 4]]), torch.tensor([[1, 2, 9, 0]])
    torch.testing.assert_close(m.encode(a)[:, :2], m.encode(b)[:, :2])
    assert recommender(m, 25)(np.array([1, 2]), np.array([0, 2])).max() <= 25


def test_daily_update_leaves_old_model_alone_and_learns_the_new_item():
    torch.manual_seed(0)
    m = NextClick("gru", 25, dim=16)
    before = m.emb.weight.clone()
    day = {"items": np.tile([1, 2, 25], 400).astype(np.int32), "offsets": np.arange(0, 1201, 3), "start": np.arange(400)}
    new = daily_update(m, day, 24, 25, epochs=30, lr=1e-2)
    torch.testing.assert_close(m.emb.weight, before)
    assert recommender(new, 25)(np.array([1, 2]), np.array([0, 2]))[0, 0] == 25


def test_new_item_starts_near_its_neighbours():
    m = NextClick("gru", 6, dim=8)
    day = {"items": np.array([1, 6, 2]), "offsets": np.array([0, 3])}
    warm_start_new_items(m, day, 5, 6)
    torch.testing.assert_close(m.emb.weight[6], m.emb.weight[1:3].mean(0))


def test_bootstrap_interval_brackets_the_difference():
    a, b = np.ones(50), np.r_[np.zeros(25), np.ones(25)]
    d, lo, hi = bootstrap_diff(a, b, np.arange(50))
    assert d == 0.5 and lo < d < hi


def test_api(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from nextclick import serve
    from nextclick.export import Top
    m = NextClick("gru", 30, dim=8).eval()
    torch.onnx.export(Top(m, 30).eval(), (torch.ones(2, 20, dtype=torch.long), torch.tensor([3, 5])),
                      str(tmp_path / "model.onnx"), input_names=["x", "lengths"], output_names=["scores", "items"],
                      dynamic_axes={k: {0: "batch"} for k in ["x", "lengths", "scores", "items"]}, opset_version=17, dynamo=False)
    np.savez(tmp_path / "serving_meta.npz", vocab=np.arange(100, 130), popular=np.arange(1, 21))
    monkeypatch.setattr(serve, "ART", tmp_path)
    with TestClient(serve.app) as c:
        r = c.post("/recommend", json={"clicks": [101, 999, 102], "k": 5}).json()
        want = recommender(m, 30)(np.array([2, 3]), np.array([0, 2]))[0, :5] + 99
        assert r["items"] == want.tolist() and r["unknown_clicks"] == 1 and r["source"] == "model"
        assert c.post("/recommend", json={"clicks": []}).json()["source"] == "popular"
        assert c.post("/recommend", json={"clicks": [1], "k": 99}).status_code == 422
        for _ in range(600):
            c.post("/recommend", json={"clicks": [999]})
        assert c.get("/stats").json()["stale_model_alert"] is True
