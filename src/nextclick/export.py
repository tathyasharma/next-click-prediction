"""Export the live model to ONNX, make an INT8 copy, and check both against PyTorch."""
import json
import os

import numpy as np
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import nn

from .evaluate import cases, load, metrics, run
from .runtime import MAX_LEN, session
from .train import load_model, recommender


class Top(nn.Module):
    """Scoring plus top-k inside the graph, so the server never copies 17k scores."""

    def __init__(self, model, n_items, k=20):
        super().__init__()
        self.m, self.k = model, k
        self.register_buffer("table", model.emb.weight[1:n_items + 1].detach().T.clone())
        self.register_buffer("b", model.bias[1:n_items + 1].detach().clone())

    def forward(self, x, lengths):
        h = self.m.encode(x)
        h = h.gather(1, (lengths - 1).view(-1, 1, 1).expand(-1, 1, h.shape[2])).squeeze(1)
        s, i = (h @ self.table + self.b).topk(self.k)
        return s, i + 1


def onnx_recommender(sess, batch=512):
    def f(hist, off, now=None):
        out = []
        for i in range(0, len(off) - 1, batch):
            q = range(i, min(i + batch, len(off) - 1))
            x, n = np.zeros((len(q), MAX_LEN), np.int64), np.zeros(len(q), np.int64)
            for r, j in enumerate(q):
                h = hist[off[j]:off[j + 1]][-MAX_LEN:]
                x[r, :len(h)], n[r] = h, len(h)
            out.append(sess.run(["items"], {"x": x, "lengths": n})[0])
        return np.concatenate(out)
    return f


def main():
    model, ck = load_model("artifacts/live.pt")
    n = ck["n_items"]
    train = load("data/train.npz")
    popular = np.argsort(-np.bincount(train["items"], minlength=n + 1)[1:n + 1])[:20] + 1
    np.savez("artifacts/serving_meta.npz", vocab=np.load("data/vocab.npy")[:n], popular=popular)
    x, ln = torch.ones(2, MAX_LEN, dtype=torch.long), torch.tensor([3, 5])
    torch.onnx.export(Top(model, n).eval(), (x, ln), "artifacts/model.onnx", input_names=["x", "lengths"],
                      output_names=["scores", "items"], dynamic_axes={k: {0: "batch"} for k in ["x", "lengths", "scores", "items"]},
                      opset_version=17, dynamo=False)
    quantize_dynamic("artifacts/model.onnx", "artifacts/model.int8.onnx", weight_type=QuantType.QInt8,
                     op_types_to_quantize=["MatMul", "GRU", "Gather"])
    c = cases(load("data/eval_7.npz"), n)
    pop = np.arange(1, 21)
    ref = run(recommender(model, n), c, pop)
    out = {}
    for name in ["model.onnx", "model.int8.onnx"]:
        top = run(onnx_recommender(session(f"artifacts/{name}", 4)), c, pop)
        out[name] = {"mb": os.path.getsize(f"artifacts/{name}") / 1e6, **metrics(top, c),
                     "same_top1_as_pytorch": (top[:, 0] == ref[:, 0]).mean()}
    out["pytorch"] = metrics(ref, c)
    json.dump(out, open("results/export.json", "w"), indent=2, default=float)
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
