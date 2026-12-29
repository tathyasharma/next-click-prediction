"""Two sequence encoders behind one interface, sharing input and output embeddings."""
import torch
from torch import nn

from .runtime import MAX_LEN


class NextClick(nn.Module):
    def __init__(self, kind, capacity, dim=128, dropout=0.25, layers=1, heads=2):
        super().__init__()
        self.config = dict(kind=kind, capacity=capacity, dim=dim, dropout=dropout, layers=layers, heads=heads)
        self.kind = kind
        self.emb = nn.Embedding(capacity + 1, dim, padding_idx=0)
        nn.init.normal_(self.emb.weight, std=dim ** -0.5)
        with torch.no_grad():
            self.emb.weight[0] = 0
        self.bias = nn.Parameter(torch.zeros(capacity + 1))
        self.drop = nn.Dropout(dropout)
        if kind == "gru":
            self.enc = nn.GRU(dim, dim, layers, batch_first=True)
        else:
            self.pos = nn.Embedding(MAX_LEN, dim)
            nn.init.normal_(self.pos.weight, std=dim ** -0.5)
            layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout, "gelu", batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, dim)

    def encode(self, x):
        """x: (batch, time) item ids, padded on the RIGHT with 0. Causal, so padding cannot leak back."""
        h = self.drop(self.emb(x))
        if self.kind == "gru":
            h = self.enc(h)[0]
        else:
            t = x.shape[1]
            h = h + self.pos(torch.arange(t, device=x.device))
            mask = torch.triu(torch.full((t, t), float("-inf"), device=x.device), 1)
            h = self.norm(self.enc(h, mask=mask, is_causal=True))
        return self.out(self.drop(h))

    def score(self, h, n_items):
        """Scores for items 1..n_items (column 0 is item 1)."""
        return h @ self.emb.weight[1:n_items + 1].T + self.bias[1:n_items + 1]

    def forward(self, x, lengths, n_items):
        h = self.encode(x)
        return self.score(h[torch.arange(len(x)), lengths - 1], n_items)
