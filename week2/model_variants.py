"""Model variants used by the Table 3(A–E) matrix.

Kept outside ``starter_core.py`` on purpose: the upstream file stays a verbatim
copy of the credited Annotated Transformer code, and every variant lives here.

Two things the pilot could not express:

* ``d_k`` and ``d_v`` decoupled from ``d_model / h`` (Table 3(B));
* learned or absent positional encoding (Table 3(E)).

Everything else re-uses the upstream blocks unchanged.
"""
from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn

from starter_core import (
    Decoder,
    DecoderLayer,
    Embeddings,
    Encoder,
    EncoderLayer,
    EncoderDecoder,
    Generator,
    PositionalEncoding,
    PositionwiseFeedForward,
)


def _attention(query, key, value, mask=None, dropout=None):
    """Scaled dot-product attention; d_k comes from the projected tensor."""
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    weights = scores.softmax(dim=-1)
    if dropout is not None:
        weights = dropout(weights)
    return torch.matmul(weights, value), weights


class MultiHeadedAttentionDK(nn.Module):
    """Multi-head attention with independent key and value widths.

    ``d_k`` (and ``d_v``) may differ from ``d_model / h``. The output
    projection then maps ``h * d_v`` back to ``d_model``, so the block keeps its
    residual shape while only the Q/K/V widths change.
    """

    def __init__(self, h, d_model, d_k=None, d_v=None, dropout=0.1):
        super().__init__()
        if h < 1 or d_model < 1:
            raise ValueError("h and d_model must be positive")
        self.h = h
        self.d_k = int(d_k) if d_k else d_model // h
        self.d_v = int(d_v) if d_v else self.d_k
        if self.d_k < 1 or self.d_v < 1:
            raise ValueError("d_k and d_v must be positive")
        self.w_q = nn.Linear(d_model, h * self.d_k)
        self.w_k = nn.Linear(d_model, h * self.d_k)
        self.w_v = nn.Linear(d_model, h * self.d_v)
        self.w_o = nn.Linear(h * self.d_v, d_model)
        self.dropout = nn.Dropout(p=dropout)
        self.attn = None

    def forward(self, query, key, value, mask=None):
        if mask is not None:
            mask = mask.unsqueeze(1)
        batch = query.size(0)
        q = self.w_q(query).view(batch, -1, self.h, self.d_k).transpose(1, 2)
        k = self.w_k(key).view(batch, -1, self.h, self.d_k).transpose(1, 2)
        v = self.w_v(value).view(batch, -1, self.h, self.d_v).transpose(1, 2)
        x, self.attn = _attention(q, k, v, mask=mask, dropout=self.dropout)
        x = x.transpose(1, 2).contiguous().view(batch, -1, self.h * self.d_v)
        return self.w_o(x)


class LearnedPositionalEncoding(nn.Module):
    """A learned position embedding added to the token embeddings."""

    def __init__(self, d_model, dropout, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.table = nn.Embedding(max_len, d_model)
        nn.init.normal_(self.table.weight, mean=0.0, std=0.02)

    def forward(self, x):
        positions = torch.arange(x.size(1), device=x.device)
        return self.dropout(x + self.table(positions))


class NoPositionalEncoding(nn.Module):
    """Ablation: the model sees no position information at all."""

    def __init__(self, d_model, dropout):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        return self.dropout(x)


def build_position(d_model, dropout, kind, max_len=5000):
    if kind == "sinusoidal":
        return PositionalEncoding(d_model, dropout, max_len)
    if kind == "learned":
        return LearnedPositionalEncoding(d_model, dropout, max_len)
    if kind == "none":
        return NoPositionalEncoding(d_model, dropout)
    raise ValueError(f"unknown positional encoding: {kind!r}")


def make_variant_model(src_vocab, tgt_vocab, N=6, d_model=512, d_ff=2048, h=8,
                       dropout=0.1, d_k=None, d_v=None, pe="sinusoidal"):
    """Same topology as ``starter_core.make_model`` with a variant attention/PE."""
    clone = copy.deepcopy
    attn = MultiHeadedAttentionDK(h, d_model, d_k=d_k, d_v=d_v, dropout=dropout)
    feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
    position = build_position(d_model, dropout, pe)
    model = EncoderDecoder(
        Encoder(EncoderLayer(d_model, clone(attn), clone(feed_forward), dropout), N),
        Decoder(DecoderLayer(d_model, clone(attn), clone(attn),
                             clone(feed_forward), dropout), N),
        nn.Sequential(Embeddings(d_model, src_vocab), clone(position)),
        nn.Sequential(Embeddings(d_model, tgt_vocab), clone(position)),
        Generator(d_model, tgt_vocab),
    )
    for parameter in model.parameters():
        if parameter.dim() > 1:
            nn.init.xavier_uniform_(parameter)
    return model


def count_parameters(model):
    """Unique parameter count: shared (tied) tensors are counted once."""
    seen, total = set(), 0
    for parameter in model.parameters():
        if id(parameter) in seen:
            continue
        seen.add(id(parameter))
        total += parameter.numel()
    return total
