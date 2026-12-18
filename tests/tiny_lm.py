"""A tiny random causal transformer in MLX for trainer tests: no weights to download, no tokenizer.

It exposes the two calls the policy-gradient kernel needs (``hidden`` and ``head``) plus ``module``, the
``nn.Module`` whose trainable parameters receive the gradient.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten


class Block(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiHeadAttention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.up = nn.Linear(dim, 2 * dim)
        self.down = nn.Linear(2 * dim, dim)

    def __call__(self, x: mx.array, mask: mx.array) -> mx.array:
        y = self.norm1(x)
        x = x + self.attn(y, y, y, mask)
        return x + self.down(nn.gelu(self.up(self.norm2(x))))


class TinyLM(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 32, layers: int = 2, heads: int = 2, max_len: int = 256,
                 seed: int = 0) -> None:
        super().__init__()
        mx.random.seed(seed)
        self.embed = nn.Embedding(vocab, dim)
        self.pos = nn.Embedding(max_len, dim)
        self.blocks = [Block(dim, heads) for _ in range(layers)]
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, vocab, bias=False)
        mx.eval(self.parameters())

    @property
    def module(self) -> nn.Module:
        return self

    def hidden(self, tokens: mx.array) -> mx.array:
        """Final hidden states ``[B, T, dim]`` of token ids ``[B, T]`` under a causal mask."""
        n = tokens.shape[1]
        x = self.embed(tokens) + self.pos(mx.arange(n))
        mask = nn.MultiHeadAttention.create_additive_causal_mask(n)
        for block in self.blocks:
            x = block(x, mask)
        return self.norm(x)

    def head(self, h: mx.array) -> mx.array:
        return self.out(h)

    def head_is_frozen(self) -> bool:
        return not tree_flatten(self.out.trainable_parameters())
