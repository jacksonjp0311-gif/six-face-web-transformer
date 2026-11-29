"""Six-Face Web Transformer.

Each of the six faces is an independent transformer residual stream.
Information crosses the web at cube-adjacent edges via a gated mixer.
No lateral-only flow: every face reads its four neighbors.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# Cube face adjacency: each face linked to exactly four others.
# Opposite faces (0-5, 1-4, 2-3) are non-adjacent.
CUBE_ADJACENCY: List[List[int]] = [
    [1, 2, 3, 4],  # top
    [0, 2, 5, 3],  # front
    [0, 1, 5, 4],  # left
    [0, 4, 5, 1],  # right
    [0, 3, 5, 2],  # back
    [1, 2, 3, 4],  # bottom
]

FACE_NAMES = ["top", "front", "left", "right", "back", "bottom"]


class FaceBlock(nn.Module):
    """Standard transformer block for one face."""

    def __init__(self, dim: int, heads: int, ff_mult: int = 4, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * ff_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * ff_mult, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        h, _ = self.attn(h, h, h)
        x = x + h
        x = x + self.ff(self.norm2(x))
        return x


class WebMixer(nn.Module):
    """Gated aggregation from cube-adjacent neighbor faces."""

    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(
        self, face_states: List[torch.Tensor], face_idx: int
    ) -> torch.Tensor:
        neighbors = [face_states[j] for j in CUBE_ADJACENCY[face_idx]]
        agg = torch.stack(neighbors, dim=0).mean(dim=0)
        return self.gate.tanh() * self.proj(agg)


class SixFaceWebTransformer(nn.Module):
    """Six residual streams webbed across cube adjacency."""

    def __init__(
        self,
        vocab_size: int,
        dim: int = 256,
        depth: int = 4,
        heads: int = 8,
        max_len: int = 512,
        dropout: float = 0.0,
        web_every: int = 1,
    ):
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.web_every = web_every
        self.embed = nn.Embedding(vocab_size, dim)
        self.pos = nn.Embedding(max_len, dim)
        self.face_embed = nn.Embedding(6, dim)

        self.faces = nn.ModuleList(
            [nn.ModuleList([FaceBlock(dim, heads, dropout=dropout) for _ in range(depth)])
             for _ in range(6)]
        )
        self.mixers = nn.ModuleList(
            [WebMixer(dim) for _ in range(6)]
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim * 6, vocab_size)

    def forward(
        self, tokens: torch.Tensor, return_faces: bool = False
    ) -> torch.Tensor:
        B, T = tokens.shape
        pos = torch.arange(T, device=tokens.device).unsqueeze(0).expand(B, -1)
        base = self.embed(tokens) + self.pos(pos)

        # Six face streams: base + face identity
        states = [base + self.face_embed(torch.tensor(i, device=tokens.device)) for i in range(6)]

        for layer in range(self.depth):
            # Intra-face blocks
            states = [self.faces[i][layer](states[i]) for i in range(6)]
            # Web step
            if (layer + 1) % self.web_every == 0:
                states = [states[i] + self.mixers[i](states, i) for i in range(6)]

        states = [self.norm(s) for s in states]
        if return_faces:
            return states
        cat = torch.cat(states, dim=-1)
        return self.head(cat)

    @torch.no_grad()
    def inspect_faces(self, tokens: torch.Tensor) -> List[torch.Tensor]:
        """Read out the six face states for a given input."""
        return self.forward(tokens, return_faces=True)

    @torch.no_grad()
    def face_divergence(self, tokens: torch.Tensor) -> torch.Tensor:
        """Mean absolute difference between all face pairs. Low = correlated copies."""
        states = self.inspect_faces(tokens)
        diffs = []
        for i in range(6):
            for j in range(i + 1, 6):
                diffs.append((states[i] - states[j]).abs().mean())
        return torch.stack(diffs).mean()


def demo(device: Optional[str] = None) -> None:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = SixFaceWebTransformer(vocab_size=1000, dim=128, depth=2, heads=4).to(device)
    tokens = torch.randint(0, 1000, (2, 16), device=device)
    logits = model(tokens)
    faces = model.inspect_faces(tokens)
    div = model.face_divergence(tokens)
    print(f"device: {device}")
    print(f"logits: {tuple(logits.shape)}")
    print(f"faces: {[tuple(f.shape) for f in faces]}")
    print(f"face divergence (mean |face_i - face_j|): {div.item():.6f}")
    print(f"params: {sum(p. numel() for p in model.parameters()):,}")


if __name__ == "__main__":
    demo()
