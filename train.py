"""Training loop with face-divergence tracking.

Logs per-step: loss, face divergence, and per-face gate values.
The divergence metric is the load-bearing signal: if it stays near zero,
the web is not earning its geometry.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import asdict, dataclass
from typing import Dict, List

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from six_face_web_transformer import FACE_NAMES, SixFaceWebTransformer


@dataclass
class TrainConfig:
    vocab_size: int = 256
    dim: int = 256
    depth: int = 4
    heads: int = 8
    max_len: int = 128
    web_every: int = 1
    batch_size: int = 32
    seq_len: int = 64
    lr: float = 3e-4
    weight_decay: float = 0.01
    steps: int = 1000
    log_every: int = 20
    seed: int = 42
    device: str = "auto"
    out_dir: str = "runs"


class RandomTokenDataset(Dataset):
    """Synthetic token stream for smoke tests. Replace with real data."""

    def __init__(self, vocab_size: int, seq_len: int, n: int = 100_000):
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.randint(0, self.vocab_size, (self.seq_len + 1,))


def collate(batch: List[torch.Tensor]) -> tuple:
    x = torch.stack([b[:-1] for b in batch])
    y = torch.stack([b[1:] for b in batch])
    return x, y


@torch.no_grad()
 def eval_divergence(model: SixFaceWebTransformer, loader: DataLoader, device: str, max_batches: int = 5) -> float:
    model.eval()
    vals = []
    for i, (x, _) in enumerate(loader):
        if i >= max_batches:
            break
        vals.append(model.face_divergence(x.to(device)).item())
    model.train()
    return sum(vals) / max(len(vals), 1)


@torch.no_grad()
 def log_gate_values(model: SixFaceWebTransformer) -> Dict[str, float]:
    return {FACE_NAMES[i]: round(model.mixers[i].gate.tanh().item(), 4) for i in range(6)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=TrainConfig.steps)
    p.add_argument("--dim", type=int, default=TrainConfig.dim)
    p.add_argument("--depth", type=int, default=TrainConfig.depth)
    p.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    p.add_argument("--lr", type=float, default=TrainConfig.lr)
    p.add_argument("--seed", type=int, default=TrainConfig.seed)
    p.add_argument("--device", type=str, default=TrainConfig.device)
    p.add_argument("--out-dir", type=str, default=TrainConfig.out_dir)
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    os.makedirs(args.out_dir, exist_ok=True)

    model = SixFaceWebTransformer(
        vocab_size=TrainConfig.vocab_size,
        dim=args.dim,
        depth=args.depth,
        heads=TrainConfig.heads,
        max_len=TrainConfig.max_len,
        web_every=TrainConfig.web_every,
    ).to(device)

    ds = RandomTokenDataset(TrainConfig.vocab_size, TrainConfig.seq_len)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate, drop_last=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=TrainConfig.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)

    it = iter(loader)
    history: List[dict] = []
    model.train()

    for step in range(1, args.steps + 1):
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(loader)
            x, y = next(it)
        x, y = x.to(device), y.to(device)

        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % TrainConfig.log_every == 0 or step == 1:
            div = model.face_divergence(x).item()
            gates = log_gate_values(model)
            rec = {
                "step": step,
                "loss": round(loss.item(), 4),
                "face_divergence": round(div, 6),
                "lr": round(sched.get_last_lr()[0], 6),
                "gates": gates,
            }
            history.append(rec)
            print(json.dumps(rec))

    # Final divergence on held-out batches
    final_div = eval_divergence(model, loader, device)
    print(f"final held-out face divergence: {final_div:.6f}")

    torch.save(model.state_dict(), os.path.join(args.out_dir, "model.pt"))
    with open(os.path.join(args.out_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"saved to {args.out_dir}/")


if __name__ == "__main__":
    main()
