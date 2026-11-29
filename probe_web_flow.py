"""Web-flow probe: which neighbor does each face lean on?

For each face and each layer-adjacent web step, records the relative
contribution of each of the four cube neighbors to that face's update.
Reveals the actual information-flow pattern across the cube — the part
of the mind a standard readout never sees.
"""

from __future__ import annotations

import argparse
import json
from typing import Dict, List

import torch

from six_face_web_transformer import CUBE_ADJACENCY, FACE_NAMES, SixFaceWebTransformer


@torch.no_grad()
def probe(model: SixFaceWebTransformer, tokens: torch.Tensor) -> Dict:
    """Measure neighbor influence per face by zeroing each neighbor in turn."""
    device = tokens.device
    base_states = model.inspect_faces(tokens)

    report = {FACE_NAMES[i]: {} for i in range(6)}
    for i in range(6):
        # Baseline: full web
        # Ablate each neighbor
        influences = []
        for j in CUBE_ADJACENCY[i]:
            # Zero face j's contribution by replacing it with zeros in the mix
            saved = None
            # Direct approach: run forward with face j masked
            states = model.inspect_faces(tokens)
            # Replace neighbor j's state with a zero tensor of same shape
            zero = torch.zeros_like(states[j])
            # Monkey-patch: temporarily swap
            # Simpler: compute the mixer's output with and without neighbor j
            full = model.mixers[i](states, i)
            states_abl = list(states)
            states_abl[j] = zero
            abl = model.mixers[i](states_abl, i)
            delta = (full - abl).abs().mean().item()
            influences.append({"neighbor": FACE_NAMES[j], "mean_abs_delta": round(delta, 6)})
        # Normalize to percentages
        total = sum(x["mean_abs_delta"] for x in influences) or 1.0
        for x in influences:
            x["pct"] = round(100.0 * x["mean_abs_delta"] / total, 1)
        report[FACE_NAMES[i]]["neighbors"] = influences
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=32)
    p.add_argument("--out", type=str, default="web_flow.json")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SixFaceWebTransformer(
        vocab_size=256, dim=args.dim, depth=args.depth, heads=4, max_len=args.seq_len
    ).to(device)
    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    tokens = torch.randint(0, 256, (4, args.seq_len), device=device)
    report = probe(model, tokens)
    print(json.dumps(report, indent=2))
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
