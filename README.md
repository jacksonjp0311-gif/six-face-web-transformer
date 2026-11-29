# Six-Face Web Transformer

Each of the six faces is an independent transformer residual stream.
Information does not travel laterally — it webs across cube-adjacent edges.

## Geometry

- **6 faces**, each a full transformer (attention + FFN + residual + LayerNorm).
- **Cube adjacency**: each face shares an edge with exactly 4 others. Opposite faces are non-adjacent (graph distance 2).
- **Web step**: after every transformer block, each face reads a gated aggregate of its 4 neighbors:

```
h_i <- h_i + tanh(gate_i) * W_i * mean(h_j for j in neighbors(i))
```

- **Face identity**: a learned embedding per face keeps streams distinguishable.
- **Readout**: concatenate all six face states, project to vocabulary.

## Why it looks different inside

A standard transformer collapses everything into one residual highway.
Here the six faces remain visible. You can read any face, compare them,
or watch how the same token's state differs across faces after a web hop.

## Inspect the mind

```python
from six_face_web_transformer import SixFaceWebTransformer

model = SixFaceWebTransformer(vocab_size=1000)
tokens = torch.randint(0, 1000, (2, 16))

faces = model.inspect_faces(tokens)      # six tensors
div = model.face_divergence(tokens)      # mean |face_i - face_j|
```

## Files

| File | Role |
|------|------|
| `six_face_web_transformer.py` | Model: faces, web mixer, inspect, divergence |
| `train.py` | Training loop with divergence + gate logging |
| `probe_web_flow.py` | Ablation probe: which neighbor each face leans on |
| `requirements.txt` | torch >= 2.1 |

## Run

```bash
pip install -r requirements.txt
python six_face_web_transformer.py   # smoke test
python train.py --steps 500         # train + log divergence
python probe_web_flow.py             # map the web flow
```

## What to watch

**Face divergence** over training steps. If it stays near zero, the six
faces are correlated copies and the web is not earning its geometry.
Log it every N steps — it is the load-bearing metric, not just loss.

## Design notes

- Local-first, pure PyTorch, no cloud kernels.
- Cube adjacency is hard-coded and sparse; swap the adjacency list for
  a hexagonal cycle or add diameter links if you want a different web.
- Gate values per face are logged during training — rising gates mean
  the face is pulling more from the web.
- Compatible with sparse binary / integer hot paths and recommend-only
  promotion if you extend it.

## License

MIT
