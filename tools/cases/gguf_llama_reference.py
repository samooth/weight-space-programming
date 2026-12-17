"""NumPy reference forward for a llama-family GGUF (used to check wspz).

This is an independent implementation of the Llama forward pass over tensors
loaded by ``wsp.gguf``. It is intentionally slow and simple: it exists to
verify the Zig engine on a real checkpoint, not to be fast.

Usage:
    PYTHONPATH=tools python tools/cases/gguf_llama_reference.py MODEL.gguf 1,2,3
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))

from wsp.gguf import open_gguf  # noqa: E402


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * weight


def rope(x: np.ndarray, position: int, heads: int, head_dim: int, theta: float) -> np.ndarray:
    out = x.copy()
    half = head_dim // 2
    for head in range(heads):
        for i in range(half):
            freq = 1.0 / (theta ** (2 * i / head_dim))
            angle = position * freq
            cos, sin = math.cos(angle), math.sin(angle)
            a = x[head * head_dim + i]
            b = x[head * head_dim + i + half]
            out[head * head_dim + i] = a * cos - b * sin
            out[head * head_dim + i + half] = a * sin + b * cos
    return out


def forward(model: Path, tokens: list[int]) -> np.ndarray:
    index = open_gguf(model)
    tensors = {name: index.decode_tensor(name)[0] for name in index.tensors}
    meta = index.metadata
    arch = meta["general.architecture"]
    n_head = int(meta[f"{arch}.attention.head_count"])
    n_kv = int(meta.get(f"{arch}.attention.head_count_kv", n_head))
    eps = float(meta.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5))
    theta = float(meta.get(f"{arch}.rope.freq_base", 10000.0))

    tok = tensors["token_embd.weight"]
    d_model = tok.shape[1]
    head_dim = d_model // n_head
    seq = len(tokens)
    x = tok[tokens].astype(np.float64)

    layer = 0
    while f"blk.{layer}.attn_q.weight" in tensors:
        prefix = f"blk.{layer}."
        x1 = rms_norm(x, tensors[prefix + "attn_norm.weight"], eps)
        q = x1 @ tensors[prefix + "attn_q.weight"].T
        k = x1 @ tensors[prefix + "attn_k.weight"].T
        v = x1 @ tensors[prefix + "attn_v.weight"].T
        q = np.stack([rope(q[p], p, n_head, head_dim, theta) for p in range(seq)])
        k = np.stack([rope(k[p], p, n_kv, head_dim, theta) for p in range(seq)])

        attention = np.zeros((seq, n_head * head_dim))
        for p in range(seq):
            for head in range(n_head):
                kv_head = head // (n_head // n_kv)
                scores = np.array(
                    [
                        np.dot(
                            q[p, head * head_dim : (head + 1) * head_dim],
                            k[t, kv_head * head_dim : (kv_head + 1) * head_dim],
                        )
                        / math.sqrt(head_dim)
                        for t in range(p + 1)
                    ]
                )
                weights = np.exp(scores - scores.max())
                weights /= weights.sum()
                attention[p, head * head_dim : (head + 1) * head_dim] = sum(
                    weights[t] * v[t, kv_head * head_dim : (kv_head + 1) * head_dim]
                    for t in range(p + 1)
                )
        x = x + attention @ tensors[prefix + "attn_output.weight"].T

        x2 = rms_norm(x, tensors[prefix + "ffn_norm.weight"], eps)
        gate = x2 @ tensors[prefix + "ffn_gate.weight"].T
        up = x2 @ tensors[prefix + "ffn_up.weight"].T
        hidden = gate / (1 + np.exp(-gate)) * up
        x = x + hidden @ tensors[prefix + "ffn_down.weight"].T
        layer += 1

    x = rms_norm(x, tensors["output_norm.weight"], eps)
    head = tensors.get("output.weight", tok)
    return x[-1] @ head.T


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    tokens = [int(part) for part in sys.argv[2].replace(" ", ",").split(",") if part]
    logits = forward(Path(sys.argv[1]), tokens)
    print(json.dumps({"logits": [float(v) for v in logits]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
