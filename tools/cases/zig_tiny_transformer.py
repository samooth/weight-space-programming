"""Generate the tiny transformer fixture and its Hugging Face reference.

Creates a tiny GPT-2 with transformers, maps its weights to the WSP
transformer IR used by ``zig/src/transformer.zig``, and records the reference
last-token logits so the Zig forward pass can be checked for parity.

Run from the repo root:

    python tools/cases/zig_tiny_transformer.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT_BUNDLE = REPO / "tools" / "examples" / "tiny_transformer.json"
OUT_EXPECTED = REPO / "tools" / "artifacts" / "tiny_transformer_expected.json"
TOKENS = [1, 2, 3]


def need_transformers():
    try:
        import torch
        import transformers
    except ImportError as exc:  # pragma: no cover - optional dependency
        print(f"skip: transformers/torch not available ({exc})")
        raise SystemExit(0)
    return torch, transformers


def to_ir(name: str) -> str:
    """Map a GPT-2 parameter name to the WSP transformer IR."""

    if name == "transformer.wte.weight":
        return "tok_emb.weight"
    if name == "transformer.wpe.weight":
        return "pos_emb.weight"
    if name == "transformer.ln_f.weight":
        return "ln_f.weight"
    if name == "transformer.ln_f.bias":
        return "ln_f.bias"
    if name == "lm_head.weight":
        return "head.weight"
    if name.startswith("transformer.h."):
        parts = name.split(".")
        index = parts[2]
        rest = ".".join(parts[3:])
        rest = {
            "ln_1.weight": "ln1.weight",
            "ln_1.bias": "ln1.bias",
            "ln_2.weight": "ln2.weight",
            "ln_2.bias": "ln2.bias",
            "attn.c_attn.weight": "attn.qkv.weight",
            "attn.c_attn.bias": "attn.qkv.bias",
            "attn.c_proj.weight": "attn.out.weight",
            "attn.c_proj.bias": "attn.out.bias",
            "mlp.c_fc.weight": "mlp.fc.weight",
            "mlp.c_fc.bias": "mlp.fc.bias",
            "mlp.c_proj.weight": "mlp.proj.weight",
            "mlp.c_proj.bias": "mlp.proj.bias",
        }[rest]
        return f"blocks.{index}.{rest}"
    raise KeyError(name)


def tensor_payload(name: str, array: np.ndarray) -> dict:
    # Conv1D layers store (in, out); the IR uses (out, in) like torch.Linear.
    if name.endswith("c_attn.weight") or name.endswith("c_proj.weight") or name.endswith("c_fc.weight"):
        array = array.T
    return {
        "dtype": "float32",
        "shape": list(array.shape),
        "data": np.asarray(array, dtype=np.float32).round(6).tolist(),
    }


def main() -> int:
    torch, transformers = need_transformers()
    torch.manual_seed(0)
    config = transformers.GPT2Config(
        vocab_size=12,
        n_positions=8,
        n_embd=8,
        n_layer=2,
        n_head=2,
        n_inner=16,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
    )
    model = transformers.GPT2LMHeadModel(config).eval()

    tensors = {}
    for name, parameter in model.named_parameters():
        tensors[to_ir(name)] = tensor_payload(name, parameter.detach().numpy())

    bundle = {
        "metadata": {
            "name": "tiny_transformer",
            "note": "Tiny GPT-2 mapped to the WSP transformer IR.",
            "task": "zig-parity",
            "n_head": 2,
            "n_head_kv": 2,
            "n_ctx": 8,
        },
        "tensors": tensors,
    }
    OUT_BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    OUT_BUNDLE.write_text(json.dumps(bundle, indent=1) + "\n", encoding="utf-8")

    with torch.no_grad():
        logits = model(torch.tensor([TOKENS])).logits[0, -1].numpy().astype(np.float64)
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    order = np.argsort(logits)[::-1]
    entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
    margin = float(logits[order[0]] - logits[order[1]])
    expected = {
        "tokens": TOKENS,
        "logits": [round(float(v), 6) for v in logits],
        "predicted": int(order[0]),
        "entropy": round(entropy, 6),
        "margin": round(margin, 6),
        "generator": f"transformers {transformers.__version__} / torch {torch.__version__}",
    }
    OUT_EXPECTED.parent.mkdir(parents=True, exist_ok=True)
    OUT_EXPECTED.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_BUNDLE.relative_to(REPO)}")
    print(f"wrote {OUT_EXPECTED.relative_to(REPO)} (predicted={expected['predicted']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
