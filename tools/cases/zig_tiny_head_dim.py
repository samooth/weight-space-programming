"""Generate a tiny Llama with head_dim != hidden / n_head and its HF reference.

Maps a tiny Llama (RMSNorm, RoPE, SwiGLU, GQA-ready) to the WSP transformer IR
and records the reference last-token logits for ``zig/tests/parity.sh``.

Run from the repo root:

    python tools/cases/zig_tiny_head_dim.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT_BUNDLE = REPO / "tools" / "examples" / "tiny_head_dim.json"
OUT_EXPECTED = REPO / "tools" / "artifacts" / "tiny_head_dim_expected.json"
TOKENS = [1, 2, 3]


def need_transformers():
    try:
        import torch
        import transformers
    except ImportError as exc:  # pragma: no cover - optional dependency
        print(f"skip: transformers/torch not available ({exc})")
        raise SystemExit(0)
    return torch, transformers


def to_ir(name: str, state: dict) -> str | None:
    if name == "model.embed_tokens.weight":
        return "tok_emb.weight"
    if name == "model.norm.weight":
        return "ln_f.weight"
    if name == "lm_head.weight":
        return "head.weight"
    if not name.startswith("model.layers."):
        return None
    parts = name.split(".")
    index = parts[2]
    rest = ".".join(parts[3:])
    mapping = {
        "input_layernorm.weight": "ln1.weight",
        "post_attention_layernorm.weight": "ln2.weight",
        "self_attn.o_proj.weight": "attn.out.weight",
        "mlp.gate_proj.weight": "mlp.gate.weight",
        "mlp.up_proj.weight": "mlp.fc.weight",
        "mlp.down_proj.weight": "mlp.proj.weight",
    }
    if rest in mapping:
        return f"blocks.{index}.{mapping[rest]}"
    if rest in ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"):
        # Fused below.
        return None
    return None


def payload(array: np.ndarray) -> dict:
    return {
        "dtype": "float32",
        "shape": list(array.shape),
        "data": np.asarray(array, dtype=np.float32).round(6).tolist(),
    }


def main() -> int:
    torch, transformers = need_transformers()
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size=12,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=2,  # != hidden / n_head (4)
        max_position_embeddings=8,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        attention_dropout=0.0,
    )
    model = transformers.LlamaForCausalLM(config).eval()
    state = {name: parameter.detach().numpy() for name, parameter in model.named_parameters()}

    tensors: dict = {}
    for name, array in state.items():
        ir = to_ir(name, state)
        if ir is not None:
            tensors[ir] = payload(array)
    for layer in range(config.num_hidden_layers):
        prefix = f"model.layers.{layer}.self_attn"
        fused = np.concatenate(
            [state[f"{prefix}.{proj}_proj.weight"] for proj in ("q", "k", "v")], axis=0
        )
        tensors[f"blocks.{layer}.attn.qkv.weight"] = payload(fused)

    bundle = {
        "metadata": {
            "name": "tiny_head_dim",
            "note": "Tiny Llama with head_dim != hidden/n_head mapped to the WSP transformer IR.",
            "task": "zig-parity",
            "n_head": config.num_attention_heads,
            "n_head_kv": config.num_key_value_heads,
            "n_ctx": config.max_position_embeddings,
            "rope_theta": config.rope_parameters["rope_theta"],
            "head_dim": config.head_dim,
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
    with torch.no_grad():
        greedy = model.generate(
            torch.tensor([TOKENS]),
            max_new_tokens=5,
            do_sample=False,
            pad_token_id=0,
        )[0].tolist()
    expected = {
        "tokens": TOKENS,
        "greedy_tokens": greedy[len(TOKENS):],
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
