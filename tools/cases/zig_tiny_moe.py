"""Generate a tiny MoE (qwen3moe-style) fixture and reference logits.

No torch/transformers dependency: the reference forward pass is computed with
NumPy using the same math as zig/src/transformer.zig (RMSNorm, QK-norm, RoPE,
GQA, SwiGLU experts, top-k router softmax).

Run from the repo root:
    python3 tools/cases/zig_tiny_moe.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT_BUNDLE = REPO / "tools" / "examples" / "tiny_moe.json"
OUT_EXPECTED = REPO / "tools" / "artifacts" / "tiny_moe_expected.json"
TOKENS = [1, 2, 0]

CFG = dict(
    n_layer=1,
    n_head=2,
    n_head_kv=1,
    n_embd=4,
    n_ctx=8,
    vocab=6,
    head_dim=2,
    rope_theta=10000.0,
    rms_eps=1e-6,
    n_expert=4,
    n_expert_used=2,
    expert_ff=3,
)


def rms_norm(x, w, eps):
    inv = 1.0 / np.sqrt(np.mean(x * x) + eps)
    return x * inv * w


def silu(x):
    return x / (1.0 + np.exp(-x))


def apply_rope(vec, pos, head_dim, n_heads, theta):
    out = vec.copy()
    half = head_dim // 2
    for h in range(n_heads):
        for i in range(half):
            freq = 1.0 / (theta ** ((2 * i) / head_dim))
            angle = pos * freq
            c, s = np.cos(angle), np.sin(angle)
            i0 = h * head_dim + 2 * i
            i1 = i0 + 1
            v0, v1 = out[i0], out[i1]
            out[i0] = v0 * c - v1 * s
            out[i1] = v0 * s + v1 * c
    return out


def matvec(w, x):
    return w @ x


def softmax(x):
    x = x - np.max(x)
    e = np.exp(x)
    return e / e.sum()


def forward(tokens, t):
    c = CFG
    d = c["n_embd"]
    hd = c["head_dim"]
    q_dim = c["n_head"] * hd
    kv_dim = c["n_head_kv"] * hd
    seq = len(tokens)
    x = np.zeros((seq, d), dtype=np.float64)
    for p, tok in enumerate(tokens):
        x[p] = t["token_embd.weight"][tok]

    k_cache = np.zeros((c["n_layer"], seq, kv_dim), dtype=np.float64)
    v_cache = np.zeros((c["n_layer"], seq, kv_dim), dtype=np.float64)

    for layer in range(c["n_layer"]):
        pfx = f"blk.{layer}."
        # attention
        for pos in range(seq):
            xn = rms_norm(x[pos], t[pfx + "attn_norm.weight"], c["rms_eps"])
            q = matvec(t[pfx + "attn_q.weight"], xn)
            k = matvec(t[pfx + "attn_k.weight"], xn)
            v = matvec(t[pfx + "attn_v.weight"], xn)
            # qk norm per head
            for h in range(c["n_head"]):
                q[h * hd:(h + 1) * hd] = rms_norm(q[h * hd:(h + 1) * hd], t[pfx + "attn_q_norm.weight"], c["rms_eps"])
            for h in range(c["n_head_kv"]):
                k[h * hd:(h + 1) * hd] = rms_norm(k[h * hd:(h + 1) * hd], t[pfx + "attn_k_norm.weight"], c["rms_eps"])
            q = apply_rope(q, pos, hd, c["n_head"], c["rope_theta"])
            k = apply_rope(k, pos, hd, c["n_head_kv"], c["rope_theta"])
            k_cache[layer, pos] = k
            v_cache[layer, pos] = v

            concat = np.zeros(q_dim, dtype=np.float64)
            for h in range(c["n_head"]):
                qh = q[h * hd:(h + 1) * hd]
                kv_head = h // (c["n_head"] // c["n_head_kv"])
                scores = np.zeros(pos + 1, dtype=np.float64)
                for kp in range(pos + 1):
                    kh = k_cache[layer, kp, kv_head * hd:(kv_head + 1) * hd]
                    scores[kp] = np.dot(qh, kh) / np.sqrt(hd)
                w = softmax(scores)
                for kp in range(pos + 1):
                    vh = v_cache[layer, kp, kv_head * hd:(kv_head + 1) * hd]
                    concat[h * hd:(h + 1) * hd] += w[kp] * vh
            attn_out = matvec(t[pfx + "attn_output.weight"], concat)
            x[pos] = x[pos] + attn_out

        # ffn moe
        for pos in range(seq):
            xn = rms_norm(x[pos], t[pfx + "ffn_norm.weight"], c["rms_eps"])
            router_logits = matvec(t[pfx + "ffn_gate_inp.weight"], xn)  # [n_expert]
            top = np.argsort(router_logits)[::-1][:c["n_expert_used"]]
            sel = router_logits[top]
            sw = softmax(sel)
            out = np.zeros(d, dtype=np.float64)
            for idx, weight in zip(top, sw):
                gate = matvec(t[pfx + "ffn_gate_exps.weight"][idx], xn)
                up = matvec(t[pfx + "ffn_up_exps.weight"][idx], xn)
                hidden = silu(gate) * up
                out += weight * matvec(t[pfx + "ffn_down_exps.weight"][idx], hidden)
            x[pos] = x[pos] + out

    last = rms_norm(x[-1], t["output_norm.weight"], c["rms_eps"])
    logits = matvec(t["output.weight"], last)
    return logits, router_logits if False else None


def main():
    rng = np.random.default_rng(7)
    c = CFG
    d, v, hd = c["n_embd"], c["vocab"], c["head_dim"]
    q_dim = c["n_head"] * hd
    kv_dim = c["n_head_kv"] * hd
    ne, ff = c["n_expert"], c["expert_ff"]

    tensors = {
        "token_embd.weight": rng.normal(0, 0.2, (v, d)).astype(np.float32),
        "output_norm.weight": (np.ones(d) + rng.normal(0, 0.01, d)).astype(np.float32),
        "output.weight": rng.normal(0, 0.2, (v, d)).astype(np.float32),
        "blk.0.attn_norm.weight": (np.ones(d) + rng.normal(0, 0.01, d)).astype(np.float32),
        "blk.0.attn_q.weight": rng.normal(0, 0.2, (q_dim, d)).astype(np.float32),
        "blk.0.attn_k.weight": rng.normal(0, 0.2, (kv_dim, d)).astype(np.float32),
        "blk.0.attn_v.weight": rng.normal(0, 0.2, (kv_dim, d)).astype(np.float32),
        "blk.0.attn_q_norm.weight": (np.ones(hd) + rng.normal(0, 0.01, hd)).astype(np.float32),
        "blk.0.attn_k_norm.weight": (np.ones(hd) + rng.normal(0, 0.01, hd)).astype(np.float32),
        "blk.0.attn_output.weight": rng.normal(0, 0.2, (d, q_dim)).astype(np.float32),
        "blk.0.ffn_norm.weight": (np.ones(d) + rng.normal(0, 0.01, d)).astype(np.float32),
        "blk.0.ffn_gate_inp.weight": rng.normal(0, 0.2, (ne, d)).astype(np.float32),
        "blk.0.ffn_gate_exps.weight": rng.normal(0, 0.2, (ne, ff, d)).astype(np.float32),
        "blk.0.ffn_up_exps.weight": rng.normal(0, 0.2, (ne, ff, d)).astype(np.float32),
        "blk.0.ffn_down_exps.weight": rng.normal(0, 0.2, (ne, d, ff)).astype(np.float32),
    }
    # round-trip through float32 representation (matches JSON storage)
    tensors = {k: np.asarray(np.asarray(v, dtype=np.float32).reshape(-1).round(6), dtype=np.float32).reshape(v.shape) for k, v in tensors.items()}

    # also capture router for the last token (layer 0) for parity checks
    # recompute just router on last token
    # run full forward
    logits, _ = forward(TOKENS, tensors)

    # router reference for last token after attention
    # recompute to expose router
    d0 = c["n_embd"]
    x = np.zeros((len(TOKENS), d0), dtype=np.float64)
    for p, tok in enumerate(TOKENS):
        x[p] = tensors["token_embd.weight"][tok]
    # layer 0 attention only
    layer=0; pfx=f"blk.{layer}."
    seq=len(TOKENS)
    k_cache = np.zeros((seq, kv_dim), dtype=np.float64)
    v_cache = np.zeros((seq, kv_dim), dtype=np.float64)
    for pos in range(seq):
        xn = rms_norm(x[pos], tensors[pfx+"attn_norm.weight"], c["rms_eps"])
        q = matvec(tensors[pfx+"attn_q.weight"], xn)
        k = matvec(tensors[pfx+"attn_k.weight"], xn)
        v = matvec(tensors[pfx+"attn_v.weight"], xn)
        for h in range(c["n_head"]):
            q[h*hd:(h+1)*hd] = rms_norm(q[h*hd:(h+1)*hd], tensors[pfx+"attn_q_norm.weight"], c["rms_eps"])
        for h in range(c["n_head_kv"]):
            k[h*hd:(h+1)*hd] = rms_norm(k[h*hd:(h+1)*hd], tensors[pfx+"attn_k_norm.weight"], c["rms_eps"])
        q = apply_rope(q, pos, hd, c["n_head"], c["rope_theta"])
        k = apply_rope(k, pos, hd, c["n_head_kv"], c["rope_theta"])
        k_cache[pos]=k; v_cache[pos]=v
        concat=np.zeros(q_dim,dtype=np.float64)
        for h in range(c["n_head"]):
            qh=q[h*hd:(h+1)*hd]; kvh=h//(c["n_head"]//c["n_head_kv"])
            scores=np.array([np.dot(qh,k_cache[kp,kvh*hd:(kvh+1)*hd])/np.sqrt(hd) for kp in range(pos+1)])
            w=softmax(scores)
            for kp in range(pos+1):
                concat[h*hd:(h+1)*hd]+=w[kp]*v_cache[kp,kvh*hd:(kvh+1)*hd]
        x[pos]=x[pos]+matvec(tensors[pfx+"attn_output.weight"], concat)
    xn = rms_norm(x[-1], tensors[pfx+"ffn_norm.weight"], c["rms_eps"])
    router_logits = matvec(tensors[pfx+"ffn_gate_inp.weight"], xn)
    top = np.argsort(router_logits)[::-1][:c["n_expert_used"]].tolist()
    sel = router_logits[top]
    sw = softmax(sel)

    probs = softmax(logits)
    order = np.argsort(logits)[::-1]
    top_logits = [(int(i), float(logits[i])) for i in order[:5]]
    top_probs = [(int(i), float(probs[i])) for i in order[:5]]

    bundle = {
        "metadata": {
            "name": "tiny_moe",
            "note": "Tiny qwen3moe-style MoE (GQA+QK norm+RoPE+SwiGLU experts+top-k router).",
            "task": "zig-moe-parity",
            "n_head": c["n_head"],
            "n_head_kv": c["n_head_kv"],
            "n_ctx": c["n_ctx"],
            "n_layer": c["n_layer"],
            "n_embd": c["n_embd"],
            "n_ff": 0,
            "vocab_size": c["vocab"],
            "rope_theta": c["rope_theta"],
            "rms_eps": c["rms_eps"],
            "head_dim": c["head_dim"],
            "expert_count": c["n_expert"],
            "expert_used_count": c["n_expert_used"],
            "expert_ff": c["expert_ff"],
        },
        "tensors": {},
    }
    for name, arr in tensors.items():
        a = np.asarray(arr, dtype=np.float32)
        bundle["tensors"][name] = {
            "dtype": "float32",
            "shape": list(a.shape),
            "data": a.reshape(-1).round(6).tolist(),
        }

    expected = {
        "tokens": TOKENS,
        "predicted": int(order[0]),
        "logits": [float(x) for x in np.asarray(logits, dtype=np.float64).round(6)],
        "top_logits": top_logits,
        "top_probs": top_probs,
        "router": {
            "layer": 0,
            "token_pos": len(TOKENS) - 1,
            "logits": [float(x) for x in np.asarray(router_logits, dtype=np.float64).round(6)],
            "top_indices": top,
            "top_weights": [float(x) for x in np.asarray(sw, dtype=np.float64).round(6)],
        },
    }

    OUT_BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    OUT_EXPECTED.parent.mkdir(parents=True, exist_ok=True)
    OUT_BUNDLE.write_text(json.dumps(bundle, indent=1) + "\n", encoding="utf-8")
    OUT_EXPECTED.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_BUNDLE}")
    print(f"wrote {OUT_EXPECTED}")
    print("top logits:", top_logits[:3])
    print("router top:", top, [round(float(x),6) for x in sw])


if __name__ == "__main__":
    main()
