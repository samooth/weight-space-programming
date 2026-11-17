"""Generate a tiny local case study that mimics the WSP "loop" pathology.

This is a didactic analogue of Experiment 8 in "Sparks of Weight-Space
Programming": a base model whose output logits are nearly tied (high entropy,
loop-like indecision) and an edited twin where a single direction has been
removed from the first hidden layer. No training and no gradients are used.

Run from ``tools/``:

    python cases/generate_case.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wsp.io import TensorBundle, save_bundle

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parent / "examples"

INPUT = np.array([1.0, 0.0, -1.0], dtype=np.float32)


def base_bundle() -> TensorBundle:
    # Hidden neuron 0 writes a nearly uniform tie into both outputs.
    w1 = np.array(
        [
            [0.90, -0.10, 0.20],
            [-0.20, 0.80, -0.30],
            [0.40, 0.30, 0.70],
            [-0.60, 0.10, 0.50],
        ],
        dtype=np.float32,
    )
    b1 = np.array([-0.50, -0.20, 0.05, 0.0], dtype=np.float32)
    # Output weights for hidden 0 are almost identical -> tie / loop.
    w2 = np.array(
        [
            [2.50, -0.30, 0.20, 0.40],
            [0.00, 0.25, -0.10, 0.80],
        ],
        dtype=np.float32,
    )
    b2 = np.array([0.0, 0.5], dtype=np.float32)
    return TensorBundle(
        {"layer1.weight": w1, "layer1.bias": b1, "layer2.weight": w2, "layer2.bias": b2},
        metadata={
            "name": "tiny_loop_mlp",
            "note": "Base of the local WSP case study (loop-like tie).",
            "task": "wsp-case",
        },
    )


def edited_bundle() -> TensorBundle:
    base = base_bundle()
    w1 = base.tensors["layer1.weight"].copy()
    direction = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    d = direction / np.linalg.norm(direction)
    # project_out on the output axis: W <- W - d (d^T W)
    delta = -np.outer(d, d @ w1)
    w1 = w1 + delta
    tensors = dict(base.tensors)
    tensors["layer1.weight"] = w1.astype(np.float32)
    return TensorBundle(
        tensors,
        metadata={
            "name": "tiny_loop_mlp_edited",
            "note": "One direction removed from layer1.weight (output axis).",
            "task": "wsp-case",
            "edit": "direction:layer1.output:[1,0,0,0]",
        },
    )


def main() -> int:
    EXAMPLES.mkdir(parents=True, exist_ok=True)
    save_bundle(base_bundle(), EXAMPLES / "tiny_loop_mlp.json")
    save_bundle(edited_bundle(), EXAMPLES / "tiny_loop_mlp_edited.json")
    print("wrote", EXAMPLES / "tiny_loop_mlp.json")
    print("wrote", EXAMPLES / "tiny_loop_mlp_edited.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
