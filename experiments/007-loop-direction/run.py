#!/usr/bin/env python3
"""Experiment 007 — local analogue of WSP Experiment 8 (loop-direction removal).

We generate tiny two-layer MLPs with an injected near-tie "loop" pathology:
for inputs x = t*u near t=1 the logits tie; other hidden units are inactive.
`wspz search` uses a bounded jspace Jacobian on a single probe input (t=1) and
applies `project_out` to `layer1.weight`; we compare it with a random
norm-matched direction and the injected oracle direction on held-out scales.

Run from the repository root after `cd zig && zig build`:

    python3 experiments/007-loop-direction/run.py
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from wsp.io import TensorBundle, save_bundle  # noqa: E402

DEFAULT_WSPZ = ROOT / "zig" / "zig-out" / "bin" / "wspz"
DIM = 8
HIDDEN = 32
SEEDS = [100, 101, 102, 103, 104]
HELD_OUT_SCALES = [0.9, 0.95, 1.05, 1.1]
BOOTSTRAP_RESAMPLES = 5000
BOOTSTRAP_SEED = 0


def make_seed_model(seed: int):
    """Construct a base model whose logits tie at x = u (only hidden 0 active)."""
    rng = np.random.default_rng(seed)
    u = rng.normal(size=DIM)
    u = u / np.linalg.norm(u)
    alpha = float(rng.uniform(1.0, 1.8))

    w1 = np.zeros((HIDDEN, DIM), dtype=np.float32)
    w1[0] = (alpha * u).astype(np.float32)
    for i in range(1, HIDDEN):
        row = rng.normal(size=DIM)
        row = row - (row @ u) * u  # keep every control row orthogonal to u
        w1[i] = row.astype(np.float32)
    b1 = np.zeros(HIDDEN, dtype=np.float32)
    for i in range(1, HIDDEN):
        b1[i] = -3.0 * float(np.linalg.norm(w1[i])) - 1.0

    a = float(rng.uniform(1.5, 2.5))
    w2 = np.zeros((2, HIDDEN), dtype=np.float32)
    w2[0, 0] = a
    w2[1, 0] = 0.0
    common = rng.normal(scale=0.1, size=HIDDEN - 1)
    w2[0, 1:] = common
    w2[1, 1:] = common
    b2 = np.zeros(2, dtype=np.float32)
    # Hidden 0 activates with alpha at x = u; this makes both logits equal.
    b2[1] = a * alpha
    return {
        "u": u,
        "alpha": alpha,
        "a": a,
        "tensors": {
            "layer1.weight": w1,
            "layer1.bias": b1,
            "layer2.weight": w2,
            "layer2.bias": b2,
        },
    }


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=True, capture_output=True, text=True)


def vector_arg(values: np.ndarray) -> str:
    return ",".join(f"{float(v):.9g}" for v in values)


def probe(wspz: Path, model: Path, x: np.ndarray) -> dict:
    result = run([
        str(wspz), "probe", str(model), vector_arg(x),
        "--top-k", "2", "--max-passes", "1", "--json",
    ])
    return json.loads(result.stdout)


def bootstrap_ci(values: list[float], resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED):
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(arr), size=(resamples, len(arr)))
    means = arr[draws].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(arr.mean()), "ci95": [float(lo), float(hi)]}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wspz", type=Path, default=DEFAULT_WSPZ)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()

    if not args.wspz.exists():
        raise SystemExit(f"wspz binary not found at {args.wspz}; run `cd zig && zig build`")

    out_dir = args.out_dir
    artifacts = out_dir / "artifacts"
    logs = out_dir / "logs"
    analysis = out_dir / "analysis"
    for directory in (artifacts, logs, analysis):
        directory.mkdir(parents=True, exist_ok=True)

    run_meta = {
        "experiment": "007-loop-direction",
        "engine": "wspz",
        "wspz": str(args.wspz.relative_to(ROOT)) if args.wspz.is_relative_to(ROOT) else str(args.wspz),
        "seeds": SEEDS,
        "model": {"kind": "mlp", "input_dim": DIM, "hidden": HIDDEN, "outputs": 2},
        "search_budget": {"goal": "margin", "candidates": 3, "max_passes": 19, "top_k": 2},
        "conditions": ["base", "search", "random_direction", "oracle"],
        "held_out_scales": HELD_OUT_SCALES,
        "bootstrap": {"resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED, "confidence": 0.95},
    }
    (logs / "run.json").write_text(json.dumps(run_meta, indent=2) + "\n")

    rows: list[dict] = []
    log_path = logs / "results.jsonl"
    log_path.write_text("")

    for seed in SEEDS:
        model = make_seed_model(seed)
        u = model["u"]
        seed_dir = artifacts / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        base_path = seed_dir / "base.json"
        save_bundle(
            TensorBundle(
                model["tensors"],
                metadata={"name": f"loop_mlp_seed_{seed}", "task": "experiment-007"},
            ),
            base_path,
        )

        # 1) jspace search: bounded forward passes on one probe input.
        search_path = seed_dir / "search.json"
        search_cmd = [
            str(args.wspz), "search", str(base_path), vector_arg(u),
            "--tensor", "layer1.weight", "--axis", "input",
            "--candidates", "3", "--goal", "margin", "--top-k", "2",
            "--max-passes", "19", "--out", str(search_path), "--json",
        ]
        search_result = json.loads(run(search_cmd).stdout)
        (seed_dir / "search_report.json").write_text(json.dumps(search_result, indent=2) + "\n")

        # 2) Norm-matched random direction control (same operator and tensor).
        rng_control = np.random.default_rng(seed + 1_000_000)
        random_direction = rng_control.normal(size=DIM)
        random_direction /= np.linalg.norm(random_direction)
        random_path = seed_dir / "random_direction.json"
        run([
            str(args.wspz), "edit", str(base_path), "--op", "project_out",
            "--tensor", "layer1.weight", "--axis", "input",
            "--direction", vector_arg(random_direction),
            "--out", str(random_path),
        ])

        # 3) Oracle direction: remove the injected loop direction directly.
        oracle_path = seed_dir / "oracle.json"
        run([
            str(args.wspz), "edit", str(base_path), "--op", "project_out",
            "--tensor", "layer1.weight", "--axis", "input",
            "--direction", vector_arg(u),
            "--out", str(oracle_path),
        ])

        conditions = {
            "base": base_path,
            "search": search_path,
            "random_direction": random_path,
            "oracle": oracle_path,
        }
        held_out_inputs = [scale * u for scale in HELD_OUT_SCALES]
        side_inputs = [-u, -0.2 * u + 0.5 * _orthogonal(u, seed)]

        observations: dict[str, dict] = {}
        for name, path in conditions.items():
            held = [probe(args.wspz, path, x) for x in held_out_inputs]
            side = [probe(args.wspz, path, x) for x in side_inputs]
            observations[name] = {
                "probe_input": probe(args.wspz, path, u),
                "held_out": held,
                "side": side,
            }

        base_held = [item["margin"] for item in observations["base"]["held_out"]]
        base_side = observations["base"]["side"]

        def summarize_condition(name: str) -> dict:
            held = observations[name]["held_out"]
            side = observations[name]["side"]
            margin_improvements = [h["margin"] - b for h, b in zip(held, base_held)]
            entropy_reductions = [
                b["entropy"] - h["entropy"]
                for h, b in zip(held, observations["base"]["held_out"])
            ]
            side_agreement = float(np.mean([s["predicted"] == b["predicted"] for s, b in zip(side, base_side)]))
            side_margin_delta = max(abs(s["margin"] - b["margin"]) for s, b in zip(side, base_side))
            return {
                "held_out_margin_improvement": float(np.mean(margin_improvements)),
                "held_out_entropy_reduction": float(np.mean(entropy_reductions)),
                "side_effect_prediction_agreement": side_agreement,
                "side_effect_max_margin_delta": float(side_margin_delta),
                "probe_margin": float(observations[name]["probe_input"]["margin"]),
                "probe_entropy": float(observations[name]["probe_input"]["entropy"]),
            }

        condition_stats = {name: summarize_condition(name) for name in conditions}
        search_best = search_result["search"]["best"]
        direction = np.asarray(search_best["direction"], dtype=np.float64)
        alignment = float(abs(np.dot(direction, u)) / (np.linalg.norm(direction) * np.linalg.norm(u)))

        row = {
            "seed": seed,
            "alpha": model["alpha"],
            "logit_gain": model["a"],
            "base_probe_margin": float(observations["base"]["probe_input"]["margin"]),
            "conditions": condition_stats,
            "search_vs_random_margin_gain": (
                condition_stats["search"]["held_out_margin_improvement"]
                - condition_stats["random_direction"]["held_out_margin_improvement"]
            ),
            "search_direction_alignment": alignment,
            "search_changed_params": int(search_best["changed_params"]),
            "search_passes_used": int(search_result["search"]["budget"]["passes_used"]),
            "search_best_rank": int(search_best["rank"]),
        }
        rows.append(row)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, sort_keys=True) + "\n")

        print(
            f"seed {seed}: base={row['base_probe_margin']:.3g} "
            f"search_improvement={row['conditions']['search']['held_out_margin_improvement']:.3f} "
            f"random_improvement={row['conditions']['random_direction']['held_out_margin_improvement']:.3f} "
            f"align={alignment:.6f}"
        )

    summary = {
        "experiment": "007-loop-direction",
        "seeds": SEEDS,
        "held_out_scales": HELD_OUT_SCALES,
        "bootstrap": {"resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED, "confidence": 0.95},
        "search_held_out_margin_improvement": bootstrap_ci([
            row["conditions"]["search"]["held_out_margin_improvement"] for row in rows
        ]),
        "random_held_out_margin_improvement": bootstrap_ci([
            row["conditions"]["random_direction"]["held_out_margin_improvement"] for row in rows
        ]),
        "oracle_held_out_margin_improvement": bootstrap_ci([
            row["conditions"]["oracle"]["held_out_margin_improvement"] for row in rows
        ]),
        "search_minus_random_margin_improvement": bootstrap_ci([
            row["search_vs_random_margin_gain"] for row in rows
        ]),
        "search_held_out_entropy_reduction": bootstrap_ci([
            row["conditions"]["search"]["held_out_entropy_reduction"] for row in rows
        ]),
        "search_side_effect_prediction_agreement": float(np.mean([
            row["conditions"]["search"]["side_effect_prediction_agreement"] for row in rows
        ])),
        "search_changed_params": sorted({row["search_changed_params"] for row in rows}),
        "search_passes_used": sorted({row["search_passes_used"] for row in rows}),
        "mean_direction_alignment": float(np.mean([row["search_direction_alignment"] for row in rows])),
        "per_seed": rows,
    }
    (analysis / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    def fmt(bucket: dict) -> str:
        return f"{bucket['mean']:.4f} [{bucket['ci95'][0]:.4f}, {bucket['ci95'][1]:.4f}]"

    print("\nSummary (mean over 5 seeds, bootstrap 95% CI):")
    print("  search margin improvement:  ", fmt(summary["search_held_out_margin_improvement"]))
    print("  random margin improvement:  ", fmt(summary["random_held_out_margin_improvement"]))
    print("  oracle margin improvement:  ", fmt(summary["oracle_held_out_margin_improvement"]))
    print("  search - random:            ", fmt(summary["search_minus_random_margin_improvement"]))
    print("  search entropy reduction:   ", fmt(summary["search_held_out_entropy_reduction"]))
    print("  direction alignment:        ", f"{summary['mean_direction_alignment']:.6f}")
    print("  side-effect prediction agr.:", summary["search_side_effect_prediction_agreement"])
    return 0


def _orthogonal(u: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 2_000_000)
    c = rng.normal(size=u.shape[0])
    c = c - (c @ u) * u
    return c / np.linalg.norm(c)


if __name__ == "__main__":
    raise SystemExit(main())
