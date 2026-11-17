"""Tests for forward-pass budgets and direction ablations."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))

from wsp.bench import builtin_tasks, run_suite  # noqa: E402
from wsp.errors import WspError  # noqa: E402
from wsp.io import TensorBundle  # noqa: E402
from wsp.probe import ForwardBudget, probe_bundle  # noqa: E402


def tiny_bundle() -> TensorBundle:
    return TensorBundle(
        {
            "layer1.weight": np.array(
                [[0.8, -0.4, 0.1], [-0.2, 0.9, -0.3], [0.4, 0.3, 0.7], [-0.6, 0.1, 0.5]],
                dtype=np.float32,
            ),
            "layer1.bias": np.array([0.1, -0.2, 0.05, 0.0], dtype=np.float32),
            "layer2.weight": np.array(
                [[0.5, -0.7, 0.2, 0.4], [-0.3, 0.6, -0.1, 0.8]], dtype=np.float32
            ),
            "layer2.bias": np.array([0.05, -0.1], dtype=np.float32),
        }
    )


class ForwardBudgetTests(unittest.TestCase):
    def test_consume_and_to_dict(self) -> None:
        budget = ForwardBudget(max_passes=3, max_tokens=10)
        budget.consume(passes=1, tokens=3)
        data = budget.to_dict()
        self.assertEqual(data["passes"], 1)
        self.assertEqual(data["tokens"], 3)
        self.assertEqual(data["remaining_passes"], 2)

    def test_pass_limit(self) -> None:
        budget = ForwardBudget(max_passes=1)
        budget.consume()
        with self.assertRaises(WspError) as ctx:
            budget.consume()
        self.assertIn("forward-pass budget exceeded", str(ctx.exception))

    def test_token_limit(self) -> None:
        budget = ForwardBudget(max_tokens=2)
        with self.assertRaises(WspError):
            budget.consume(passes=1, tokens=3)

    def test_probe_budget_pass_through(self) -> None:
        bundle = tiny_bundle()
        with self.assertRaises(WspError):
            probe_bundle(bundle, [1.0, 2.0, 3.0], capture=["behavior"], max_passes=0, use_cache=False)
        result = probe_bundle(
            bundle, [1.0, 2.0, 3.0], capture=["behavior"], max_passes=1, max_tokens=3, use_cache=False
        )
        self.assertEqual(result.budget_used["passes"], 1)
        self.assertEqual(result.budget_used["tokens"], 3)
        self.assertEqual(result.to_dict()["budget_used"]["passes"], 1)

    def test_probe_budget_with_ablations(self) -> None:
        bundle = tiny_bundle()
        with self.assertRaises(WspError):
            probe_bundle(
                bundle,
                [1.0, 2.0, 3.0],
                capture=["behavior"],
                ablations=["neuron:0:0"],
                max_passes=1,
                use_cache=False,
            )
        result = probe_bundle(
            bundle,
            [1.0, 2.0, 3.0],
            capture=["behavior"],
            ablations=["neuron:0:0"],
            max_passes=2,
            use_cache=False,
        )
        self.assertEqual(result.budget_used["passes"], 2)

    def test_bench_tracks_passes(self) -> None:
        report = run_suite(builtin_tasks())
        self.assertEqual(report["summary"]["passed"], 4)
        for trial in report["trials"]:
            if trial["kind"] == "probe":
                self.assertEqual(trial["observations"]["passes_used"], 1)


try:
    import torch  # noqa: F401
    import transformers  # noqa: F401

    HAVE_HF = True
except ImportError:
    HAVE_HF = False


@unittest.skipUnless(HAVE_HF, "torch/transformers not available")
class HfBudgetAndDirectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import transformers

        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.model_dir = cls.root / "tiny-gpt2"
        config = transformers.GPT2Config(
            vocab_size=32, n_positions=16, n_embd=16, n_layer=1, n_head=2, n_inner=32
        )
        transformers.GPT2LMHeadModel(config).save_pretrained(cls.model_dir)
        from wsp.probe_hf import load_hf_model

        cls.model = load_hf_model(cls.model_dir)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temp.cleanup()

    def test_max_passes(self) -> None:
        from wsp.probe_hf import probe_hf_model

        with self.assertRaises(WspError):
            probe_hf_model(self.model, [1, 2, 3], capture=["behavior"], max_passes=0)
        result = probe_hf_model(self.model, [1, 2, 3], capture=["behavior"], max_passes=1)
        self.assertEqual(result.budget_used["passes"], 1)
        self.assertEqual(result.budget_used["tokens"], 3)

    def test_direction_ablation(self) -> None:
        from wsp.probe_hf import probe_hf_model

        before = probe_hf_model(self.model, [1, 2, 3], capture=["behavior"])
        spec = "direction:0:mlp.c_fc:" + ",".join(["1"] * 32) + ":0.5"
        result = probe_hf_model(
            self.model,
            [1, 2, 3],
            capture=["behavior"],
            ablations=[spec],
            max_passes=2,
        )
        self.assertEqual(len(result.ablations), 1)
        ablation = result.ablations[0]
        self.assertEqual(ablation["kind"], "direction")
        self.assertEqual(ablation["module"], "mlp.c_fc")
        self.assertGreater(ablation["delta_norm"], 0.0)
        self.assertEqual(result.budget_used["passes"], 2)
        after = probe_hf_model(self.model, [1, 2, 3], capture=["behavior"])
        np.testing.assert_allclose(before.logits, after.logits, rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
