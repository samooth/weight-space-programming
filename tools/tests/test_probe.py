"""Tests for the NumPy MLP forward-pass probe."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))

from wsp.cli import main  # noqa: E402
from wsp.errors import WspError  # noqa: E402
from wsp.io import TensorBundle, save_bundle  # noqa: E402
from wsp.probe import (  # noqa: E402
    format_probe_text,
    infer_mlp_layers,
    parse_ablations,
    parse_input,
    probe_bundle,
)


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
        },
        metadata={"name": "tiny"},
    )


class ProbeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.dir = Path(self.temp.name)
        self.cache = self.dir / "cache"
        self.bundle = tiny_bundle()

    def tearDown(self) -> None:
        self.temp.cleanup()

    def run_probe(self, input_value, **kwargs):
        kwargs.setdefault("cache_dir", self.cache)
        kwargs.setdefault("use_cache", False)
        return probe_bundle(self.bundle, input_value, **kwargs)

    def test_infer_layers(self) -> None:
        layers, notes = infer_mlp_layers(self.bundle)
        self.assertEqual([layer.name for layer in layers], ["layer1", "layer2"])
        self.assertEqual([tuple(layer.weight.shape) for layer in layers], [(4, 3), (2, 4)])
        self.assertEqual(layers[0].bias_name, "layer1.bias")
        self.assertEqual(notes, [])

    def test_forward_and_behavior(self) -> None:
        result = self.run_probe("1,0,-1", top_k=2)
        self.assertTrue(np.allclose(result.logits, [0.45, -0.34], atol=1e-5))
        self.assertTrue(np.allclose(result.activations[0]["post_activation"]["values"], [0.8, 0, 0, 0]))
        self.assertEqual(result.behavior["predicted"], 0)
        self.assertAlmostEqual(result.behavior["probability_sum"], 1.0, places=9)
        self.assertAlmostEqual(result.behavior["margin"], 0.79, places=5)
        self.assertEqual(result.behavior["top_k"][0]["index"], 0)
        self.assertEqual(result.architecture["type"], "mlp")

    def test_labels(self) -> None:
        result = self.run_probe([1, 0, -1], labels=["cat", "dog"], top_k=2)
        self.assertEqual(result.behavior["predicted_label"], "cat")
        self.assertEqual([item["label"] for item in result.behavior["top_k"]], ["cat", "dog"])

    def test_capture_selection_and_sampling(self) -> None:
        result = self.run_probe("1,1,1", capture=["logits"], max_capture_elements=2)
        self.assertEqual(result.activations, [])
        result = self.run_probe("1,1,1", layers=[0], max_capture_elements=2)
        self.assertEqual(len(result.activations), 1)
        self.assertTrue(result.activations[0]["post_activation"]["sampled"])
        self.assertEqual(result.activations[0]["post_activation"]["total"], 4)
        self.assertEqual(len(result.activations[0]["post_activation"]["values"]), 2)

    def test_neuron_ablation(self) -> None:
        result = self.run_probe("1,1,1", ablations=["neuron:0:2"], top_k=2)
        self.assertEqual(len(result.ablations), 1)
        delta = result.ablations[0]["delta_logits"]
        self.assertTrue(np.allclose(delta, [-0.29, 0.145], atol=1e-5))
        self.assertAlmostEqual(result.ablations[0]["delta_norm"], 0.3242, places=3)

    def test_layer_ablation(self) -> None:
        result = self.run_probe("1,1,1", ablations=["layer:0"], top_k=2)
        delta = result.ablations[0]["delta_logits"]
        self.assertTrue(np.allclose(delta, [-0.45, 0.205], atol=1e-5))

    def test_direction_ablation(self) -> None:
        result = self.run_probe(
            "1,1,1",
            ablations=["direction:0"],
            direction=[1.0, 0.0, 0.0, 0.0],
        )
        delta = result.ablations[0]["delta_logits"]
        self.assertTrue(np.allclose(delta, [-0.3, 0.18], atol=1e-5))

    def test_invalid_inputs_and_ablations(self) -> None:
        with self.assertRaises(WspError):
            self.run_probe("1,2")
        with self.assertRaises(WspError):
            self.run_probe("1,0,-1", labels=["only-one"])
        with self.assertRaises(WspError):
            self.run_probe("1,0,-1", ablations=["head:0:1"])
        with self.assertRaises(WspError):
            self.run_probe("1,0,-1", ablations=["neuron:9:0"])
        with self.assertRaises(WspError):
            self.run_probe("1,0,-1", ablations=["direction:0"])
        with self.assertRaises(WspError):
            self.run_probe("1,0,-1", layers=[5])
        with self.assertRaises(WspError):
            parse_input("not numbers")
        with self.assertRaises(WspError):
            parse_ablations("layer:7", infer_mlp_layers(self.bundle)[0])

    def test_cache_roundtrip(self) -> None:
        first = self.run_probe("1,0,-1", use_cache=True)
        self.assertFalse(first.cache["hit"])
        second = self.run_probe("1,0,-1", use_cache=True)
        self.assertTrue(second.cache["hit"])
        self.assertEqual(first.logits, second.logits)
        self.assertTrue(second.cache["path"].endswith(".json"))

    def test_text_output(self) -> None:
        text = format_probe_text(self.run_probe("1,0,-1", top_k=2))
        self.assertIn("probe: mlp", text)
        self.assertIn("predicted: 0", text)
        self.assertIn("layer 0 layer1", text)

    def test_cli_json(self) -> None:
        path = self.dir / "tiny.json"
        save_bundle(self.bundle, path)
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = main(
                [
                    "probe",
                    str(path),
                    "--input",
                    "1,0,-1",
                    "--top-k",
                    "2",
                    "--json",
                    "--no-cache",
                ]
            )
        self.assertEqual(code, 0)
        payload = json.loads(buffer.getvalue())
        self.assertTrue(np.allclose(payload["logits"], [0.45, -0.34], atol=1e-5))
        self.assertEqual(payload["architecture"]["type"], "mlp")

    def test_cli_input_file(self) -> None:
        path = self.dir / "tiny.json"
        input_path = self.dir / "input.json"
        save_bundle(self.bundle, path)
        input_path.write_text(json.dumps({"input": [1, 0, -1]}), encoding="utf-8")
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = main(
                [
                    "probe",
                    str(path),
                    "--input-file",
                    str(input_path),
                    "--json",
                    "--no-cache",
                ]
            )
        self.assertEqual(code, 0)
        payload = json.loads(buffer.getvalue())
        self.assertTrue(np.allclose(payload["logits"], [0.45, -0.34], atol=1e-5))


if __name__ == "__main__":
    unittest.main()
