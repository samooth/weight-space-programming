"""Tests for the optional transformer probe. Skipped without torch/transformers."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(TOOLS))

try:
    import torch  # noqa: F401
    import transformers

    HAVE_HF = True
except ImportError:  # pragma: no cover - depends on the environment
    HAVE_HF = False

from wsp.cli import main  # noqa: E402
from wsp.errors import WspError  # noqa: E402
from wsp.probe import format_probe_text  # noqa: E402
import wsp.probe_hf as probe_hf_module  # noqa: E402
from wsp.probe_hf import load_hf_model, probe_hf_model  # noqa: E402


@unittest.skipUnless(HAVE_HF, "torch/transformers not available")
class TransformerProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.model_dir = cls.root / "tiny-gpt2"
        config = transformers.GPT2Config(
            vocab_size=32,
            n_positions=16,
            n_embd=16,
            n_layer=2,
            n_head=2,
            n_inner=32,
        )
        model = transformers.GPT2LMHeadModel(config)
        model.save_pretrained(cls.model_dir)
        cls.model = load_hf_model(cls.model_dir)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temp.cleanup()

    def test_forward_attention_and_logit_lens(self) -> None:
        result = probe_hf_model(
            self.model,
            [1, 2, 3],
            layers=[0, 1],
            heads=[0, 1],
            top_k=3,
        )
        self.assertEqual(result.architecture["type"], "transformer")
        self.assertEqual(result.architecture["layer_count"], 2)
        self.assertEqual(len(result.logits), 32)
        self.assertEqual(len(result.activations), 2)
        self.assertEqual(len(result.attention), 4)
        self.assertEqual(len(result.logit_lens), 2)
        self.assertEqual(result.attention[0]["original_shape"], [3, 3])
        self.assertEqual(len(result.attention[0]["row_sums"]), 3)
        self.assertTrue(np.isclose(sum(result.attention[0]["row_sums"]), 3.0, atol=1e-5))
        self.assertEqual(result.behavior["top_k"][0]["index"], int(np.argmax(result.logits)))
        self.assertIn("transformer", format_probe_text(result))

    def test_head_ablation(self) -> None:
        result = probe_hf_model(
            self.model,
            [1, 2, 3],
            layers=[0],
            heads=[0],
            top_k=3,
            ablations=["head:0:0"],
        )
        self.assertEqual(len(result.ablations), 1)
        ablation = result.ablations[0]
        self.assertEqual(ablation["spec"], "head:0:0")
        self.assertGreater(ablation["delta_norm"], 0.0)
        self.assertEqual(ablation["kind"], "head")

    def test_invalid_requests(self) -> None:
        with self.assertRaises(WspError):
            probe_hf_model(self.model, [1, 2, 3], ablations=["head:9:0"])
        with self.assertRaises(WspError):
            probe_hf_model(self.model, [1, 2, 3], capture=["nope"])
        with self.assertRaises(WspError):
            probe_hf_model(self.model, [1, 2, 3], max_tokens=2)

    def test_attention_capture_budget(self) -> None:
        with mock.patch.object(probe_hf_module, "MAX_ATTENTION_CAPTURES", 1):
            with self.assertRaises(WspError):
                probe_hf_model(self.model, [1, 2, 3], layers=[0, 1], heads=[0, 1])

    def test_labels_take_precedence(self) -> None:
        labels = [f"token{index}" for index in range(32)]
        result = probe_hf_model(
            self.model,
            [1, 2, 3],
            layers=[0],
            heads=[0],
            top_k=3,
            labels=labels,
        )
        self.assertEqual(result.behavior["predicted_label"], labels[result.behavior["predicted"]])
        self.assertTrue(
            all(item["label"].startswith("token") for item in result.behavior["top_k"])
        )

    def test_cli(self) -> None:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = main(
                [
                    "probe-hf",
                    str(self.model_dir),
                    "--input-ids",
                    "1,2,3",
                    "--layers",
                    "0",
                    "--heads",
                    "0,1",
                    "--json",
                ]
            )
        self.assertEqual(code, 0)
        payload = json.loads(buffer.getvalue())
        self.assertEqual(payload["architecture"]["type"], "transformer")
        self.assertEqual(len(payload["attention"]), 2)


@unittest.skipUnless(HAVE_HF, "torch/transformers not available")
class TransformerServerTests(unittest.TestCase):
    def setUp(self) -> None:
        from wsp.serve import create_server

        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.model_dir = self.root / "tiny-gpt2"
        config = transformers.GPT2Config(
            vocab_size=32,
            n_positions=16,
            n_embd=16,
            n_layer=1,
            n_head=2,
            n_inner=32,
        )
        transformers.GPT2LMHeadModel(config).save_pretrained(self.model_dir)
        self.server = create_server(roots=[self.root], port=0, output_root=self.root)
        import threading

        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.port}"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.thread.join(timeout=5)
        self.temp.cleanup()

    def _post(self, path: str, payload: dict):
        import urllib.error
        import urllib.request

        data = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        token = self.server.csrf_token
        headers["X-CSRF-Token"] = token
        request = urllib.request.Request(
            self.base + path, data=data, headers=headers, method="POST"
        )
        with urllib.request.urlopen(request) as response:
            return response.status, json.loads(response.read())

    def test_probe_hf_endpoint(self) -> None:
        status, payload = self._post(
            "/api/probe-hf",
            {
                "root": 0,
                "path": "tiny-gpt2",
                "input_ids": [1, 2, 3],
                "layers": [0],
                "heads": [0],
                "top_k": 3,
            },
        )
        self.assertEqual(status, 200)
        result = payload["result"]
        self.assertEqual(result["architecture"]["type"], "transformer")
        self.assertEqual(len(result["attention"]), 1)


if __name__ == "__main__":
    unittest.main()
