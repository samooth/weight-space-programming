"""Tests for Hugging Face checkpoint resolution in wsp.io."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))

from wsp.errors import WspError  # noqa: E402
from wsp.io import (  # noqa: E402
    is_hf_checkpoint_dir,
    load_bundle,
)

try:
    import safetensors.numpy as st_numpy

    HAVE_SAFETENSORS = True
except ImportError:
    HAVE_SAFETENSORS = False


@unittest.skipUnless(HAVE_SAFETENSORS, "safetensors not installed")
class HfCheckpointTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _make_checkpoint(self, sharded: bool = True) -> Path:
        model = self.root / "model"
        model.mkdir()
        (model / "config.json").write_text(json.dumps({"model_type": "tiny", "hidden_size": 4}))
        weights = {
            "layer.0.weight": np.arange(8, dtype=np.float32).reshape(2, 4),
            "layer.0.bias": np.array([0.1, 0.2], dtype=np.float32),
            "layer.1.weight": np.arange(6, dtype=np.float32).reshape(3, 2),
        }
        if sharded:
            shard1 = {"layer.0.weight": weights["layer.0.weight"], "layer.0.bias": weights["layer.0.bias"]}
            shard2 = {"layer.1.weight": weights["layer.1.weight"]}
            st_numpy.save_file(shard1, str(model / "model-00001-of-00002.safetensors"))
            st_numpy.save_file(shard2, str(model / "model-00002-of-00002.safetensors"))
            (model / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "layer.0.weight": "model-00001-of-00002.safetensors",
                            "layer.0.bias": "model-00001-of-00002.safetensors",
                            "layer.1.weight": "model-00002-of-00002.safetensors",
                        }
                    }
                )
            )
        else:
            st_numpy.save_file(weights, str(model / "model.safetensors"))
        return model

    def test_detect_checkpoint(self) -> None:
        model = self._make_checkpoint(sharded=True)
        self.assertTrue(is_hf_checkpoint_dir(model))
        self.assertFalse(is_hf_checkpoint_dir(self.root))

    def test_load_sharded_checkpoint(self) -> None:
        model = self._make_checkpoint(sharded=True)
        bundle = load_bundle(model)
        self.assertEqual(
            list(bundle.tensors.keys()),
            ["layer.0.weight", "layer.0.bias", "layer.1.weight"],
        )
        np.testing.assert_allclose(bundle.tensors["layer.0.weight"], np.arange(8, dtype=np.float32).reshape(2, 4))
        self.assertEqual(bundle.metadata["format"], "hf-checkpoint")
        self.assertEqual(bundle.metadata["hf_index"], "model.safetensors.index.json")
        self.assertEqual(bundle.metadata["hf_config"]["model_type"], "tiny")

    def test_load_single_checkpoint(self) -> None:
        model = self._make_checkpoint(sharded=False)
        bundle = load_bundle(model)
        self.assertEqual(len(bundle.tensors), 3)

    def test_missing_shard_rejected(self) -> None:
        model = self._make_checkpoint(sharded=True)
        (model / "model-00002-of-00002.safetensors").unlink()
        with self.assertRaises(WspError):
            load_bundle(model)

    def test_path_traversal_rejected(self) -> None:
        model = self._make_checkpoint(sharded=True)
        index = json.loads((model / "model.safetensors.index.json").read_text())
        index["weight_map"]["layer.1.weight"] = "../../outside.safetensors"
        (model / "model.safetensors.index.json").write_text(json.dumps(index))
        with self.assertRaises(WspError) as ctx:
            load_bundle(model)
        self.assertIn("escapes", str(ctx.exception))

    def test_fingerprint_stable(self) -> None:
        model = self._make_checkpoint(sharded=True)
        a = load_bundle(model)
        b = load_bundle(model)
        self.assertEqual(a.fingerprint(), b.fingerprint())