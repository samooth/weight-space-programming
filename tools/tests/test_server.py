"""Tests for the optional WSP workbench server. Run from ``tools/``."""

from __future__ import annotations

import json
import struct
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(TOOLS))

from wsp.io import save_bundle, TensorBundle  # noqa: E402
from wsp.serve import create_server  # noqa: E402


def _gguf_str(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def write_tiny_gguf(path: Path) -> None:
    tensors = [
        ("layer1.weight", (3, 4), 0, np.arange(12, dtype="<f4").tobytes()),
        ("layer1.bias", (4,), 0, np.arange(4, dtype="<f4").tobytes()),
    ]
    out = bytearray(b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors)) + struct.pack("<Q", 2))
    out += _gguf_str("general.alignment") + struct.pack("<I", 4) + struct.pack("<I", 32)
    out += _gguf_str("general.architecture") + struct.pack("<I", 8) + _gguf_str("tiny")
    offset = 0
    for name, dims, type_id, raw in tensors:
        out += _gguf_str(name) + struct.pack("<I", len(dims))
        for dim in dims:
            out += struct.pack("<Q", dim)
        out += struct.pack("<I", type_id) + struct.pack("<Q", offset)
        offset += len(raw)
    while len(out) % 32:
        out += b"\x00"
    for _, _, _, raw in tensors:
        out += raw
    path.write_bytes(out)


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


class ServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.dir = Path(self.temp.name)
        self.root = self.dir / "models"
        self.root.mkdir()
        save_bundle(tiny_bundle(), self.root / "base.json")
        edited = tiny_bundle()
        edited.tensors["layer1.weight"] = edited.tensors["layer1.weight"].copy()
        edited.tensors["layer1.weight"][0, 1] = -0.1
        save_bundle(edited, self.root / "edited.json")
        write_tiny_gguf(self.root / "model.gguf")
        self.output = self.dir / "out"
        self.output.mkdir()
        self.server = create_server(
            roots=[self.root],
            host="127.0.0.1",
            port=0,
            output_root=self.output,
        )
        self.port = self.server.port
        self.base = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.csrf = self._get("/api/csrf")["csrf_token"]

    def tearDown(self) -> None:
        self.server.shutdown()
        self.thread.join(timeout=5)
        self.temp.cleanup()

    def _get(self, path: str):
        with urllib.request.urlopen(self.base + path) as response:
            return json.loads(response.read())

    def _post(self, path: str, payload: dict, csrf: str | None = None, send_csrf: bool = True):
        data = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if send_csrf:
            headers["X-CSRF-Token"] = csrf or self.csrf
        req = urllib.request.Request(self.base + path, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def test_health_and_models(self) -> None:
        health = self._get("/api/health")
        self.assertEqual(health["status"], "ok")
        models = self._get("/api/models")["models"]
        self.assertEqual(len(models), 3)
        self.assertTrue(any(model["path"] == "model.gguf" for model in models))

    def test_manifest_and_tensor_slice(self) -> None:
        manifest = self._get("/api/model?root=0&path=base.json")["manifest"]
        self.assertEqual(manifest["tensor_count"], 4)
        sliced = self._get(
            "/api/tensor?root=0&path=base.json&name=layer1.weight&slice=0:2,1:3"
        )
        self.assertEqual(sliced["sliced_shape"], [2, 2])

    def test_path_traversal_rejected(self) -> None:
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._get("/api/model?root=0&path=../secret.json")
        self.assertEqual(ctx.exception.code, 400)

    def test_csrf_required(self) -> None:
        status, _ = self._post(
            "/api/diff",
            {"base": {"root": 0, "path": "base.json"}, "edited": {"root": 0, "path": "edited.json"}},
            send_csrf=False,
        )
        self.assertEqual(status, 400)

    def test_diff_render_preview_apply(self) -> None:
        status, diff = self._post(
            "/api/diff",
            {"base": {"root": 0, "path": "base.json"}, "edited": {"root": 0, "path": "edited.json"}, "top_k": 4},
            self.csrf,
        )
        self.assertEqual(status, 200)
        self.assertEqual(diff["report"]["summary"]["changed_params"], 1)

        status, rendered = self._post(
            "/api/render",
            {"root": 0, "path": "base.json", "mode": "summary", "budget": 1000},
            self.csrf,
        )
        self.assertEqual(status, 200)
        self.assertGreater(rendered["render"]["estimated_tokens"], 0)

        status, preview = self._post(
            "/api/edits/preview",
            {"root": 0, "path": "base.json", "op": "scale", "tensor": "layer1.weight", "indices": "0", "factor": 0.0},
            self.csrf,
        )
        self.assertEqual(status, 200)
        self.assertEqual(preview["diff"]["summary"]["changed_params"], 3)

        status, applied = self._post(
            "/api/edits/apply",
            {
                "root": 0,
                "path": "base.json",
                "op": "scale",
                "tensor": "layer1.weight",
                "indices": "0",
                "factor": 0.0,
                "out": "result.npz",
            },
            self.csrf,
        )
        self.assertEqual(status, 200)
        self.assertTrue(Path(applied["out"]).exists())
        self.assertTrue(Path(applied["manifest"]).exists())

    def test_probe(self) -> None:
        status, probed = self._post(
            "/api/probe",
            {
                "root": 0,
                "path": "base.json",
                "input": [1, 0, -1],
                "top_k": 2,
                "cache": False,
            },
            self.csrf,
        )
        self.assertEqual(status, 200)
        result = probed["result"]
        self.assertEqual(result["architecture"]["type"], "mlp")
        self.assertAlmostEqual(result["logits"][0], 0.45, places=5)
        self.assertAlmostEqual(result["logits"][1], -0.34, places=5)

        status, probed = self._post(
            "/api/probe",
            {
                "root": 0,
                "path": "base.json",
                "input": [1, 1, 1],
                "ablate": ["neuron:0:2"],
                "cache": False,
            },
            self.csrf,
        )
        self.assertEqual(status, 200)
        self.assertTrue(probed["result"]["ablations"])

        status, _ = self._post(
            "/api/probe",
            {"root": 0, "path": "base.json", "input": [1, 2], "cache": False},
            self.csrf,
        )
        self.assertEqual(status, 400)

    def test_explore_and_validate(self) -> None:
        status, explored = self._post(
            "/api/explore",
            {"root": 0, "path": "base.json", "compare": {"root": 0, "path": "edited.json"}, "title": "T"},
            self.csrf,
        )
        self.assertEqual(status, 200)
        self.assertIn("url", explored)
        with urllib.request.urlopen(self.base + explored["url"]) as response:
            html = response.read().decode("utf-8")
        self.assertIn("wsp-data", html)
        view = json.loads(html.split('<script id="wsp-data" type="application/json">')[1].split("</script>")[0])
        status, validated = self._post(
            "/api/validate",
            {"model": {"root": 0, "path": "base.json"}, "view": view, "expected_changed": 1},
            self.csrf,
        )
        self.assertEqual(status, 200)
        self.assertTrue(validated["fingerprint_ok"])
        self.assertTrue(validated["changed_ok"])

    def test_broadcast(self) -> None:
        status, result = self._post(
            "/api/broadcast",
            {"event": "ping", "data": {"x": 1}},
            self.csrf,
        )
        self.assertEqual(status, 200)
        self.assertIn("delivered", result)

    def test_gguf_summary(self) -> None:
        data = self._get("/api/gguf?root=0&path=model.gguf&limit=10")
        self.assertEqual(data["summary"]["format"], "gguf")
        self.assertEqual(data["summary"]["n_tensors"], 2)
        self.assertEqual(data["summary"]["n_shards"], 1)
        names = [tensor["name"] for tensor in data["tensors"]]
        self.assertEqual(names, ["layer1.weight", "layer1.bias"])
        self.assertEqual(data["tensors"][0]["shape"], [4, 3])
        self.assertEqual(data["tensors"][0]["gguf_dims"], [3, 4])

    def test_jspace_endpoint(self) -> None:
        status, result = self._post(
            "/api/jspace",
            {"root": 0, "path": "base.json", "input": [1, 0, -1], "suggest": 2, "max_passes": 7},
            self.csrf,
        )
        self.assertEqual(status, 200)
        self.assertEqual(result["jspace"]["tool"], "wsp-jspace")
        self.assertGreaterEqual(len(result["jspace"]["directions"]), 1)
        direction = result["jspace"]["directions"][0]
        self.assertIn("singular_value", direction)
        self.assertEqual(len(direction["direction"]), 3)
        self.assertLessEqual(result["budget_used"]["passes"], 7)
        self.assertGreater(result["budget_used"]["passes"], 0)

        status, dot = self._post(
            "/api/jspace",
            {"root": 0, "path": "base.json", "input": [1, 0, -1], "delta": [0.1, 0, 0], "max_passes": 7},
            self.csrf,
        )
        self.assertEqual(status, 200)
        self.assertIn("predicted_logit_delta", dot["jspace"])
        self.assertEqual(len(dot["jspace"]["predicted_logit_delta"]), 2)


if __name__ == "__main__":
    unittest.main()
