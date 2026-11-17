"""Tests for the /api/microscope endpoint in wsp serve."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(TOOLS))

from wsp.io import TensorBundle, save_bundle  # noqa: E402
from wsp.serve import create_server  # noqa: E402


class ServeMicroscopeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        save_bundle(
            TensorBundle(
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
            ),
            self.root / "tiny.npz",
        )
        self.server = create_server(roots=[self.root], port=0, output_root=self.root)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.port}"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.thread.join(timeout=5)
        self.temp.cleanup()

    def _post(self, path: str, payload: dict):
        data = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json", "X-CSRF-Token": self.server.csrf_token}
        request = urllib.request.Request(self.base + path, data=data, headers=headers, method="POST")
        with urllib.request.urlopen(request) as response:
            return response.status, json.loads(response.read())

    def test_microscope_endpoint(self) -> None:
        status, payload = self._post(
            "/api/microscope",
            {"root": 0, "path": "tiny.npz", "inputs": [[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]], "top_k": 2},
        )
        self.assertEqual(status, 200)
        self.assertEqual(payload["adapter"], "numpy-mlp")
        self.assertEqual(payload["views"], 2)
        self.assertTrue(payload["url"].startswith("/files?path=labs/microscope_"))
        file_path = Path(payload["path"])
        self.assertTrue(file_path.is_file())
        html = file_path.read_text(encoding="utf-8")
        self.assertIn("Content-Security-Policy", html)
        self.assertIn("Behavior", html)
        self.assertIn("wsp-data", html)

    def test_microscope_compare_endpoint(self) -> None:
        status, payload = self._post(
            "/api/microscope",
            {
                "root": 0,
                "path": "tiny.npz",
                "inputs": [[1.0, 2.0, 3.0]],
                "compare": {"root": 0, "path": "tiny.npz"},
                "top_k": 2,
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(payload["views"], 2)
        html = Path(payload["path"]).read_text(encoding="utf-8")
        self.assertIn("A/B comparison", html)

    def test_compare_stream_endpoint(self) -> None:
        data = json.dumps(
            {
                "base": {"root": 0, "path": "tiny.npz"},
                "edited": {"root": 0, "path": "tiny.npz"},
                "input": [1.0, 2.0, 3.0],
                "max_passes": 1,
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json", "X-CSRF-Token": self.server.csrf_token}
        request = urllib.request.Request(
            self.base + "/api/compare/stream", data=data, headers=headers, method="POST"
        )
        with urllib.request.urlopen(request) as response:
            self.assertEqual(response.status, 200)
            body = response.read().decode("utf-8")
        self.assertIn("event: start", body)
        self.assertIn("event: base", body)
        self.assertIn("event: edited", body)
        self.assertIn("event: delta", body)
        self.assertIn("event: done", body)

    def test_tutorial_labs_endpoint(self) -> None:
        status, payload = self._post(
            "/api/tutorial/labs",
            {"root": 0, "path": "tiny.npz", "input": [1.0, 2.0, 3.0]},
        )
        self.assertEqual(status, 200)
        self.assertIn("/files?path=labs/tutorial_explore_", payload["explore"])
        self.assertIn("/files?path=labs/tutorial_microscope_", payload["microscope"])
        for key in ("explore", "microscope"):
            name = payload[key].split("path=")[1]
            self.assertTrue((self.root / name).is_file())

    def test_microscope_requires_inputs(self) -> None:
        import urllib.error

        with self.assertRaises(urllib.error.HTTPError):
            self._post("/api/microscope", {"root": 0, "path": "tiny.npz"})


if __name__ == "__main__":
    unittest.main()
