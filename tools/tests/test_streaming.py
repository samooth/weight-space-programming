"""Tests for streaming renders."""

from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))

from wsp.cli import main  # noqa: E402
from wsp.io import TensorBundle, save_bundle  # noqa: E402
from wsp.render import render_bundle, stream_bundle  # noqa: E402
from wsp.util import estimate_tokens  # noqa: E402


def big_bundle(count: int = 12) -> TensorBundle:
    return TensorBundle(
        {f"w{i}": np.arange(20, dtype=np.float32).reshape(4, 5) for i in range(count)},
        source="big",
    )


class StreamingTests(unittest.TestCase):
    def test_stream_yields_chunks(self) -> None:
        chunks = list(stream_bundle(big_bundle(), mode="topk", budget=300, top_k=2))
        self.assertGreater(len(chunks), 2)
        self.assertTrue(chunks[0].startswith("# WSP weight rendering"))
        text = "".join(chunks)
        self.assertIn("stream truncated", text)

    def test_stream_respects_budget(self) -> None:
        for budget in (100, 200, 500):
            text = "".join(stream_bundle(big_bundle(), mode="topk", budget=budget, top_k=2))
            self.assertLessEqual(estimate_tokens(text), budget + 40)

    def test_stream_full_omits_oversized(self) -> None:
        bundle = TensorBundle({"huge": np.zeros(1000, dtype=np.float32)})
        text = "".join(stream_bundle(bundle, mode="full", budget=100, full_max_elements=10))
        self.assertIn("omitted", text)

    def test_cli_stream_to_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bundle_path = root / "big.npz"
            save_bundle(big_bundle(), bundle_path)
            out = root / "render.txt"
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                code = main(
                    [
                        "render",
                        str(bundle_path),
                        "--mode",
                        "topk",
                        "--top-k",
                        "2",
                        "--budget",
                        "300",
                        "--stream",
                        "--out",
                        str(out),
                    ]
                )
            self.assertEqual(code, 0)
            self.assertTrue(out.is_file())
            self.assertIn("# WSP weight rendering", out.read_text(encoding="utf-8"))

    def test_stream_vs_render_content(self) -> None:
        bundle = big_bundle(3)
        streamed = "".join(stream_bundle(bundle, mode="summary", budget=1000))
        rendered = render_bundle(bundle, mode="summary", budget=1000)
        self.assertIn("w0", streamed)
        self.assertIn("w0", rendered.text)


if __name__ == "__main__":
    unittest.main()
