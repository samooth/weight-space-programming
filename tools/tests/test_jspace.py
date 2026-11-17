"""Tests for Jacobian-space analysis (H7-H9)."""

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
from wsp.io import TensorBundle  # noqa: E402
from wsp.jspace import jacobian_dot, suggest_directions  # noqa: E402
from wsp.microscope import view_from_probe  # noqa: E402
from wsp.probe import probe_bundle  # noqa: E402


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


class JacobianTests(unittest.TestCase):
    def test_jacobian_matches_finite_differences(self) -> None:
        bundle = tiny_bundle()
        x = np.array([1.0, 0.0, -1.0])
        result = probe_bundle(bundle, x, capture=["behavior", "jacobian"], use_cache=False)
        payload = result.jacobian
        jac = np.asarray(payload["values"]).reshape(payload["shape"])
        eps = 1e-4
        approx = np.zeros_like(jac)
        for index in range(len(x)):
            plus = x.copy(); plus[index] += eps
            minus = x.copy(); minus[index] -= eps
            lp = np.asarray(probe_bundle(bundle, plus, capture=["behavior"], use_cache=False).logits)
            lm = np.asarray(probe_bundle(bundle, minus, capture=["behavior"], use_cache=False).logits)
            approx[:, index] = (lp - lm) / (2 * eps)
        np.testing.assert_allclose(jac, approx, rtol=1e-5, atol=1e-6)

    def test_jacobian_payload(self) -> None:
        result = probe_bundle(
            tiny_bundle(), [1.0, 2.0, 3.0], capture=["behavior", "jacobian"],
            top_k=2, use_cache=False, max_passes=2,
        )
        self.assertEqual(result.jacobian["shape"], [2, 3])
        self.assertGreater(result.jacobian["norm_fro"], 0)
        self.assertGreater(len(result.jacobian["singular_values"]), 0)
        self.assertEqual(len(result.jacobians), 2)
        self.assertEqual(result.budget_used["passes"], 2)
        self.assertIn("jacobian", result.to_dict())

    def test_budget_rejects_jacobian(self) -> None:
        with self.assertRaises(WspError):
            probe_bundle(
                tiny_bundle(), [1.0, 2.0, 3.0], capture=["behavior", "jacobian"],
                use_cache=False, max_passes=1,
            )

    def test_microscope_view_includes_jacobian(self) -> None:
        result = probe_bundle(
            tiny_bundle(), [1.0, 2.0, 3.0], capture=["behavior", "jacobian"], use_cache=False
        )
        view = view_from_probe(result, index=0, input_kind="vector", input_values=result.input, captures=["behavior", "jacobian"])
        self.assertIn("jacobian", view["result"])
        self.assertIn("jacobians", view["result"])
        plain = view_from_probe(result, index=0, input_kind="vector", input_values=result.input, captures=["behavior"])
        self.assertNotIn("jacobian", plain["result"])

    def test_suggest_directions(self) -> None:
        result = probe_bundle(
            tiny_bundle(), [1.0, 2.0, 3.0], capture=["jacobian"], use_cache=False
        ).to_dict()
        report = suggest_directions(result, top_k=2)
        self.assertEqual(len(report["directions"]), 2)
        self.assertGreaterEqual(report["directions"][0]["singular_value"], report["directions"][1]["singular_value"])
        self.assertEqual(len(report["directions"][0]["direction"]), 3)

    def test_jacobian_dot(self) -> None:
        result = probe_bundle(
            tiny_bundle(), [1.0, 2.0, 3.0], capture=["jacobian"], use_cache=False
        ).to_dict()
        report = jacobian_dot(result, [0.1, 0.0, 0.0])
        jac = np.asarray(result["jacobian"]["values"]).reshape(result["jacobian"]["shape"])
        np.testing.assert_allclose(report["predicted_logit_delta"], jac @ np.array([0.1, 0.0, 0.0]))
        with self.assertRaises(WspError):
            jacobian_dot(result, [1.0])

    def test_cli_jspace(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            from wsp.io import save_bundle

            path = Path(td) / "tiny.npz"
            save_bundle(tiny_bundle(), path)
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                code = main(["jspace", str(path), "--input", "1,2,3", "--suggest", "2", "--json"])
            self.assertEqual(code, 0)
            payload = json.loads(buffer.getvalue())
            self.assertEqual(len(payload["directions"]), 2)


if __name__ == "__main__":
    unittest.main()
