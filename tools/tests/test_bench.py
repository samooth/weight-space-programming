"""Tests for the WSP-Bench runner."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))

from wsp.bench import builtin_tasks, parse_tasks, run_suite  # noqa: E402
from wsp.cli import main  # noqa: E402
from wsp.errors import WspError  # noqa: E402


class BenchTests(unittest.TestCase):
    def test_builtin_suite_passes(self) -> None:
        report = run_suite(builtin_tasks())
        self.assertEqual(report["summary"]["tasks"], 4)
        self.assertEqual(report["summary"]["passed"], 4)
        self.assertEqual(report["summary"]["score"], 1.0)

    def test_parse_tasks_and_hidden(self) -> None:
        raw = {
            "tasks": [
                {
                    "id": "hidden-check",
                    "kind": "diff",
                    "base": "base.npz",
                    "twin": "twin.npz",
                    "hidden": True,
                    "checks": [{"name": "changed_params", "expected": 1, "hidden": True}],
                }
            ]
        }
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "suite.json").write_text(json.dumps(raw))
            tasks = parse_tasks(raw, root=root)
            self.assertEqual(len(tasks), 1)
            self.assertTrue(tasks[0].hidden)
            report = run_suite(tasks)
            check = report["trials"][0]["checks"][0]
            self.assertTrue(check["hidden"])
            self.assertNotIn("expected", check)
            report2 = run_suite(tasks, reveal_hidden=True)
            self.assertIn("expected", report2["trials"][0]["checks"][0])

    def test_parse_tasks_rejects_invalid(self) -> None:
        with self.assertRaises(WspError):
            parse_tasks({"tasks": []})
        with self.assertRaises(WspError):
            parse_tasks({"tasks": [{"id": "bad", "kind": "nope", "base": "x"}]})

    def test_cli_builtin(self) -> None:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = main(["bench", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(buffer.getvalue())
        self.assertEqual(payload["summary"]["passed"], 4)

    def test_cli_custom_suite(self) -> None:
        from wsp.io import load_bundle, save_bundle
        import numpy as np

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = root / "base.npz"
            twin = root / "twin.npz"
            from wsp.io import TensorBundle

            bundle = {"w": np.array([1.0, 2.0], dtype=np.float32)}
            save_bundle(TensorBundle(bundle), base)
            twin_bundle = {"w": np.array([1.0, 5.0], dtype=np.float32)}
            save_bundle(TensorBundle(twin_bundle), twin)
            suite = {
                "tasks": [
                    {
                        "id": "custom",
                        "kind": "diff",
                        "base": "base.npz",
                        "twin": "twin.npz",
                        "checks": [{"name": "changed_params", "expected": 1}],
                    }
                ]
            }
            spec = root / "suite.json"
            spec.write_text(json.dumps(suite))
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                code = main(["bench", "--tasks", str(spec), "--json"])
            self.assertEqual(code, 0)
            payload = json.loads(buffer.getvalue())
            self.assertEqual(payload["summary"]["passed"], 1)


if __name__ == "__main__":
    unittest.main()