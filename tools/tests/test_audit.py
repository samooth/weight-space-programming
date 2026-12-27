"""Tests for the audit command and helpers."""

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

from wsp.audit import audit_bundle, format_audit_text  # noqa: E402
from wsp.cli import main  # noqa: E402
from wsp.errors import WspError  # noqa: E402
from wsp.io import TensorBundle, load_bundle, save_bundle  # noqa: E402


def tiny_bundle() -> TensorBundle:
    return TensorBundle(
        {
            "w": np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
        },
        metadata={"name": "tiny"},
    )


class AuditUnitTests(unittest.TestCase):
    def test_pass_without_manifest(self) -> None:
        bundle = tiny_bundle()
        report = audit_bundle(bundle, max_parameters=10, max_bytes=1000)
        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["issues"], [])
        self.assertTrue(any(c["name"] == "budget_parameters" and c["passed"] for c in report["checks"]))

    def test_budget_failure(self) -> None:
        bundle = tiny_bundle()
        report = audit_bundle(bundle, max_parameters=1)
        self.assertEqual(report["status"], "fail")
        self.assertTrue(any("budget" in issue for issue in report["issues"]))

    def test_manifest_verification_pass(self) -> None:
        bundle = tiny_bundle()
        report = audit_bundle(bundle, manifest=bundle.manifest())
        self.assertEqual(report["status"], "pass")

    def test_manifest_verification_fail(self) -> None:
        bundle = tiny_bundle()
        manifest = bundle.manifest()
        manifest["fingerprint"] = "sha256:deadbeef"
        report = audit_bundle(bundle, manifest=manifest)
        self.assertEqual(report["status"], "fail")
        self.assertTrue(any("fingerprint mismatch" in issue for issue in report["issues"]))

    def test_non_finite_detected(self) -> None:
        bundle = TensorBundle({"w": np.array([1.0, np.nan], dtype=np.float32)})
        report = audit_bundle(bundle, require_finite=True)
        self.assertEqual(report["status"], "fail")
        self.assertTrue(any("non-finite" in issue for issue in report["issues"]))

    def test_format_text(self) -> None:
        bundle = tiny_bundle()
        report = audit_bundle(bundle)
        text = format_audit_text(report)
        self.assertIn("audit: pass", text)


class AuditCliTests(unittest.TestCase):
    def test_cli_pass(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            bundle_path = td_path / "tiny.npz"
            save_bundle(tiny_bundle(), bundle_path)
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                code = main(["audit", str(bundle_path), "--max-parameters", "10", "--json"])
            self.assertEqual(code, 0)
            payload = json.loads(buffer.getvalue())
            self.assertEqual(payload["status"], "pass")

    def test_cli_fail_budget(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            bundle_path = td_path / "tiny.npz"
            save_bundle(tiny_bundle(), bundle_path)
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                code = main(["audit", str(bundle_path), "--max-parameters", "1"])
            self.assertEqual(code, 1)
            self.assertIn("fail", buffer.getvalue().lower())

    def test_cli_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            bundle_path = td_path / "tiny.npz"
            save_bundle(tiny_bundle(), bundle_path)
            manifest_path = td_path / "m.json"
            import json as _json
            from wsp.io import load_bundle

            manifest_path.write_text(_json.dumps(load_bundle(bundle_path).manifest()))
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                code = main(
                    [
                        "audit",
                        str(bundle_path),
                        "--manifest",
                        str(manifest_path),
                        "--json",
                    ]
                )
            self.assertEqual(code, 0)


class AuditAgainstTests(unittest.TestCase):
    def test_tensor_hashes(self) -> None:
        from wsp.audit import tensor_hashes

        hashes = tensor_hashes(tiny_bundle())
        self.assertEqual(len(hashes), 1)
        self.assertTrue(hashes["w"]["sha256"].startswith("sha256:"))
        self.assertTrue(hashes["w"]["sha256_bytes"].startswith("sha256:"))

    def test_against_pass_and_modified(self) -> None:
        from wsp.audit import audit_against, tensor_hashes

        bundle = tiny_bundle()
        hashes = tensor_hashes(bundle)
        manifest = {"tensors": [{"name": "w", "sha256_bytes": hashes["w"]["sha256_bytes"]}]}
        report = audit_against(bundle, manifest)
        self.assertEqual(report["status"], "pass")
        manifest["tensors"][0]["sha256_bytes"] = "sha256:0000"
        report = audit_against(bundle, manifest)
        self.assertEqual(report["status"], "fail")
        self.assertEqual(report["summary"]["modified"], 1)

    def test_against_added_removed(self) -> None:
        from wsp.audit import audit_against, tensor_hashes

        bundle = tiny_bundle()
        hashes = tensor_hashes(bundle)
        manifest = {"tensors": [{"name": "missing", "sha256_bytes": "sha256:x"}]}
        report = audit_against(bundle, manifest)
        self.assertEqual(report["status"], "fail")
        self.assertIn("missing", report["removed"])
        self.assertIn("w", report["added"])

    def test_cli_against(self) -> None:
        import json as _json

        from wsp.audit import tensor_hashes

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bundle_path = root / "tiny.npz"
            save_bundle(tiny_bundle(), bundle_path)
            hashes = tensor_hashes(load_bundle(bundle_path))
            against = root / "published.json"
            against.write_text(
                _json.dumps({"tensors": [{"name": "w", "sha256_bytes": hashes["w"]["sha256_bytes"]}]})
            )
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                code = main(["audit", str(bundle_path), "--against", str(against), "--json"])
            self.assertEqual(code, 0)
            self.assertEqual(_json.loads(buffer.getvalue())["status"], "pass")

    def test_against_real_manifest_shapes(self) -> None:
        from wsp.audit import audit_against, tensor_hashes

        bundle = load_bundle(TOOLS / "examples" / "tiny_loop_mlp.json")
        hashes = tensor_hashes(bundle)
        # Dict keyed by tensor name (common published-manifest shape).
        dict_manifest = {
            "tensors": {name: {"sha256_bytes": item["sha256_bytes"]} for name, item in hashes.items()}
        }
        report = audit_against(bundle, dict_manifest)
        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["summary"]["modified"], 0)

        # Alias key "sha256" accepted; one modified entry should fail.
        list_manifest = {"tensors": [{"name": name, "sha256": item["sha256"]} for name, item in hashes.items()]}
        list_manifest["tensors"][0]["sha256"] = "sha256:" + "0" * 64
        report = audit_against(bundle, list_manifest)
        self.assertEqual(report["status"], "fail")
        self.assertEqual(report["summary"]["modified"], 1)


if __name__ == "__main__":
    unittest.main()