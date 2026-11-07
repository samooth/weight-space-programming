"""Tests for the WSP tools. Run from ``tools/`` with:

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / "llm"))

from wsp.cli import main
from wsp.diff import diff_bundles
from wsp.edit import graft, merge, project_out, prune, rank1, scale
from wsp.errors import WspError
from wsp.explore import build_explore_data, build_explore_html, write_explore
from wsp.io import TensorBundle, load_bundle, save_bundle
from wsp.render import render_bundle
from wsp.report import write_report
from wsp.stats import bundle_stats
from wsp.util import parse_indices
import wsp_tools
from wsp import __version__ as wsp_version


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


def embedded_payload(page: str) -> dict:
    match = re.search(
        r'<script id="wsp-data" type="application/json">(.*?)</script>',
        page,
        re.DOTALL,
    )
    if match is None:
        raise AssertionError("embedded explore payload not found")
    return json.loads(match.group(1))


class BundleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.dir = Path(self.temp.name)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_npz_roundtrip_and_fingerprint(self) -> None:
        bundle = tiny_bundle()
        path = self.dir / "tiny.npz"
        save_bundle(bundle, path)
        loaded = load_bundle(path)
        self.assertEqual(loaded.names(), bundle.names())
        self.assertEqual(loaded.total_parameters, 26)
        self.assertEqual(loaded.fingerprint(), bundle.fingerprint())
        self.assertEqual(loaded.tensors["layer1.weight"].dtype, np.float32)
        self.assertEqual(loaded.metadata["name"], "tiny")

    def test_json_roundtrip_and_metadata(self) -> None:
        bundle = tiny_bundle()
        path = self.dir / "tiny.json"
        save_bundle(bundle, path)
        raw = json.loads(path.read_text())
        self.assertIn("tensors", raw)
        loaded = load_bundle(path)
        self.assertEqual(loaded.metadata["name"], "tiny")
        self.assertEqual(loaded.fingerprint(), bundle.fingerprint())

    def test_directory_roundtrip_preserves_names_and_order(self) -> None:
        bundle = TensorBundle(
            {
                "block/weight": np.arange(6, dtype=np.float32).reshape(2, 3),
                "bias": np.array([1.0, 2.0], dtype=np.float32),
            },
            metadata={"name": "directory"},
        )
        path = self.dir / "bundle_dir"
        save_bundle(bundle, path)
        loaded = load_bundle(path)
        self.assertEqual(loaded.names(), ["block/weight", "bias"])
        self.assertEqual(loaded.metadata["name"], "directory")
        self.assertEqual(loaded.fingerprint(), bundle.fingerprint())

    def test_missing_tensor_error(self) -> None:
        with self.assertRaises(WspError):
            tiny_bundle().get("not.a.tensor")

    def test_fingerprint_changes_with_values(self) -> None:
        base = tiny_bundle()
        edited = tiny_bundle()
        edited.tensors["layer1.weight"] = edited.tensors["layer1.weight"].copy()
        edited.tensors["layer1.weight"][0, 0] += 1.0
        self.assertNotEqual(base.fingerprint(), edited.fingerprint())

    def test_stats(self) -> None:
        stats, summary = bundle_stats(tiny_bundle(), top_k=4)
        self.assertEqual(summary["tensor_count"], 4)
        self.assertEqual(summary["total_parameters"], 26)
        by_name = {item.name: item for item in stats}
        self.assertEqual(by_name["layer1.weight"].shape, (4, 3))
        self.assertAlmostEqual(by_name["layer1.weight"].top_singular_values[0], 1.265, places=3)
        self.assertEqual(by_name["layer1.bias"].nonzero, 3)

    def test_diff(self) -> None:
        base = tiny_bundle()
        edited = tiny_bundle()
        edited.tensors["layer1.weight"] = edited.tensors["layer1.weight"].copy()
        edited.tensors["layer1.weight"][0, 1] = -0.1
        report = diff_bundles(base, edited)
        self.assertEqual(report.summary["changed_params"], 1)
        self.assertEqual(report.summary["changed_tensors"], 1)
        self.assertAlmostEqual(report.tensors[0].max_abs_delta, 0.3, places=6)
        self.assertEqual(report.tensors[0].delta_rank, 1)

    def test_diff_shape_mismatch(self) -> None:
        base = tiny_bundle()
        edited = tiny_bundle()
        edited.tensors["layer1.weight"] = np.zeros((4, 4), dtype=np.float32)
        report = diff_bundles(base, edited)
        tensor = next(item for item in report.tensors if item.name == "layer1.weight")
        self.assertEqual(tensor.status, "shape_mismatch")
        self.assertEqual(tensor.changed_params, 12)

    def test_render_modes(self) -> None:
        bundle = tiny_bundle()
        for mode in ("full", "cards", "summary", "topk", "sparse", "auto"):
            rendered = render_bundle(bundle, mode=mode, budget=4000, top_k=4)
            self.assertTrue(rendered.text)
            self.assertEqual(rendered.total_tensors, 4)
            self.assertFalse(rendered.truncated, mode)
        rendered = render_bundle(bundle, mode="summary", budget=20)
        self.assertTrue(rendered.truncated)

    def test_html_report(self) -> None:
        path = write_report(tiny_bundle(), self.dir / "report.html", title="Test report")
        text = path.read_text()
        self.assertIn("<!doctype html>", text)
        self.assertIn("layer1.weight", text)
        self.assertIn("Test report", text)


class ExploreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.dir = Path(self.temp.name)
        self.path = self.dir / "tiny.json"
        save_bundle(tiny_bundle(), self.path)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_payload_structure(self) -> None:
        data = build_explore_data(tiny_bundle(), title="Explore demo", top_k=3)
        self.assertEqual(data["meta"]["title"], "Explore demo")
        self.assertEqual(data["meta"]["tensor_count"], 4)
        self.assertEqual(data["meta"]["total_parameters"], 26)
        self.assertEqual(data["tensor_order"], tiny_bundle().names())
        self.assertIsNone(data["compare"])
        tensor = data["tensors"]["layer1.weight"]
        self.assertEqual(tensor["shape"], [4, 3])
        self.assertEqual(len(tensor["matrix"]["values"]), 12)
        self.assertEqual(tensor["matrix"]["source_ndim"], 2)
        self.assertEqual(len(tensor["matrix"]["row_norms"]), 4)
        self.assertEqual(len(tensor["matrix"]["col_norms"]), 3)
        self.assertEqual(len(tensor["histogram"]["counts"]), 12)
        self.assertEqual(len(tensor["histogram"]["edges"]), 13)
        self.assertTrue(tensor["spectrum"])
        self.assertIn("layer1.weight", tensor["llm"]["text"])
        self.assertFalse(tensor["llm"]["truncated"])
        self.assertIn("summary", data["llm"])
        self.assertEqual(data["manifest"]["fingerprint"], data["meta"]["fingerprint"])
        json.dumps(data, allow_nan=False)

    def test_html_is_self_contained(self) -> None:
        text = build_explore_html(tiny_bundle(), title="Demo <WSP>")
        self.assertIn("<!doctype html>", text)
        self.assertIn("Content-Security-Policy", text)
        self.assertIn("default-src 'none'", text)
        self.assertNotIn("__WSP_TITLE__", text)
        self.assertNotIn("__WSP_DATA__", text)
        self.assertIn("Demo &lt;WSP&gt;", text)
        payload = embedded_payload(text)
        self.assertEqual(payload["meta"]["title"], "Demo <WSP>")
        self.assertEqual(payload["meta"]["tool_version"], wsp_version)
        self.assertIn("layer1.weight", payload["tensors"])
        self.assertIn('id="weight-canvas"', text)

    def test_compare_payload(self) -> None:
        edited = tiny_bundle()
        edited.tensors["layer1.weight"] = edited.tensors["layer1.weight"].copy()
        edited.tensors["layer1.weight"][0, 1] = -0.1
        data = build_explore_data(tiny_bundle(), compare=edited, top_k=4)
        compare = data["compare"]
        self.assertIsNotNone(compare)
        self.assertEqual(compare["fingerprint"], edited.fingerprint())
        self.assertEqual(compare["summary"]["changed_params"], 1)
        item = compare["tensors"]["layer1.weight"]
        self.assertEqual(item["status"], "changed")
        self.assertEqual(item["changed_params"], 1)
        self.assertAlmostEqual(item["values"][1], -0.1, places=6)
        self.assertGreater(item["delta_clip"], 0.0)
        self.assertLessEqual(item["delta_clip"], 0.3 + 1e-6)
        self.assertAlmostEqual(item["delta_spectrum"][0], 0.3, places=5)
        self.assertEqual(compare["diff_tensors"]["layer1.weight"]["delta_rank"], 1)
        self.assertTrue(item["delta_histogram"]["counts"])
        self.assertNotEqual(data["meta"]["fingerprint"], compare["fingerprint"])
        json.dumps(data, allow_nan=False)

    def test_compare_shape_mismatch_is_marked(self) -> None:
        edited = tiny_bundle()
        edited.tensors["layer1.weight"] = np.zeros((4, 4), dtype=np.float32)
        data = build_explore_data(tiny_bundle(), compare=edited)
        item = data["compare"]["tensors"]["layer1.weight"]
        self.assertEqual(item["status"], "shape_mismatch")
        self.assertIsNone(item["values"])

    def test_element_cap_counts_compare_bundle(self) -> None:
        with self.assertRaises(WspError):
            build_explore_data(tiny_bundle(), max_elements=10)
        with self.assertRaises(WspError):
            build_explore_data(tiny_bundle(), compare=tiny_bundle(), max_elements=30)
        build_explore_data(tiny_bundle(), compare=tiny_bundle(), max_elements=52)

    def test_parameter_validation(self) -> None:
        for kwargs in (
            {"top_k": 0},
            {"histogram_bins": 0},
            {"max_elements": 0},
        ):
            with self.assertRaises(WspError):
                build_explore_data(tiny_bundle(), **kwargs)

    def test_nonfinite_and_flattened_tensors(self) -> None:
        bundle = TensorBundle(
            {
                "block": np.array(
                    [[[1.0, -2.0], [np.inf, 0.0]], [[np.nan, 3.0], [4.0, -5.0]]],
                    dtype=np.float32,
                ),
                "bias": np.array([0.5, -0.5, 0.0], dtype=np.float32),
            },
            metadata={"name": "mixed"},
        )
        data = build_explore_data(bundle)
        block = data["tensors"]["block"]
        self.assertEqual(block["matrix"]["source_ndim"], 3)
        self.assertEqual(block["matrix"]["source_shape"], [2, 2, 2])
        self.assertIn(None, block["matrix"]["values"])
        self.assertEqual(block["histogram"]["finite"], 6)
        self.assertEqual(block["histogram"]["total"], 8)
        self.assertIn("flattened preview", block["matrix"]["note"])
        self.assertEqual(data["tensors"]["bias"]["matrix"]["rows"], 1)
        json.dumps(data, allow_nan=False)

    def test_embedded_json_rejects_script_breakout(self) -> None:
        name = "x</script><script>alert(1)</script>"
        bundle = TensorBundle({name: np.array([1.0, 2.0], dtype=np.float32)})
        text = build_explore_html(bundle, title="</title><script>alert(1)</script>")
        self.assertNotIn("x</script>", text)
        self.assertNotIn("</title><script>", text)
        payload = embedded_payload(text)
        self.assertIn(name, payload["tensors"])

    def test_write_explore(self) -> None:
        path = write_explore(tiny_bundle(), self.dir / "nested" / "explore.html")
        self.assertTrue(path.exists())
        self.assertTrue(path.read_text(encoding="utf-8").startswith("<!doctype html>"))

    def test_cli_explore(self) -> None:
        out = self.dir / "cli.html"
        with contextlib.redirect_stdout(io.StringIO()):
            code = main(["explore", str(self.path), "--out", str(out), "--title", "CLI test"])
        self.assertEqual(code, 0)
        self.assertTrue(out.exists())
        self.assertEqual(
            embedded_payload(out.read_text(encoding="utf-8"))["meta"]["title"], "CLI test"
        )

        compared = self.dir / "cli_compare.html"
        edited_path = self.dir / "edited.json"
        edited = tiny_bundle()
        edited.tensors["layer1.weight"][0, 1] = -0.1
        save_bundle(edited, edited_path)
        with contextlib.redirect_stdout(io.StringIO()):
            code = main(
                [
                    "explore",
                    str(self.path),
                    "--compare",
                    str(edited_path),
                    "--out",
                    str(compared),
                    "--top-k",
                    "4",
                ]
            )
        self.assertEqual(code, 0)
        self.assertIsNotNone(
            embedded_payload(compared.read_text(encoding="utf-8"))["compare"]
        )


class EditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bundle = tiny_bundle()

    def test_project_out_output_axis(self) -> None:
        direction = np.array([1.0, 0.0, 0.0, 0.0])
        result = project_out(self.bundle, "layer1.weight", direction, axis="output")
        self.assertTrue(np.allclose(result.bundle.tensors["layer1.weight"][0], 0.0))
        self.assertTrue(np.allclose(result.bundle.tensors["layer1.weight"][1], [-0.2, 0.9, -0.3]))
        self.assertEqual(result.manifest["changed_tensors"][0]["changed_params"], 3)
        self.assertEqual(result.manifest["verification"]["status"], "not_run")

    def test_project_out_input_axis(self) -> None:
        direction = np.array([1.0, 0.0, 0.0])
        result = project_out(self.bundle, "layer1.weight", direction, axis="input")
        self.assertTrue(np.allclose(result.bundle.tensors["layer1.weight"][:, 0], 0.0))

    def test_scale_rows(self) -> None:
        result = scale(self.bundle, "layer1.weight", factor=0.0, indices=[0])
        self.assertTrue(np.allclose(result.bundle.tensors["layer1.weight"][0], 0.0))
        self.assertEqual(result.manifest["total_changed_params"], 3)

    def test_scale_negative_index(self) -> None:
        result = scale(self.bundle, "layer1.weight", factor=0.0, indices=[-1])
        self.assertTrue(np.allclose(result.bundle.tensors["layer1.weight"][-1], 0.0))

    def test_scale_columns(self) -> None:
        result = scale(self.bundle, "layer1.weight", factor=2.0, indices=[0], axis="cols")
        self.assertAlmostEqual(float(result.bundle.tensors["layer1.weight"][0, 0]), 1.6, places=6)
        self.assertAlmostEqual(float(result.bundle.tensors["layer1.weight"][1, 0]), -0.4, places=6)

    def test_rank1(self) -> None:
        u = np.zeros(4)
        v = np.zeros(3)
        u[1] = 1.0
        v[2] = 1.0
        result = rank1(self.bundle, "layer1.weight", u, v, strength=0.5)
        self.assertAlmostEqual(float(result.bundle.tensors["layer1.weight"][1, 2]), -0.3 + 0.5, places=6)
        self.assertEqual(result.manifest["total_changed_params"], 1)

    def test_prune(self) -> None:
        result = prune(self.bundle, "layer1.weight", fraction=0.5)
        values = result.bundle.tensors["layer1.weight"]
        self.assertGreaterEqual(int(np.count_nonzero(values == 0)), 6)
        self.assertGreater(result.manifest["total_changed_params"], 0)

    def test_integer_edit_notes_truncation(self) -> None:
        bundle = TensorBundle({"w": np.array([[2, 2], [2, 2]], dtype=np.int64)})
        result = scale(bundle, "w", factor=0.5)
        self.assertTrue(np.all(result.bundle.tensors["w"] == 1))
        self.assertTrue(any("truncated" in note for note in result.manifest["notes"]))

    def test_merge(self) -> None:
        other = tiny_bundle()
        other.tensors["layer1.weight"] = other.tensors["layer1.weight"] + 1.0
        result = merge(self.bundle, other, alpha=0.5)
        expected = self.bundle.tensors["layer1.weight"][0, 0] + 0.5
        self.assertAlmostEqual(float(result.bundle.tensors["layer1.weight"][0, 0]), float(expected), places=6)
        self.assertEqual(result.manifest["operator"], "merge")

    def test_graft_and_add_tensor(self) -> None:
        donor = tiny_bundle()
        donor.tensors["extra.weight"] = np.ones((2, 2), dtype=np.float32)
        result = graft(self.bundle, donor, ["layer2.bias", "extra.weight"])
        self.assertTrue(np.allclose(result.bundle.tensors["layer2.bias"], donor.tensors["layer2.bias"]))
        self.assertIn("extra.weight", result.bundle.names())
        self.assertIn("extra.weight: added from donor", result.manifest["notes"])

    def test_shape_mismatch_rejected(self) -> None:
        other = tiny_bundle()
        other.tensors["layer1.weight"] = np.zeros((4, 4), dtype=np.float32)
        with self.assertRaises(WspError):
            merge(self.bundle, other)

    def test_parse_indices(self) -> None:
        self.assertEqual(parse_indices("1,3,5-7", 10), [1, 3, 5, 6, 7])
        self.assertEqual(parse_indices("-1", 4), [3])
        self.assertEqual(parse_indices(None, 3), [0, 1, 2])
        with self.assertRaises(WspError):
            parse_indices("99", 4)


class LlmAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.dir = Path(self.temp.name)
        self.path = self.dir / "tiny.json"
        save_bundle(tiny_bundle(), self.path)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_schemas_are_valid_json(self) -> None:
        schemas = json.loads((TOOLS / "llm" / "tool_schemas.json").read_text())
        names = {item["function"]["name"] for item in schemas}
        self.assertEqual(names, set(wsp_tools.TOOL_FUNCTIONS))
        self.assertEqual(len(schemas), 9)

    def test_dispatch(self) -> None:
        listing = wsp_tools.run_tool("list_tensors", {"path": str(self.path)})
        self.assertEqual(listing["total_parameters"], 26)

        rendered = wsp_tools.run_tool(
            "render_weights", {"path": str(self.path), "mode": "summary", "budget": 500}
        )
        self.assertIn("layer1.weight", rendered["text"])

        fingerprint = wsp_tools.run_tool("fingerprint_model", {"path": str(self.path)})
        self.assertTrue(fingerprint["fingerprint"].startswith("sha256:"))

    def test_apply_edit_writes_manifest(self) -> None:
        out = self.dir / "edited.npz"
        result = wsp_tools.run_tool(
            "apply_edit",
            {
                "path": str(self.path),
                "op": "scale",
                "tensor": "layer1.weight",
                "indices": [0],
                "factor": 0.5,
                "out": str(out),
            },
        )
        self.assertTrue(out.exists())
        self.assertTrue(Path(result["manifest_path"]).exists())
        self.assertEqual(result["manifest"]["operator"], "scale")

    def test_unknown_tool(self) -> None:
        with self.assertRaises(WspError):
            wsp_tools.run_tool("not_a_tool", {})

    def test_bad_arguments(self) -> None:
        with self.assertRaises(WspError):
            wsp_tools.run_tool("list_tensors", {"wrong": "x"})


if __name__ == "__main__":
    unittest.main()
