"""Tests for the microscope snapshot builder and CLI."""

from __future__ import annotations

import contextlib
import io
import json
import shutil
import subprocess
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
from wsp.microscope import (  # noqa: E402
    MAX_TOP_K,
    MAX_VIEWS,
    build_microscope_data,
    build_microscope_html,
    parse_capture,
    view_from_probe,
    write_microscope,
)
from wsp.probe import parse_input, probe_bundle  # noqa: E402

CHROMIUM = shutil.which("chromium") or shutil.which("chromium-browser") or shutil.which("google-chrome")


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


class MicroscopeUnitTests(unittest.TestCase):
    def test_view_from_probe_structure(self) -> None:
        bundle = tiny_bundle()
        result = probe_bundle(bundle, [1.0, 2.0, 3.0], top_k=2)
        view = view_from_probe(
            result,
            index=0,
            input_kind="vector",
            input_values=result.input,
            label="first",
            captures=["behavior"],
        )
        self.assertEqual(view["id"], "view-0")
        self.assertEqual(view["label"], "first")
        self.assertEqual(view["input"]["kind"], "vector")
        self.assertEqual(view["input"]["values"], [1.0, 2.0, 3.0])
        self.assertIn("behavior", view["result"])
        self.assertEqual(view["result"]["behavior"]["top_k"][0]["index"], result.behavior["predicted"])
        # capture filtering: logits omitted
        self.assertNotIn("logits", view["result"])
        self.assertNotIn("activations", view["result"])

    def test_capture_filtering_includes_opt_in_fields(self) -> None:
        bundle = tiny_bundle()
        result = probe_bundle(bundle, [1.0, 2.0, 3.0], top_k=2, capture=["activations", "logits", "behavior"])
        view = view_from_probe(
            result,
            index=1,
            input_kind="vector",
            input_values=result.input,
            captures=["activations", "logits", "behavior"],
        )
        self.assertIn("activations", view["result"])
        self.assertIn("logits", view["result"])
        self.assertIn("probabilities", view["result"])
        self.assertIn("behavior", view["result"])

    def test_view_from_probe_rejects_bad_index_and_kind(self) -> None:
        bundle = tiny_bundle()
        result = probe_bundle(bundle, [1.0, 2.0, 3.0], top_k=2)
        with self.assertRaises(WspError):
            view_from_probe(result, index=-1, input_kind="vector", input_values=result.input)
        with self.assertRaises(WspError):
            view_from_probe(result, index=0, input_kind="bogus", input_values=result.input)

    def test_parse_capture_validation(self) -> None:
        self.assertEqual(parse_capture(None, "numpy-mlp"), ["behavior"])
        self.assertEqual(parse_capture("behavior,logits", "numpy-mlp"), ["behavior", "logits"])
        with self.assertRaises(WspError):
            parse_capture("attention", "numpy-mlp")
        with self.assertRaises(WspError):
            parse_capture("nope", "hf")
        # empty string returns default, not error
        self.assertEqual(parse_capture("", "hf"), ["behavior"])

    def test_build_microscope_data_requires_views_and_valid_adapter(self) -> None:
        bundle = tiny_bundle()
        result = probe_bundle(bundle, [1.0, 2.0, 3.0], top_k=2)
        view = view_from_probe(result, index=0, input_kind="vector", input_values=result.input)
        with self.assertRaises(WspError):
            build_microscope_data(adapter="numpy-mlp", fingerprint=result.model_fingerprint, architecture=result.architecture, views=[])
        with self.assertRaises(WspError):
            build_microscope_data(adapter="bogus", fingerprint=result.model_fingerprint, architecture=result.architecture, views=[view])
        with self.assertRaises(WspError):
            build_microscope_data(adapter="numpy-mlp", fingerprint="", architecture=result.architecture, views=[view])
        with self.assertRaises(WspError):
            build_microscope_data(
                adapter="numpy-mlp",
                fingerprint=result.model_fingerprint,
                architecture=result.architecture,
                views=[view] * (MAX_VIEWS + 1),
            )

    def test_build_microscope_html_is_self_contained(self) -> None:
        bundle = tiny_bundle()
        result = probe_bundle(bundle, [1.0, 2.0, 3.0], top_k=2)
        view = view_from_probe(result, index=0, input_kind="vector", input_values=result.input)
        data = build_microscope_data(
            adapter="numpy-mlp",
            fingerprint=result.model_fingerprint,
            architecture=result.architecture,
            views=[view],
            title="Self Contained",
            captures=["behavior"],
        )
        html_text = build_microscope_html(data)
        self.assertIn("Content-Security-Policy", html_text)
        self.assertIn("default-src 'none'", html_text)
        self.assertIn("connect-src 'none'", html_text)
        self.assertNotIn("http://", html_text)
        self.assertNotIn("https://", html_text)
        self.assertNotIn("__WSP_DATA__", html_text)
        self.assertIn("application/json", html_text)
        self.assertIn("Self Contained", html_text)

    def test_script_breakout_safety(self) -> None:
        bundle = tiny_bundle()
        result = probe_bundle(bundle, [1.0, 2.0, 3.0], top_k=2)
        view = view_from_probe(result, index=0, input_kind="vector", input_values=result.input)
        malicious = "a</script><script>alert(1)</script>"
        data = build_microscope_data(
            adapter="numpy-mlp",
            fingerprint=result.model_fingerprint,
            architecture=result.architecture,
            views=[view],
            title="Breakout Test",
            notes=[malicious],
            captures=["behavior"],
        )
        html_text = build_microscope_html(data)
        # The raw breakout sequence must not appear inside the embedded JSON.
        data_json = html_text.split('<script id="wsp-data" type="application/json">')[1].split("</script>")[0]
        self.assertNotIn("</script>", data_json)
        # And the escaped form is present.
        self.assertIn("<\\/", data_json)
        # Round-trips back to the malicious string.
        parsed = json.loads(data_json)
        self.assertIn(malicious, parsed["notes"])

    def test_write_microscope_roundtrip(self) -> None:
        bundle = tiny_bundle()
        result = probe_bundle(bundle, [1.0, 2.0, 3.0], top_k=2)
        view = view_from_probe(result, index=0, input_kind="vector", input_values=result.input)
        data = build_microscope_data(
            adapter="numpy-mlp",
            fingerprint=result.model_fingerprint,
            architecture=result.architecture,
            views=[view],
            captures=["behavior"],
        )
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "nested" / "page.html"
            returned = write_microscope(data, out)
            self.assertEqual(returned, out)
            self.assertTrue(out.is_file())
            content = out.read_text(encoding="utf-8")
            self.assertIn("WSP Microscope", content)

    def test_top_k_clamping_constants(self) -> None:
        self.assertEqual(MAX_TOP_K, 50)
        self.assertEqual(MAX_VIEWS, 16)


class MicroscopeCliTests(unittest.TestCase):
    def test_mlp_cli_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            bundle_path = td_path / "tiny.npz"
            save_bundle(tiny_bundle(), bundle_path)
            out_path = td_path / "micro.html"
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                code = main(
                    [
                        "microscope",
                        str(bundle_path),
                        "--input",
                        "1,2,3",
                        "--input",
                        "0,0,0",
                        "--out",
                        str(out_path),
                        "--title",
                        "CLI MLP",
                        "--top-k",
                        "2",
                        "--capture",
                        "behavior,logits",
                        "--labels",
                        "a,b",
                    ]
                )
            self.assertEqual(code, 0)
            self.assertTrue(out_path.is_file())
            self.assertIn("wrote", buffer.getvalue())
            html_text = out_path.read_text(encoding="utf-8")
            data = json.loads(html_text.split('<script id="wsp-data" type="application/json">')[1].split("</script>")[0])
            self.assertEqual(data["meta"]["title"], "CLI MLP")
            self.assertEqual(len(data["views"]), 2)
            self.assertEqual(data["model"]["adapter"], "numpy-mlp")
            self.assertIn("logits", data["views"][0]["result"])
            self.assertEqual(data["views"][0]["result"]["behavior"]["top_k"][0]["label"], "a")
            # hash state supported
            self.assertIn("#view=", html_text)

    def test_mlp_cli_requires_input(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            bundle_path = td_path / "tiny.npz"
            save_bundle(tiny_bundle(), bundle_path)
            out_path = td_path / "micro.html"
            buffer = io.StringIO()
            with contextlib.redirect_stderr(buffer):
                code = main(["microscope", str(bundle_path), "--out", str(out_path)])
            self.assertEqual(code, 2)
            self.assertIn("needs at least one --input", buffer.getvalue())

    def test_mlp_cli_rejects_text_on_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            bundle_path = td_path / "tiny.npz"
            save_bundle(tiny_bundle(), bundle_path)
            out_path = td_path / "micro.html"
            buffer = io.StringIO()
            with contextlib.redirect_stderr(buffer):
                code = main(
                    ["microscope", str(bundle_path), "--input", "1,2,3", "--text", "hi", "--out", str(out_path)]
                )
            self.assertEqual(code, 2)

    def test_mlp_cli_top_k_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            bundle_path = td_path / "tiny.npz"
            save_bundle(tiny_bundle(), bundle_path)
            out_path = td_path / "micro.html"
            buffer = io.StringIO()
            with contextlib.redirect_stderr(buffer):
                code = main(
                    ["microscope", str(bundle_path), "--input", "1,2,3", "--out", str(out_path), "--top-k", "0"]
                )
            self.assertEqual(code, 2)

    def test_mlp_cli_cache_flags(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            bundle_path = td_path / "tiny.npz"
            save_bundle(tiny_bundle(), bundle_path)
            out_path = td_path / "micro.html"
            cache_dir = td_path / "cache"
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                code = main(
                    [
                        "microscope",
                        str(bundle_path),
                        "--input",
                        "1,2,3",
                        "--out",
                        str(out_path),
                        "--cache-dir",
                        str(cache_dir),
                        "--no-cache",
                    ]
                )
            self.assertEqual(code, 0)
            data = json.loads(out_path.read_text(encoding="utf-8").split('<script id="wsp-data" type="application/json">')[1].split("</script>")[0])
            self.assertFalse(data["views"][0]["result"]["cache"]["enabled"])

    def test_mlp_cli_compare_ab(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            base_path = td_path / "base.npz"
            edited_path = td_path / "edited.npz"
            save_bundle(tiny_bundle(), base_path)
            edited = tiny_bundle()
            edited.tensors["layer2.bias"] = edited.tensors["layer2.bias"] * 0.0
            save_bundle(edited, edited_path)
            out_path = td_path / "ab.html"
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                code = main(
                    [
                        "microscope",
                        str(base_path),
                        "--compare",
                        str(edited_path),
                        "--input",
                        "1,2,3",
                        "--out",
                        str(out_path),
                        "--capture",
                        "behavior",
                        "--max-passes",
                        "1",
                        "--title",
                        "A/B",
                    ]
                )
            self.assertEqual(code, 0)
            data = json.loads(out_path.read_text(encoding="utf-8").split('<script id="wsp-data" type="application/json">')[1].split("</script>")[0])
            self.assertEqual(len(data["views"]), 2)
            self.assertTrue(data["comparison"]["enabled"])
            self.assertEqual(data["views"][0]["side"], "base")
            self.assertEqual(data["views"][1]["side"], "edited")
            self.assertEqual(data["views"][0]["result"]["budget_used"]["passes"], 1)

    def test_html_contains_input_selector_and_behavior(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            bundle_path = td_path / "tiny.npz"
            save_bundle(tiny_bundle(), bundle_path)
            out_path = td_path / "micro.html"
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                main(["microscope", str(bundle_path), "--input", "1,2,3", "--out", str(out_path)])
            html_text = out_path.read_text(encoding="utf-8")
            self.assertIn("Inputs", html_text)
            self.assertIn("Behavior", html_text)
            self.assertIn("Export view JSON", html_text)
            self.assertIn("Export all JSON", html_text)


try:
    import torch  # noqa: F401
    import transformers  # noqa: F401

    HAVE_HF = True
except ImportError:  # pragma: no cover
    HAVE_HF = False


@unittest.skipUnless(HAVE_HF, "torch/transformers not available")
class MicroscopeHfTests(unittest.TestCase):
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
        transformers.GPT2LMHeadModel(config).save_pretrained(cls.model_dir)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temp.cleanup()

    def test_hf_cli_end_to_end(self) -> None:
        out_path = self.root / "micro.html"
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = main(
                [
                    "microscope",
                    str(self.model_dir),
                    "--input-ids",
                    "1,2,3",
                    "--input-ids",
                    "4,5",
                    "--out",
                    str(out_path),
                    "--title",
                    "HF Micro",
                    "--top-k",
                    "3",
                    "--capture",
                    "behavior,logits",
                ]
            )
        self.assertEqual(code, 0)
        self.assertTrue(out_path.is_file())
        html_text = out_path.read_text(encoding="utf-8")
        data = json.loads(html_text.split('<script id="wsp-data" type="application/json">')[1].split("</script>")[0])
        self.assertEqual(data["meta"]["title"], "HF Micro")
        self.assertEqual(len(data["views"]), 2)
        self.assertEqual(data["model"]["adapter"], "hf")
        self.assertEqual(data["views"][0]["input"]["kind"], "tokens")
        self.assertIn("logits", data["views"][0]["result"])
        self.assertEqual(data["views"][0]["result"]["behavior"]["top_k"][0]["index"], int(np.argmax(data["views"][0]["result"]["logits"])))

    def test_hf_cli_rejects_input_on_hf_dir(self) -> None:
        out_path = self.root / "micro2.html"
        buffer = io.StringIO()
        with contextlib.redirect_stderr(buffer):
            code = main(
                [
                    "microscope",
                    str(self.model_dir),
                    "--input",
                    "1,2,3",
                    "--out",
                    str(out_path),
                ]
            )
        self.assertEqual(code, 2)
        self.assertIn("does not accept --input", buffer.getvalue())

    def test_hf_cli_requires_text_or_ids(self) -> None:
        out_path = self.root / "micro3.html"
        buffer = io.StringIO()
        with contextlib.redirect_stderr(buffer):
            code = main(["microscope", str(self.model_dir), "--out", str(out_path)])
        self.assertEqual(code, 2)
        self.assertIn("needs --text or --input-ids", buffer.getvalue())

    def test_hf_cli_capture_attention(self) -> None:
        out_path = self.root / "micro4.html"
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = main(
                [
                    "microscope",
                    str(self.model_dir),
                    "--input-ids",
                    "1,2,3",
                    "--out",
                    str(out_path),
                    "--capture",
                    "behavior,attention",
                    "--layers",
                    "0,1",
                    "--heads",
                    "0,1",
                ]
            )
        self.assertEqual(code, 0)
        data = json.loads(out_path.read_text(encoding="utf-8").split('<script id="wsp-data" type="application/json">')[1].split("</script>")[0])
        self.assertIn("attention", data["views"][0]["result"])
        self.assertEqual(len(data["views"][0]["result"]["attention"]), 4)


@unittest.skipUnless(CHROMIUM, "chromium not available")
class MicroscopeRenderTests(unittest.TestCase):
    def test_chromium_renders_microscope(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            bundle_path = td_path / "tiny.npz"
            save_bundle(tiny_bundle(), bundle_path)
            out_path = td_path / "micro.html"
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                main(["microscope", str(bundle_path), "--input", "1,2,3", "--out", str(out_path)])
            url = "file://" + str(out_path)
            result = subprocess.run(
                [CHROMIUM, "--headless=new", "--no-sandbox", "--disable-gpu", "--dump-dom", url],
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            dom = result.stdout
            self.assertIn("Inputs", dom)
            self.assertIn("Behavior", dom)
            self.assertIn("Export view JSON", dom)


if __name__ == "__main__":
    unittest.main()