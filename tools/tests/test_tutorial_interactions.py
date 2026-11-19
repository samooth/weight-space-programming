"""Interaction smoke tests for the tutorial (requires chromium)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TUTORIAL = REPO / "tutorial"

CHROMIUM = shutil.which("chromium") or shutil.which("chromium-browser") or shutil.which("google-chrome")


@unittest.skipUnless(CHROMIUM, "chromium not available")
class TutorialInteractionTests(unittest.TestCase):
    def _dump(self, relative: str) -> str:
        url = "file://" + str(TUTORIAL / relative)
        result = subprocess.run(
            [CHROMIUM, "--headless=new", "--no-sandbox", "--disable-gpu", "--dump-dom", url],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_hub_renders(self) -> None:
        dom = self._dump("index.html")
        self.assertIn("Sesión 1", dom)
        self.assertIn("Sesión 4", dom)

    def test_session_03_renders_operators(self) -> None:
        dom = self._dump("sessions/03-controles.html")
        self.assertIn("Operador rank1", dom)
        self.assertIn("Operador merge", dom)
        self.assertIn("Operador graft", dom)

    def test_session_04_renders(self) -> None:
        dom = self._dump("sessions/04-tarea-sintetica.html")
        self.assertIn("Diseña tu", dom)

    def test_mobile_css_rules_present(self) -> None:
        shared = (TUTORIAL / "assets" / "shared.css").read_text(encoding="utf-8")
        cards = (TUTORIAL / "assets" / "tutorial.css").read_text(encoding="utf-8")
        js = (TUTORIAL / "assets" / "tutorial.js").read_text(encoding="utf-8")
        self.assertIn("@media (max-width:640px)", shared)
        self.assertIn("opacity:1 !important", shared)
        self.assertIn("text-wrap:balance", shared)
        self.assertIn("overflow-x:auto", shared)
        self.assertIn("white-space:pre-wrap", cards)
        self.assertIn("revealInView", js)
        self.assertIn("max-width:640px", js)

    def test_validation_extractors_read_both_export_shapes(self) -> None:
        js = (TUTORIAL / "assets" / "tutorial.js").read_text(encoding="utf-8")
        self.assertIn("wspExtractChanged", js)
        self.assertIn("wspExtractFingerprint", js)
        page = TUTORIAL / "_extract_test.html"
        page.write_text(
            '<!doctype html><html><body><div id="out"></div>'
            '<script src="assets/tutorial.js"></script><script>'
            "const out=[wspExtractChanged({compare:{changed_params:1}}),"
            "wspExtractChanged({compare:{summary:{changed_params:3}}}),"
            "wspExtractFingerprint({model:{fingerprint:'sha256:abc'}}),"
            "wspExtractFingerprint({meta:{fingerprint:'sha256:def'}})];"
            "document.getElementById('out').textContent=out.join('|');"
            "</script></body></html>",
            encoding="utf-8",
        )
        try:
            dom = self._dump("_extract_test.html")
        finally:
            page.unlink(missing_ok=True)
        self.assertIn('<div id="out">1|3|sha256:abc|sha256:def', dom)

    def test_fingerprint_not_hardcoded_in_pages(self) -> None:
        pages = [TUTORIAL / "index.html", *TUTORIAL.glob("sessions/*.html")]
        for page in pages:
            text = page.read_text(encoding="utf-8")
            self.assertNotIn("sha256:36408cc3", text, page.name)
            self.assertNotIn("validateFingerprint('valfp1','sha", text, page.name)

    def test_session_fixes(self) -> None:
        s2 = (TUTORIAL / "sessions" / "02-diff-edicion.html").read_text(encoding="utf-8")
        s3 = (TUTORIAL / "sessions" / "03-controles.html").read_text(encoding="utf-8")
        js = (TUTORIAL / "assets" / "tutorial.js").read_text(encoding="utf-8")
        self.assertIn("El tensor editado es <code>layer1.weight</code>", s2)
        self.assertNotIn("delta de rango 1 y 3", s2)
        self.assertIn("validateChanged('valchanged3',6,'valchanged3fb')", s3)
        self.assertIn("window.wspRefresh", js)
        self.assertIn("wspRefresh()", s2)
        self.assertIn("SESSION_CHECKPOINT", js)
        self.assertIn("steps.filter(id=>p[id]===true)", js)

    def test_accessibility_labels_and_headings(self) -> None:
        pages = [TUTORIAL / "index.html", *TUTORIAL.glob("sessions/*.html")]
        for page in pages:
            text = page.read_text(encoding="utf-8")
            for input_tag in re.findall(r"<input\b[^>]*>", text):
                iid = re.search(r'id="([^"]+)"', input_tag)
                self.assertIsNotNone(iid, page.name)
                self.assertIn(f'<label class="sr-only" for="{iid.group(1)}"', text, page.name)
        for page in TUTORIAL.glob("sessions/*.html"):
            self.assertIn("Contenido de la sesión", page.read_text(encoding="utf-8"))

    def test_labs_are_spanish_and_distinct(self) -> None:
        zeroed = TUTORIAL / "labs" / "tiny_mlp_zeroed_row.html"
        projected = TUTORIAL / "labs" / "tiny_mlp_projected.html"

        def compare_data(path: Path):
            text = path.read_text(encoding="utf-8")
            self.assertIn('lang="es"', text)
            raw = re.search(r'<script id="wsp-data" type="application/json">(.*?)</script>', text, re.S)
            self.assertIsNotNone(raw)
            return json.loads(raw.group(1))["compare"]

        a, b = compare_data(zeroed), compare_data(projected)
        self.assertNotEqual(
            a["tensors"]["layer1.weight"]["delta_norm"],
            b["tensors"]["layer1.weight"]["delta_norm"],
        )
        self.assertNotEqual(
            a["summary"]["changed_params"],
            b["summary"]["changed_params"],
        )
        explore = (TUTORIAL / "labs" / "tiny_mlp_explore.html").read_text(encoding="utf-8")
        self.assertIn(">Tensores<", explore)
        self.assertIn(">Mapa de calor<", explore)

    def test_no_horizontal_overflow_mobile(self) -> None:
        for relative in (
            "index.html",
            "sessions/03-controles.html",
            "glosario.html",
            "labs/tiny_mlp_microscope.html",
            "labs/tiny_mlp_explore.html",
        ):
            source = TUTORIAL / relative
            marker = source.with_name("_diag_" + source.name)
            inject = (
                '<div id="diag"></div><script>document.getElementById("diag").textContent='
                '"SW="+document.documentElement.scrollWidth+" VW="+window.innerWidth;</script>'
            )
            marker.write_text(
                source.read_text(encoding="utf-8").replace("</body>", inject + "</body>"),
                encoding="utf-8",
            )
            try:
                dom = self._dump(str(marker.relative_to(TUTORIAL)))
            finally:
                marker.unlink(missing_ok=True)
            import re

            match = re.search(r'<div id="diag">SW=(\d+) VW=(\d+)', dom)
            self.assertIsNotNone(match, relative)
            self.assertLessEqual(int(match.group(1)), int(match.group(2)), relative)


if __name__ == "__main__":
    unittest.main()
