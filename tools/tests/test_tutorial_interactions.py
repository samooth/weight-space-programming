"""Interaction smoke tests for the tutorial (requires chromium)."""

from __future__ import annotations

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
