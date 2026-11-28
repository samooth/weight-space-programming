"""Smoke tests for the interactive tutorial. Run from ``tools/``."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TUTORIAL = REPO / "tutorial"


class TutorialSmokeTests(unittest.TestCase):
    def test_core_files_exist(self) -> None:
        for relative in (
            "index.html",
            "assets/tutorial.css",
            "assets/tutorial.js",
            "sessions/01-iniciacion.html",
            "sessions/02-diff-edicion.html",
            "labs/tiny_mlp_explore.html",
            "labs/side-by-side.html",
        ):
            self.assertTrue((TUTORIAL / relative).is_file(), relative)

    def test_hub_mentions_sessions_and_labs(self) -> None:
        text = (TUTORIAL / "index.html").read_text(encoding="utf-8")
        self.assertIn("Sesión 1", text)
        self.assertIn("Sesión 2", text)
        self.assertIn("lado a lado", text)
        self.assertIn("Validación local", text)

    def test_session_has_prediction_and_validation(self) -> None:
        text = (TUTORIAL / "sessions" / "02-diff-edicion.html").read_text(encoding="utf-8")
        self.assertIn("Predicción antes de revelar", text)
        self.assertIn("Validación de cambios", text)
        self.assertIn("validateChanged", text)

    def test_session_structure_is_consistent(self) -> None:
        sessions = sorted((TUTORIAL / "sessions").glob("*.html"))
        self.assertEqual(len(sessions), 4)
        for page in sessions:
            text = page.read_text(encoding="utf-8")
            self.assertIn('lang="es"', text)
            self.assertIn("Content-Security-Policy", text)
            self.assertIn("Contenido de la sesión", text)  # h2 for accessibility
            self.assertNotIn("los 4 pasos", text)
            self.assertNotIn("los 5 pasos", text)
            steps = re.findall(r'data-step="([^"]+)"', text)
            self.assertGreaterEqual(len(steps), 7, page.name)
            for inp in re.findall(r"<input\b[^>]*>", text):
                match = re.search(r'id="([^"]+)"', inp)
                self.assertIsNotNone(match, page.name)
                self.assertIn(
                    f'<label class="sr-only" for="{match.group(1)}"',
                    text,
                    page.name,
                )

    def test_validation_expectations_match_labs(self) -> None:
        s2 = (TUTORIAL / "sessions" / "02-diff-edicion.html").read_text(encoding="utf-8")
        s3 = (TUTORIAL / "sessions" / "03-controles.html").read_text(encoding="utf-8")
        self.assertIn("validateChanged('valchanged',1,'valchangedfb')", s2)
        self.assertIn("validateChanged('valchanged3',6,'valchanged3fb')", s3)
        self.assertIn("laboratorio <code>projection</code>", s3)

    def test_js_has_progressive_unlock_and_metrics(self) -> None:
        text = (TUTORIAL / "assets" / "tutorial.js").read_text(encoding="utf-8")
        self.assertIn("progressive unlocking", text)
        self.assertIn("updateMetrics", text)
        self.assertIn("exportSession", text)


if __name__ == "__main__":
    unittest.main()
