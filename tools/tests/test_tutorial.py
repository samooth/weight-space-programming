"""Smoke tests for the interactive tutorial. Run from ``tools/``."""

from __future__ import annotations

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

    def test_js_has_progressive_unlock_and_metrics(self) -> None:
        text = (TUTORIAL / "assets" / "tutorial.js").read_text(encoding="utf-8")
        self.assertIn("progressive unlocking", text)
        self.assertIn("updateMetrics", text)
        self.assertIn("exportSession", text)


if __name__ == "__main__":
    unittest.main()
