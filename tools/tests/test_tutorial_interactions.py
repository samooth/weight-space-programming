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


if __name__ == "__main__":
    unittest.main()
