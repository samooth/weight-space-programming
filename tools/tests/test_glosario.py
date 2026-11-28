"""Tests for the bilingual WSP glossary and its HTML renderer."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TUTORIAL = REPO / "tutorial"
SOURCE = TUTORIAL / "glosario.md"
PAGE = TUTORIAL / "glosario.html"
RENDERER = TUTORIAL / "render_glosario.py"

sys.path.insert(0, str(RENDERER.parent))
import render_glosario  # noqa: E402

CHROMIUM = shutil.which("chromium") or shutil.which("chromium-browser") or shutil.which("google-chrome")


class GlossaryTests(unittest.TestCase):
    def test_source_sections_and_fields(self) -> None:
        text = SOURCE.read_text(encoding="utf-8")
        data = render_glosario.parse_glossary(text)
        self.assertEqual(set(data), {"es", "en"})
        self.assertEqual(set(data["es"]), {"basico", "intermedio"})
        self.assertEqual(set(data["en"]), {"intro", "intermediate"})
        for lang, levels in data.items():
            for level, items in levels.items():
                self.assertGreater(len(items), 10, f"{lang}/{level}")
                for item in items:
                    self.assertTrue(item["term"], f"{lang}/{level}: missing term")
                    for field in ("short", "explanation", "example", "in_wsp"):
                        self.assertTrue(item["fields"].get(field), f"{lang}/{level}/{item['term']}: {field}")

    def test_html_is_self_contained_and_csp(self) -> None:
        html = PAGE.read_text(encoding="utf-8")
        self.assertIn("Content-Security-Policy", html)
        self.assertIn("default-src 'none'", html)
        self.assertIn("connect-src 'none'", html)
        self.assertNotIn("http://", html)
        self.assertNotIn("https://", html)
        self.assertNotIn("__WSP_GLOSSARY_DATA__", html)
        self.assertIn("Peso", html)
        self.assertIn("Weight", html)

    def test_noscript_fallback(self) -> None:
        html = PAGE.read_text(encoding="utf-8")
        self.assertIn("<noscript>", html)
        self.assertIn("glosario.md", html)
        self.assertIn("Vista sin JavaScript", html)

    def test_payload_counts(self) -> None:
        html = PAGE.read_text(encoding="utf-8")
        raw = html.split('<script id="wsp-glossary" type="application/json">')[1].split("</script>")[0]
        data = json.loads(raw)
        source = render_glosario.parse_glossary(SOURCE.read_text(encoding="utf-8"))
        for lang, levels in source.items():
            for level, items in levels.items():
                self.assertEqual(len(data[lang][level]), len(items), f"{lang}/{level}")
                self.assertGreater(len(items), 30, f"{lang}/{level}")

    def test_renderer_is_reproducible(self) -> None:
        before = PAGE.read_text(encoding="utf-8")
        subprocess.run([sys.executable, str(RENDERER)], check=True, capture_output=True)
        after = PAGE.read_text(encoding="utf-8")
        self.assertEqual(before, after)

    @unittest.skipUnless(CHROMIUM, "chromium not available")
    def test_chromium_renders_and_toggles(self) -> None:
        html = PAGE.read_text(encoding="utf-8")
        self.assertIn("@media(max-width:640px)", html)
        self.assertIn("prefers-reduced-motion", html)
        with tempfile.TemporaryDirectory() as td:
            page = Path(td) / "glosario.html"
            inject = (
                '<script>document.getElementById("lang-en").click();'
                'document.querySelectorAll("#level-controls button")[1].click();</script>'
            )
            page.write_text(html.replace("</body>", inject + "</body>"), encoding="utf-8")
            result = subprocess.run(
                [CHROMIUM, "--headless=new", "--no-sandbox", "--disable-gpu", "--dump-dom", "file://" + str(page)],
                capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Weight-Space Programming glossary", result.stdout)
            count = len(render_glosario.parse_glossary(SOURCE.read_text(encoding="utf-8"))["en"]["intermediate"])
            self.assertIn(f"{count} / {count} terms", result.stdout)
            self.assertIn("Jacobian", result.stdout)


if __name__ == "__main__":
    unittest.main()
