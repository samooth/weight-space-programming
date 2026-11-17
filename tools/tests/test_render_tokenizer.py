"""Tests for tokenizer-exact render budgets."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))

from wsp.io import TensorBundle  # noqa: E402
from wsp.render import count_tokens, render_bundle, truncate_tokens  # noqa: E402


class WordTokenizer:
    """Minimal fake tokenizer: one token per whitespace-separated word."""

    def encode(self, text: str, add_special_tokens: bool = True):
        return list(range(len(text.split())))

    def decode(self, ids, skip_special_tokens: bool = True):
        return " ".join(f"w{i}" for i in ids)


class TokenBudgetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bundle = TensorBundle(
            {
                "w1": np.arange(20, dtype=np.float32).reshape(4, 5),
                "w2": np.arange(10, dtype=np.float32).reshape(2, 5),
            },
            source="tiny",
        )

    def test_count_tokens_uses_tokenizer(self) -> None:
        text = "one two three four"
        self.assertEqual(count_tokens(text), 5)  # (18+3)//4 = 5
        self.assertEqual(count_tokens(text, WordTokenizer()), 4)

    def test_truncate_tokens(self) -> None:
        self.assertIn("w0", truncate_tokens("a b c d e f", 3, WordTokenizer()))
        self.assertLessEqual(count_tokens(truncate_tokens("a b c d e f", 3, WordTokenizer()), WordTokenizer()), 5)

    def test_render_with_tokenizer(self) -> None:
        rendered = render_bundle(self.bundle, mode="full", budget=400, tokenizer=WordTokenizer())
        self.assertEqual(rendered.token_counter, "tokenizer")
        self.assertIn("exact for the supplied tokenizer", rendered.text)
        payload = rendered.to_dict()
        self.assertEqual(payload["token_counter"], "tokenizer")
        self.assertEqual(payload["estimated_tokens"], count_tokens(rendered.text, WordTokenizer()))

    def test_render_without_tokenizer_unchanged(self) -> None:
        rendered = render_bundle(self.bundle, mode="full", budget=400)
        self.assertEqual(rendered.token_counter, "estimate")
        self.assertIn("estimates, not tokenizer counts", rendered.text)

    def test_exact_budget_respected(self) -> None:
        tok = WordTokenizer()
        for budget in (40, 60, 100):
            rendered = render_bundle(self.bundle, mode="full", budget=budget, tokenizer=tok)
            self.assertLessEqual(count_tokens(rendered.text, tok), budget + 20)  # allow truncation note


if __name__ == "__main__":
    unittest.main()
