"""Tokenizer parity check: Zig ``wspz tokenize`` vs Hugging Face GPT-2 BPE.

The reference tokenizer is rebuilt from the vocabulary and merges embedded in
the GGUF, so no network or tokenizer.json is required.

Usage:
    PYTHONPATH=tools python tools/cases/gguf_tokenizer_reference.py MODEL.gguf /path/to/wspz
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))

from wsp.gguf import open_gguf  # noqa: E402

CORPUS = [
    "Hello world",
    "Hello, world!",
    "the quick brown fox jumps over the lazy dog",
    "Numbers: 1234567890 and 3.14159",
    "Acentos: acción, niño, über, café",
    "Emoji: 🙂 🚀",
    "Code: fn main() void { return; }",
    "don't can't won't",
    "  multiple   spaces\tand tabs\nnewline",
    "WSP: Weight-Space Programming",
]


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    model = Path(sys.argv[1])
    wspz = sys.argv[2]

    try:
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    except ImportError as exc:  # pragma: no cover - optional dependency
        print(f"skip: tokenizers not available ({exc})")
        return 0

    index = open_gguf(model)
    tokens = index.metadata.get("tokenizer.ggml.tokens")
    merges = index.metadata.get("tokenizer.ggml.merges")
    if not isinstance(tokens, list) or not isinstance(merges, list):
        print("skip: GGUF has no tokenizer vocabulary")
        return 0
    vocab = {token: i for i, token in enumerate(tokens)}
    merge_pairs = [tuple(item.split(" ", 1)) for item in merges]
    reference = Tokenizer(models.BPE(vocab=vocab, merges=merge_pairs, unk_token=None))
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    reference.decoder = decoders.ByteLevel()

    failures = 0
    for text in CORPUS:
        expected = reference.encode(text, add_special_tokens=False).ids
        proc = subprocess.run(
            [wspz, "tokenize", str(model), "--text", text],
            capture_output=True,
            text=True,
            cwd=REPO,
        )
        if proc.returncode != 0:
            print(f"FAIL {text!r}: wspz exited {proc.returncode}: {proc.stderr.strip()}")
            failures += 1
            continue
        got = [int(part) for part in proc.stdout.strip().split(",") if part]
        if got != expected:
            print(f"FAIL {text!r}\n  expected {expected}\n  got      {got}")
            failures += 1

    # Round-trip the first text through detokenize.
    ids = reference.encode(CORPUS[0], add_special_tokens=False).ids
    proc = subprocess.run(
        [wspz, "detokenize", str(model), "--ids", ",".join(str(i) for i in ids)],
        capture_output=True,
        text=True,
        cwd=REPO,
    )
    if proc.returncode != 0 or proc.stdout.rstrip("\n") != CORPUS[0]:
        print(f"FAIL detokenize: {proc.stdout!r} != {CORPUS[0]!r}")
        failures += 1

    if failures:
        print(f"{failures} tokenizer mismatches")
        return 1
    print(f"tokenizer parity OK ({len(CORPUS)} texts + detokenize)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
