#!/usr/bin/env bash
# Reproduce the local WSP case study end to end. Run from tools/.
set -euo pipefail

cd "$(dirname "$0")/.."

PY=""
for candidate in python python3 /ai/miniconda3/bin/python; do
  if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c "import numpy" >/dev/null 2>&1; then
    PY="$candidate"; break
  fi
done
PY="${PYTHON:-$PY}"
if [ -z "$PY" ]; then echo "no working Python with numpy found" >&2; exit 1; fi

mkdir -p artifacts
OUT="${1:-artifacts/wsp_case}"
mkdir -p "$OUT"

echo "1/8 generating case bundles"
"$PY" cases/generate_case.py

echo "2/8 diff (structural change)"
"$PY" -m wsp diff examples/tiny_loop_mlp.json examples/tiny_loop_mlp_edited.json --json > "$OUT/diff.json"

echo "3/8 bit-exact reconciliation"
python - "$OUT/published.json" <<'PY'
import json, sys
from wsp.io import load_bundle
from wsp.audit import tensor_hashes
h = tensor_hashes(load_bundle("examples/tiny_loop_mlp_edited.json"))
json.dump({"tensors": [{"name": n, "sha256_bytes": v["sha256_bytes"]} for n, v in h.items()]}, open(sys.argv[1], "w"))
PY
"$PY" -m wsp audit examples/tiny_loop_mlp_edited.json --against "$OUT/published.json" --json > "$OUT/audit.json"

echo "4/8 behavior with an explicit pass budget"
"$PY" -m wsp probe examples/tiny_loop_mlp.json --input "1,0,-1" --top-k 2 --capture behavior --max-passes 1 --json > "$OUT/base_probe.json"
"$PY" -m wsp probe examples/tiny_loop_mlp_edited.json --input "1,0,-1" --top-k 2 --capture behavior --max-passes 1 --json > "$OUT/edited_probe.json"

echo "5/8 microscope A/B snapshot (with Jacobian)"
"$PY" -m wsp microscope examples/tiny_loop_mlp.json \
  --compare examples/tiny_loop_mlp_edited.json \
  --input "1,0,-1" --out "$OUT/microscope.html" \
  --top-k 2 --capture behavior,jacobian,logits --max-passes 2 --title "Caso WSP local"

echo "6/8 J-space sensitivity directions"
"$PY" -m wsp jspace examples/tiny_loop_mlp.json --input "1,0,-1" --suggest 3 --json > "$OUT/jspace.json"

echo "7/8 J·delta prediction"
"$PY" -m wsp jspace examples/tiny_loop_mlp.json --input "1,0,-1" --delta "0.1,0,0" --json > "$OUT/jspace_delta.json"

echo "8/8 benchmark"
"$PY" -m wsp bench --json > "$OUT/bench.json"

echo "done: $OUT/microscope.html"
