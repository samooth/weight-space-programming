#!/usr/bin/env bash
# Reproduce the local WSP case study end to end. Run from tools/.
set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p artifacts
OUT="${1:-artifacts/wsp_case}"
mkdir -p "$OUT"

echo "1/6 generating case bundles"
python cases/generate_case.py

echo "2/6 diff (structural change)"
python -m wsp diff examples/tiny_loop_mlp.json examples/tiny_loop_mlp_edited.json --json > "$OUT/diff.json"

echo "3/6 bit-exact reconciliation"
python - "$OUT/published.json" <<'PY'
import json, sys
from wsp.io import load_bundle
from wsp.audit import tensor_hashes
h = tensor_hashes(load_bundle("examples/tiny_loop_mlp_edited.json"))
json.dump({"tensors": [{"name": n, "sha256_bytes": v["sha256_bytes"]} for n, v in h.items()]}, open(sys.argv[1], "w"))
PY
python -m wsp audit examples/tiny_loop_mlp_edited.json --against "$OUT/published.json" --json > "$OUT/audit.json"

echo "4/6 behavior with an explicit pass budget"
python -m wsp probe examples/tiny_loop_mlp.json --input "1,0,-1" --top-k 2 --capture behavior --max-passes 1 --json > "$OUT/base_probe.json"
python -m wsp probe examples/tiny_loop_mlp_edited.json --input "1,0,-1" --top-k 2 --capture behavior --max-passes 1 --json > "$OUT/edited_probe.json"

echo "5/6 microscope A/B snapshot"
python -m wsp microscope examples/tiny_loop_mlp.json \
  --compare examples/tiny_loop_mlp_edited.json \
  --input "1,0,-1" --out "$OUT/microscope.html" \
  --top-k 2 --capture behavior,logits --max-passes 1 --title "Caso WSP local"

echo "6/6 benchmark"
python -m wsp bench --json > "$OUT/bench.json"

echo "done: $OUT/microscope.html"
