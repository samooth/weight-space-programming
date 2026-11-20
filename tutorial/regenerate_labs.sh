#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../tools"

# Pick an interpreter that can actually import the core dependency.
PY=""
for candidate in python python3 /ai/miniconda3/bin/python; do
  if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c "import numpy" >/dev/null 2>&1; then
    PY="$candidate"; break
  fi
done
PY="${PYTHON:-$PY}"
if [ -z "$PY" ]; then echo "no working Python with numpy found" >&2; exit 1; fi

mkdir -p artifacts

"$PY" -m wsp explore examples/tiny_mlp.json --out ../tutorial/labs/tiny_mlp_explore.html --title "Laboratorio: tiny_mlp"
"$PY" -m wsp explore examples/tiny_mlp.json --compare examples/tiny_mlp_edited.json --out ../tutorial/labs/tiny_mlp_compare.html --title "Laboratorio: base vs editado"

"$PY" -m wsp microscope examples/tiny_mlp.json --input "1,0,-1" --input "1,1,1" --out ../tutorial/labs/tiny_mlp_microscope.html --title "Laboratorio: microscopio" --top-k 2 --capture "behavior,logits"

"$PY" -m wsp edit examples/tiny_mlp.json --op scale --tensor layer1.weight --indices 0 --factor 0.0 --out artifacts/tiny_mlp_zeroed_row.npz >/dev/null
"$PY" -m wsp explore examples/tiny_mlp.json --compare artifacts/tiny_mlp_zeroed_row.npz --out ../tutorial/labs/tiny_mlp_zeroed_row.html --title "Laboratorio: fila anulada"

"$PY" -m wsp edit examples/tiny_mlp.json --op project_out --tensor layer1.weight --direction <(printf '1 1 0 0') --axis output --strength 1.0 --out artifacts/tiny_mlp_projected.npz >/dev/null
"$PY" -m wsp explore examples/tiny_mlp.json --compare artifacts/tiny_mlp_projected.npz --out ../tutorial/labs/tiny_mlp_projected.html --title "Laboratorio: projection"

"$PY" -m wsp edit examples/tiny_mlp.json --op rank1 --tensor layer1.weight --u <(printf '0 1 0 0') --v <(printf '0 0 1') --strength 0.5 --out artifacts/tiny_mlp_rank1.npz >/dev/null
"$PY" -m wsp explore examples/tiny_mlp.json --compare artifacts/tiny_mlp_rank1.npz --out ../tutorial/labs/tiny_mlp_rank1.html --title "Laboratorio: rank1"

"$PY" -m wsp merge examples/tiny_mlp.json examples/tiny_mlp_edited.json --alpha 0.5 --out artifacts/tiny_mlp_merged.npz >/dev/null
"$PY" -m wsp explore examples/tiny_mlp.json --compare artifacts/tiny_mlp_merged.npz --out ../tutorial/labs/tiny_mlp_merged.html --title "Laboratorio: merge"

"$PY" -m wsp graft examples/tiny_mlp.json examples/tiny_mlp_edited.json --tensors layer2.bias --out artifacts/tiny_mlp_grafted.npz >/dev/null
"$PY" -m wsp explore examples/tiny_mlp.json --compare artifacts/tiny_mlp_grafted.npz --out ../tutorial/labs/tiny_mlp_grafted.html --title "Laboratorio: graft"

"$PY" -m wsp edit examples/tiny_mlp.json --op rank1 --tensor layer2.weight --u <(printf '1 0') --v <(printf '1 0 0 0') --strength 0.2 --out artifacts/tiny_mlp_task.npz >/dev/null
"$PY" -m wsp explore examples/tiny_mlp.json --compare artifacts/tiny_mlp_task.npz --out ../tutorial/labs/tiny_mlp_task.html --title "Laboratorio: tarea sintética"

# Optional: regenerate the Zig-engine lab when the binary is available.
if [ -x ../zig/zig-out/bin/wspz ]; then
  ../zig/zig-out/bin/wspz microscope examples/tiny_mlp.json "1,0,-1" \
    --template ../tools/wsp/templates/microscope.html \
    --out ../tutorial/labs/tiny_mlp_zig_microscope.html \
    --title "Laboratorio: microscopio Zig" --top-k 2 --max-passes 1 >/dev/null
fi

# Translate the generated lab UI into Spanish.
"$PY" ../tutorial/localize_labs.py
