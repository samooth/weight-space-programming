#!/usr/bin/env bash
# Parity checks: Zig implementation vs Python reference implementation.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT/zig"

PY=""
for candidate in python python3 /ai/miniconda3/bin/python; do
  if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c "import numpy" >/dev/null 2>&1; then
    PY="$candidate"; break
  fi
done
[ -n "$PY" ] || { echo "no Python with numpy found" >&2; exit 1; }

zig build >/dev/null
WSPZ="$ROOT/zig/zig-out/bin/wspz"

echo "== Z1: GGUF header reader =="
"$PY" - <<'PY'
import struct
with open('/tmp/opencode/parity_tiny.gguf', 'wb') as f:
    f.write(b'GGUF')
    f.write(struct.pack('<I', 3))
    f.write(struct.pack('<Q', 2))
    f.write(struct.pack('<Q', 1))
    def s(x):
        b = x.encode()
        return struct.pack('<Q', len(b)) + b
    f.write(s('general.name') + struct.pack('<I', 8) + s('tiny'))
    f.write(s('layer0.weight') + struct.pack('<I', 2) + struct.pack('<QQ', 4, 3) + struct.pack('<I', 6) + struct.pack('<Q', 0))
    f.write(s('layer0.bias') + struct.pack('<I', 1) + struct.pack('<Q', 4) + struct.pack('<I', 6) + struct.pack('<Q', 48))
PY
gguf_out=$("$WSPZ" info /tmp/opencode/parity_tiny.gguf)
gguf_line="${gguf_out%%$'\n'*}"
[ "$gguf_line" = "GGUF version=3 metadata=1 tensors=2" ] || { echo "MISMATCH gguf: $gguf_line" >&2; exit 1; }
echo "gguf OK"

echo "== Z1: fingerprints =="
for f in tiny_mlp tiny_mlp_edited tiny_loop_mlp; do
  py_fp=$(cd "$ROOT" && "$PY" -c "import sys;sys.path.insert(0,'tools');from wsp.io import load_bundle;print(load_bundle('tools/examples/$f.json').fingerprint())")
  zig_fp=$(cd "$ROOT" && "$WSPZ" fingerprint "tools/examples/$f.json")
  [ "$py_fp" = "$zig_fp" ] || { echo "MISMATCH $f: $py_fp != $zig_fp" >&2; exit 1; }
  echo "$f OK $zig_fp"
done

echo "== Z4: probe behavior =="
py_line=$(cd "$ROOT" && "$PY" -c "import sys;sys.path.insert(0,'tools');from wsp.io import load_bundle;from wsp.probe import probe_bundle;r=probe_bundle(load_bundle('tools/examples/tiny_mlp.json'),[1.,2.,3.],capture=['behavior'],top_k=2,use_cache=False,max_passes=1);print('%.6f %.6f'%(r.behavior['entropy'],r.behavior['margin']))")
zig_line=$(cd "$ROOT" && "$WSPZ" probe tools/examples/tiny_mlp.json "1,2,3" --top-k 2 --max-passes 1 | sed -E 's/.*entropy=([0-9.]+) margin=([0-9.]+).*/\1 \2/')
[ "$py_line" = "$zig_line" ] || { echo "MISMATCH probe: $py_line != $zig_line" >&2; exit 1; }
echo "probe OK $zig_line"

echo "== Z3: edit primitives =="
py_rank1=$(cd "$ROOT" && "$PY" -c "import sys;sys.path.insert(0,'tools');import numpy as np;from wsp.io import load_bundle;from wsp.edit import rank1;print(rank1(load_bundle('tools/examples/tiny_mlp.json'),'layer1.weight',np.array([0.,1.,0.,0.]),np.array([0.,0.,1.]),strength=0.5).bundle.fingerprint())")
py_proj=$(cd "$ROOT" && "$PY" -c "import sys;sys.path.insert(0,'tools');import numpy as np;from wsp.io import load_bundle;from wsp.edit import project_out;print(project_out(load_bundle('tools/examples/tiny_mlp.json'),'layer1.weight',np.array([1.,1.,0.,0.]),axis='output').bundle.fingerprint())")
zig_rank1=$(cd "$ROOT" && "$WSPZ" edit tools/examples/tiny_mlp.json --op rank1 --tensor layer1.weight --u "0,1,0,0" --v "0,0,1" --strength 0.5 --out /tmp/opencode/parity_rank1.json >/dev/null && "$WSPZ" fingerprint /tmp/opencode/parity_rank1.json)
zig_proj=$(cd "$ROOT" && "$WSPZ" edit tools/examples/tiny_mlp.json --op project_out --tensor layer1.weight --direction "1,1,0,0" --axis output --out /tmp/opencode/parity_proj.json >/dev/null && "$WSPZ" fingerprint /tmp/opencode/parity_proj.json)
[ "$py_rank1" = "$zig_rank1" ] || { echo "MISMATCH rank1" >&2; exit 1; }
[ "$py_proj" = "$zig_proj" ] || { echo "MISMATCH project_out" >&2; exit 1; }
echo "edit OK"

echo "== Z2: audit against published manifest =="
audit_line=$(cd "$ROOT" && "$WSPZ" audit tools/examples/tiny_loop_mlp_edited.json --against tools/artifacts/wsp_case/published.json)
[ "$audit_line" = "status=pass modified=0" ] || { echo "MISMATCH audit: $audit_line" >&2; exit 1; }
echo "audit OK"

echo "== Z5: microscope HTML =="
(cd "$ROOT" && "$WSPZ" microscope tools/examples/tiny_mlp.json "1,2,3" --out /tmp/opencode/parity_micro.html --top-k 2 --max-passes 1 >/dev/null)
grep -q '"views"' /tmp/opencode/parity_micro.html
! grep -q '__WSP_DATA__' /tmp/opencode/parity_micro.html
echo "microscope OK"

echo "ALL PARITY CHECKS PASSED"
