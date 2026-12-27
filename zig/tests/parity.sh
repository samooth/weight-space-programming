#!/usr/bin/env bash
# Parity checks: Zig implementation vs Python reference implementation.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
export ROOT
mkdir -p /tmp/opencode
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

echo "== Z1: GGUF tensor-data bridge =="
"$PY" - <<'PY'
import json, os, struct
src = os.path.join(os.environ['ROOT'], 'tools/examples/tiny_mlp.json')
tensors = json.load(open(src))['tensors']
def flat(x):
    if isinstance(x, list):
        for y in x: yield from flat(y)
    else: yield x
def s(x):
    b = x.encode(); return struct.pack('<Q', len(b)) + b
out = bytearray(b'GGUF' + struct.pack('<I', 3) + struct.pack('<Q', len(tensors)) + struct.pack('<Q', 1))
out += s('general.alignment') + struct.pack('<I', 4) + struct.pack('<I', 32)
off = 0
for name, t in tensors.items():
    shape = t['shape']; vals = list(flat(t['data']))
    out += s(name) + struct.pack('<I', len(shape))
    for d in reversed(shape): out += struct.pack('<Q', d)
    out += struct.pack('<I', 0) + struct.pack('<Q', off)
    off += 4 * len(vals)
while len(out) % 32: out += b'\0'
for t in tensors.values():
    for v in flat(t['data']): out += struct.pack('<f', float(v))
open('/tmp/opencode/parity_tiny_mlp.gguf', 'wb').write(out)
PY
gguf_fp=$("$WSPZ" fingerprint /tmp/opencode/parity_tiny_mlp.gguf)
json_fp=$(cd "$ROOT" && "$WSPZ" fingerprint tools/examples/tiny_mlp.json)
[ "$gguf_fp" = "$json_fp" ] || { echo "MISMATCH GGUF bridge" >&2; exit 1; }
"$WSPZ" probe /tmp/opencode/parity_tiny_mlp.gguf "1,2,3" --top-k 2 --max-passes 1 >/dev/null
echo "gguf bridge OK $gguf_fp"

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

echo "== Z3: merge/graft parity =="
py_merge=$(cd "$ROOT" && "$PY" -c "import sys;sys.path.insert(0,'tools');from wsp.io import load_bundle;from wsp.edit import merge;print(merge(load_bundle('tools/examples/tiny_mlp.json'),load_bundle('tools/examples/tiny_mlp_edited.json'),alpha=0.5).bundle.fingerprint())")
py_graft=$(cd "$ROOT" && "$PY" -c "import sys;sys.path.insert(0,'tools');from wsp.io import load_bundle;from wsp.edit import graft;print(graft(load_bundle('tools/examples/tiny_mlp.json'),load_bundle('tools/examples/tiny_mlp_edited.json'),['layer2.bias']).bundle.fingerprint())")
zig_merge=$(cd "$ROOT" && "$WSPZ" edit tools/examples/tiny_mlp.json --op merge --other tools/examples/tiny_mlp_edited.json --alpha 0.5 --out /tmp/opencode/parity_merge.json >/dev/null && "$WSPZ" fingerprint /tmp/opencode/parity_merge.json)
zig_graft=$(cd "$ROOT" && "$WSPZ" edit tools/examples/tiny_mlp.json --op graft --other tools/examples/tiny_mlp_edited.json --tensors layer2.bias --out /tmp/opencode/parity_graft.json >/dev/null && "$WSPZ" fingerprint /tmp/opencode/parity_graft.json)
[ "$py_merge" = "$zig_merge" ] && [ "$py_graft" = "$zig_graft" ] || { echo "MISMATCH merge/graft" >&2; exit 1; }
echo "merge/graft OK"

echo "== Z3: edit writes GGUF + manifest =="
(cd "$ROOT" && "$WSPZ" edit tools/examples/tiny_mlp.json --op rank1 --tensor layer1.weight --u "0,1,0,0" --v "0,0,1" --strength 0.5 --out /tmp/opencode/parity_edit.gguf >/dev/null)
gguf_edit_fp=$("$WSPZ" fingerprint /tmp/opencode/parity_edit.gguf)
[ "$gguf_edit_fp" = "$py_rank1" ] || { echo "MISMATCH GGUF edit: $gguf_edit_fp" >&2; exit 1; }
grep -q '"operator":"rank1"' /tmp/opencode/parity_edit.gguf.manifest.json
grep -q '"status":"not_run"' /tmp/opencode/parity_edit.gguf.manifest.json
echo "gguf edit OK"

echo "== Z2: audit against published manifest =="
audit_line=$(cd "$ROOT" && "$WSPZ" audit tools/examples/tiny_loop_mlp_edited.json --against tools/artifacts/wsp_case/published.json)
[ "$audit_line" = "status=pass modified=0" ] || { echo "MISMATCH audit: $audit_line" >&2; exit 1; }
echo "audit OK"

echo "== Z4: transformer forward parity (tiny GPT-2 from transformers) =="
if [ -f "$ROOT/tools/examples/tiny_transformer.json" ] && [ -f "$ROOT/tools/artifacts/tiny_transformer_expected.json" ]; then
  (cd "$ROOT" && "$WSPZ" probe tools/examples/tiny_transformer.json "1,2,3" --top-k 5 --json > /tmp/opencode/parity_tf.json)
  "$PY" - <<'PY'
import json, os
got = json.load(open('/tmp/opencode/parity_tf.json'))
exp = json.load(open(os.path.join(os.environ['ROOT'], 'tools/artifacts/tiny_transformer_expected.json')))
assert got['predicted'] == exp['predicted'], (got['predicted'], exp['predicted'])
worst = max(abs(a - b) for a, b in zip(got['logits'], exp['logits']))
assert worst < 2e-5, worst
assert abs(got['entropy'] - exp['entropy']) < 2e-5
assert abs(got['margin'] - exp['margin']) < 2e-5
print(f'transformer parity OK (max logit diff {worst:.2e})')
PY
else
  echo "transformer fixture missing; run tools/cases/zig_tiny_transformer.py"
fi

echo "== Z4: transformer forward parity (tiny Llama: RoPE + RMSNorm + SwiGLU) =="
if [ -f "$ROOT/tools/examples/tiny_llama.json" ] && [ -f "$ROOT/tools/artifacts/tiny_llama_expected.json" ]; then
  (cd "$ROOT" && "$WSPZ" probe tools/examples/tiny_llama.json "1,2,3" --top-k 5 --json > /tmp/opencode/parity_llama.json)
  "$PY" - <<'PY'
import json, os
got = json.load(open('/tmp/opencode/parity_llama.json'))
exp = json.load(open(os.path.join(os.environ['ROOT'], 'tools/artifacts/tiny_llama_expected.json')))
assert got['predicted'] == exp['predicted'], (got['predicted'], exp['predicted'])
worst = max(abs(a - b) for a, b in zip(got['logits'], exp['logits']))
assert worst < 2e-5, worst
assert abs(got['entropy'] - exp['entropy']) < 2e-5
assert abs(got['margin'] - exp['margin']) < 2e-5
print(f'llama parity OK (max logit diff {worst:.2e})')
PY
else
  echo "llama fixture missing; run tools/cases/zig_tiny_llama.py"
fi

echo "== Z4: head_dim != hidden / n_head (tiny Llama from transformers) =="
(cd "$ROOT" && "$WSPZ" probe tools/examples/tiny_head_dim.json "1,2,3" --json > /tmp/opencode/parity_hd.json)
"$PY" - <<'PY'
import json, os
import numpy as np
got = json.load(open('/tmp/opencode/parity_hd.json'))
exp = json.load(open(os.path.join(os.environ['ROOT'], 'tools/artifacts/tiny_head_dim_expected.json')))
worst = float(np.max(np.abs(np.array(got['logits']) - np.array(exp['logits']))))
assert got['predicted'] == exp['predicted'], (got['predicted'], exp['predicted'])
assert worst < 2e-5, worst
print(f'head_dim parity OK (max logit diff {worst:.2e})')
PY

echo "== Z4: MoE forward parity (tiny qwen3moe: router + top-k + SwiGLU experts) =="
(cd "$ROOT" && "$WSPZ" probe tools/examples/tiny_moe.json "1,2,0" --top-k 5 --json > /tmp/opencode/parity_moe.json)
"$PY" - <<'PY2'
import json, os
got = json.load(open('/tmp/opencode/parity_moe.json'))
exp = json.load(open(os.path.join(os.environ['ROOT'], 'tools/artifacts/tiny_moe_expected.json')))
assert got['predicted'] == exp['predicted'], (got['predicted'], exp['predicted'])
worst = max(abs(a - b) for a, b in zip(got['logits'], exp['logits']))
assert worst < 2e-5, worst
print(f'moe parity OK (max logit diff {worst:.2e})')
PY2

echo "== Z4: real-model parity (SmolLM2-135M F16 GGUF) =="
REAL_MODEL=/jardin/models/SmolLM2-135M-Instruct-F16.gguf
if [ -f "$REAL_MODEL" ]; then
  "$WSPZ" probe "$REAL_MODEL" "1,2,3" --json > /tmp/opencode/parity_smol_zig.json
  (cd "$ROOT" && "$PY" tools/cases/gguf_llama_reference.py "$REAL_MODEL" 1,2,3 > /tmp/opencode/parity_smol_ref.json)
  "$PY" - <<'PY'
import json
import numpy as np
zig = np.array(json.load(open('/tmp/opencode/parity_smol_zig.json'))['logits'])
ref = np.array(json.load(open('/tmp/opencode/parity_smol_ref.json'))['logits'])
worst = float(np.max(np.abs(zig - ref)))
assert zig.argmax() == ref.argmax(), (zig.argmax(), ref.argmax())
assert worst < 1e-3, worst
print(f'smolLM2 parity OK (max logit diff {worst:.2e})')
PY
else
  echo "skip: $REAL_MODEL not found"
fi

echo "== Z4: real-model parity (SmolLM2-135M Q8_0 GGUF) =="
REAL_Q8=/jardin/models/SmolLM2-135M-Instruct-Q8_0.gguf
if [ -f "$REAL_Q8" ]; then
  "$WSPZ" probe "$REAL_Q8" "1,2,3" --json > /tmp/opencode/parity_q8_zig.json
  (cd "$ROOT" && "$PY" tools/cases/gguf_llama_reference.py "$REAL_Q8" 1,2,3 > /tmp/opencode/parity_q8_ref.json)
  "$PY" - <<'PY'
import json
import numpy as np
zig = np.array(json.load(open('/tmp/opencode/parity_q8_zig.json'))['logits'])
ref = np.array(json.load(open('/tmp/opencode/parity_q8_ref.json'))['logits'])
worst = float(np.max(np.abs(zig - ref)))
assert zig.argmax() == ref.argmax(), (zig.argmax(), ref.argmax())
assert worst < 2e-3, worst
print(f'smolLM2 Q8_0 parity OK (max logit diff {worst:.2e})')
PY
else
  echo "skip: $REAL_Q8 not found"
fi

echo "== Z4: greedy generation with KV cache =="
(cd "$ROOT" && "$WSPZ" generate tools/examples/tiny_llama.json --ids 1,2,3 -n 5 --json > /tmp/opencode/parity_gen.json)
"$PY" - <<'PY'
import json, os
got = json.load(open('/tmp/opencode/parity_gen.json'))
exp = json.load(open(os.path.join(os.environ['ROOT'], 'tools/artifacts/tiny_llama_expected.json')))
assert got['tokens'] == exp['greedy_tokens'], (got['tokens'], exp['greedy_tokens'])
assert got['passes'] == 6, got['passes']          # 1 prefill + 5 decodes
assert got['cached_tokens'] == 3, got['cached_tokens']  # prompt reused, not recomputed
print(f"generation parity OK (tokens {got['tokens']}, passes {got['passes']}, cached {got['cached_tokens']})")
PY

echo "== Z4: GGUF tokenizer parity (HF GPT-2 BPE) =="
REAL_TOK=/jardin/models/SmolLM2-135M-Instruct-F16.gguf
if [ -f "$REAL_TOK" ]; then
  (cd "$ROOT" && "$PY" tools/cases/gguf_tokenizer_reference.py "$REAL_TOK" "$WSPZ")
else
  echo "skip: $REAL_TOK not found"
fi

echo "== bench: Zig vs Python scripted suite =="
(cd "$ROOT/tools" && PYTHONPATH="$ROOT/tools" "$PY" -m wsp bench --json > /tmp/opencode/parity_bench_py.json)
(cd "$ROOT/tools" && "$WSPZ" bench --json > /tmp/opencode/parity_bench_zig.json)
"$PY" - <<'PY'
import json
py = json.load(open('/tmp/opencode/parity_bench_py.json'))
zg = json.load(open('/tmp/opencode/parity_bench_zig.json'))
keys = ('tasks', 'passed', 'failed', 'errors', 'checks', 'checks_passed')
for k in keys:
    assert py['summary'][k] == zg['summary'][k], (k, py['summary'][k], zg['summary'][k])
assert len(py['trials']) == len(zg['trials'])
for a, b in zip(py['trials'], zg['trials']):
    assert a['task_id'] == b['task_id']
    assert a['status'] == b['status'], (a['task_id'], a['status'], b['status'])
    assert [c['name'] for c in a['checks']] == [c['name'] for c in b['checks']]
    assert [c['passed'] for c in a['checks']] == [c['passed'] for c in b['checks']]
print(f"bench parity OK ({zg['summary']['passed']}/{zg['summary']['tasks']} tasks, {zg['summary']['checks_passed']}/{zg['summary']['checks']} checks)")
PY

echo "== Z5: jspace transformer (embedding Jacobian) =="
(cd "$ROOT" && "$WSPZ" jspace tools/examples/tiny_llama.json "1,2,3" --dim 8 --suggest 2 > /tmp/opencode/parity_jspace_tf.txt)
grep -q 'jspace(transformer) shape=\[8,8\] passes=17 directions=2' /tmp/opencode/parity_jspace_tf.txt
grep -q '  2: singular=' /tmp/opencode/parity_jspace_tf.txt
echo "jspace transformer OK"

echo "== Z5: jspace top-k =="
(cd "$ROOT" && "$WSPZ" jspace tools/examples/tiny_mlp.json "1,2,3" --suggest 2 > /tmp/opencode/parity_jspace.txt)
grep -q 'directions=2' /tmp/opencode/parity_jspace.txt
grep -q ' 2: singular=' /tmp/opencode/parity_jspace.txt
echo "jspace top-k OK"

echo "== search: jspace -> project_out -> bounded probe =="
(cd "$ROOT" && "$WSPZ" search tools/examples/tiny_loop_mlp.json "1,0,-1" --candidates 3 --max-passes 9 --out /tmp/opencode/parity_search_loop.json --json > /tmp/opencode/parity_search_loop_report.json)
ROOT="$ROOT" "$PY" - <<'PY'
import json, os, sys
sys.path.insert(0, os.path.join(os.environ['ROOT'], 'tools'))
from wsp.io import load_bundle
from wsp.probe import probe_bundle
report = json.load(open('/tmp/opencode/parity_search_loop_report.json'))
base = report['base']
assert base['predicted'] == 1 and base['margin'] < 1e-4, base
assert report['search']['jspace']['shape'] == [2, 3], report['search']['jspace']
budget = report['search']['budget']
assert budget == {'max_passes': 9, 'passes_used': 9, 'jspace_passes': 7, 'probe_passes': 2}, budget
assert len(report['search']['candidates']) == 1
cand = report['search']['candidates'][0]
assert report['search']['best']['rank'] == 1
assert report['search']['best']['improvement'] > 0.5, report['search']['best']
assert report['verification']['status'] == 'not_run'
bundle = load_bundle('/tmp/opencode/parity_search_loop.json')
assert bundle.fingerprint() == report['search']['best']['fingerprint']
res = probe_bundle(bundle, [1.0, 0.0, -1.0], capture=['behavior'], top_k=2, use_cache=False, max_passes=1)
assert res.behavior['predicted'] == cand['predicted']
assert abs(res.behavior['margin'] - cand['margin']) < 1e-6, (res.behavior['margin'], cand['margin'])
assert abs(res.behavior['entropy'] - cand['entropy']) < 1e-6
print(f"search margin OK (base margin {base['margin']:.2e} -> {cand['margin']:.6f}, entropy {cand['entropy']:.6f})")
PY

echo "== search: entropy goal + budget =="
(cd "$ROOT" && "$WSPZ" search tools/examples/tiny_loop_mlp.json "1,0,-1" --goal entropy --candidates 2 --max-passes 9 --json > /tmp/opencode/parity_search_entropy.json)
"$PY" - <<'PY'
import json
r = json.load(open('/tmp/opencode/parity_search_entropy.json'))
assert r['search']['goal'] == 'entropy'
cand = r['search']['candidates'][0]
assert cand['improvement'] > 0.03, cand
assert cand['entropy'] < r['base']['entropy']
assert r['search']['budget']['passes_used'] == 9
print(f"search entropy OK (base entropy {r['base']['entropy']:.6f} -> {cand['entropy']:.6f})")
PY
if (cd "$ROOT" && "$WSPZ" search tools/examples/tiny_loop_mlp.json "1,0,-1" --max-passes 8 > /tmp/opencode/parity_search_budget.txt 2>&1); then
  echo "search budget check failed: command exited 0" >&2
  exit 1
fi
grep -q 'BudgetExceeded' /tmp/opencode/parity_search_budget.txt
echo "search budget OK"

echo "== search: transformer + JSON metadata + GGUF output =="
(cd "$ROOT" && "$WSPZ" search tools/examples/tiny_llama.json "1,2,3" --dim 8 --candidates 2 --max-passes 20 --out /tmp/opencode/parity_search_llama.json --json > /tmp/opencode/parity_search_llama_report.json)
(cd "$ROOT" && "$WSPZ" probe /tmp/opencode/parity_search_llama.json "1,2,3" --top-k 2 --json > /tmp/opencode/parity_search_llama_probe.json)
(cd "$ROOT" && "$WSPZ" search tools/examples/tiny_loop_mlp.json "1,0,-1" --max-passes 9 --out /tmp/opencode/parity_search_loop.gguf --quant f32 --json > /tmp/opencode/parity_search_gguf.json)
(cd "$ROOT" && "$WSPZ" probe /tmp/opencode/parity_search_loop.gguf "1,0,-1" --top-k 2 --json > /tmp/opencode/parity_search_gguf_probe.json)
"$PY" - <<'PY'
import json
r = json.load(open('/tmp/opencode/parity_search_llama_report.json'))
p = json.load(open('/tmp/opencode/parity_search_llama_probe.json'))
assert r['search']['jspace']['shape'] == [8, 8], r['search']['jspace']
assert r['search']['budget'] == {'max_passes': 20, 'passes_used': 20, 'jspace_passes': 17, 'probe_passes': 3}, r['search']['budget']
assert len(r['search']['candidates']) == 2
best = r['search']['best']
cand = next(c for c in r['search']['candidates'] if c['rank'] == best['rank'])
assert best['improvement'] > 0, best
assert p['predicted'] == cand['predicted']
assert abs(p['margin'] - cand['margin']) < 1e-6, (p['margin'], cand['margin'])
assert abs(p['entropy'] - cand['entropy']) < 1e-6
assert json.load(open('/tmp/opencode/parity_search_llama.json'))['metadata']['n_head'] == 2
print(f"search transformer OK (best rank {best['rank']}, margin {cand['margin']:.6f})")

g = json.load(open('/tmp/opencode/parity_search_gguf.json'))
m = json.load(open('/tmp/opencode/parity_search_loop.gguf.manifest.json'))
gp = json.load(open('/tmp/opencode/parity_search_gguf_probe.json'))
assert m['operator'] == 'project_out' and m['tensor'] == 'layer1.weight'
assert m['search']['goal'] == 'margin' and m['search']['rank'] == 1
assert m['result']['fingerprint'] == g['search']['best']['fingerprint']
assert m['verification']['status'] == 'not_run'
gcand = g['search']['candidates'][0]
assert gp['predicted'] == 1
assert abs(gp['margin'] - gcand['margin']) < 1e-6, (gp['margin'], gcand['margin'])
print('search GGUF + manifest OK')
PY

echo "== search: bench search suite =="
(cd "$ROOT" && "$WSPZ" bench --tasks tools/cases/search_suite.json --json > /tmp/opencode/parity_search_bench.json)
"$PY" - <<'PY'
import json
r = json.load(open('/tmp/opencode/parity_search_bench.json'))
s = r['summary']
assert s['tasks'] == 3 and s['passed'] == 3 and s['failed'] == 0 and s['errors'] == 0, s
assert s['checks'] == 14 and s['checks_passed'] == 14, s
assert all(t['status'] == 'pass' for t in r['trials'])
print('search bench suite OK (3/3 tasks, 14/14 checks)')
PY

echo "== Z5: microscope activations + logit lens =="
(cd "$ROOT" && "$WSPZ" microscope tools/examples/tiny_llama.json "1,2,3" --out /tmp/opencode/parity_lens.html --template tools/wsp/templates/microscope.html --capture behavior,logits,activations,logit_lens --top-k 3 --max-passes 1 >/dev/null)
"$PY" - <<'PY'
import json, re
h = open('/tmp/opencode/parity_lens.html', encoding='utf-8').read()
d = json.loads(re.search(r'<script id="wsp-data" type="application/json">(.*?)</script>', h, re.S).group(1))
r = d['views'][0]['result']
assert len(r['activations']) == 2, len(r['activations'])
assert len(r['logit_lens']) == 2, len(r['logit_lens'])
assert all(len(a['pre_activation']['values']) > 0 for a in r['activations'])
assert all(len(l['top_k']) == 3 for l in r['logit_lens'])
print('activations/logit lens OK')
PY

echo "== Z5: microscope A/B =="
(cd "$ROOT" && "$WSPZ" microscope tools/examples/tiny_mlp.json "1,0,-1" --compare tools/examples/tiny_mlp_edited.json --out /tmp/opencode/parity_ab.html --template tools/wsp/templates/microscope.html --top-k 2 --max-passes 2 >/dev/null)
"$PY" - <<'PY'
import json, re
h = open('/tmp/opencode/parity_ab.html', encoding='utf-8').read()
d = json.loads(re.search(r'<script id="wsp-data" type="application/json">(.*?)</script>', h, re.S).group(1))
assert d['comparison']['enabled'] is True
assert len(d['views']) == 2
assert [v['side'] for v in d['views']] == ['base', 'edited']
print('microscope A/B OK')
PY

echo "== Z5: microscope HTML =="
(cd "$ROOT" && "$WSPZ" microscope tools/examples/tiny_mlp.json "1,0,-1" --out /tmp/opencode/parity_micro.html --top-k 2 --max-passes 1 >/dev/null)
grep -q '"views"' /tmp/opencode/parity_micro.html
! grep -q '__WSP_DATA__' /tmp/opencode/parity_micro.html
echo "microscope OK"

echo "== HTML identity: Zig microscope vs Python microscope =="
(cd "$ROOT" && PYTHONPATH="$ROOT/tools" "$PY" -m wsp microscope tools/examples/tiny_mlp.json --input "1,0,-1" --out /tmp/opencode/parity_py_micro.html --top-k 2 --capture behavior,logits --max-passes 1 >/dev/null)
"$PY" - <<'PY'
import json, re
def payload(path):
    h = open(path, encoding='utf-8').read()
    return json.loads(re.search(r'<script id="wsp-data" type="application/json">(.*?)</script>', h, re.S).group(1))
py = payload('/tmp/opencode/parity_py_micro.html')
zg = payload('/tmp/opencode/parity_micro.html')
a = py['views'][0]['result']
b = zg['views'][0]['result']
assert py['model']['fingerprint'] == zg['model']['fingerprint']
assert a['behavior']['predicted'] == b['behavior']['predicted']
assert abs(a['behavior']['entropy'] - b['behavior']['entropy']) < 1e-6
assert abs(a['behavior']['margin'] - b['behavior']['margin']) < 1e-6
assert a['budget_used']['passes'] == b['budget_used']['passes']
print('html identity OK')
PY

echo "== serve smoke =="
bash tests/serve_smoke.sh

echo "ALL PARITY CHECKS PASSED"
