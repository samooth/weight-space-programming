#!/usr/bin/env bash
# Smoke test for `wspz serve` (stdlib HTTP server).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT/zig"
zig build >/dev/null

PORT="${WSP_SERVE_PORT:-7893}"
TOKEN="smoketoken"
OUT="$(mktemp -d)"
LOG="$(mktemp)"
"$ROOT/zig/zig-out/bin/wspz" serve \
  --allow-root "$ROOT" --output-root "$OUT" \
  --template "$ROOT/tools/wsp/templates/microscope.html" \
  --port "$PORT" --csrf-token "$TOKEN" >"$LOG" 2>&1 &
PID=$!
trap 'kill "$PID" 2>/dev/null || true; rm -rf "$OUT" "$LOG"' EXIT

for _ in $(seq 1 50); do
  if curl -sf "http://127.0.0.1:$PORT/api/health" >/dev/null 2>&1; then break; fi
  sleep 0.1
done

fail() { echo "FAIL: $1" >&2; exit 1; }

health=$(curl -sf "http://127.0.0.1:$PORT/api/health") || fail "health endpoint"
echo "$health" | grep -q '"status":"ok"' || fail "health payload: $health"

csrf=$(curl -sf "http://127.0.0.1:$PORT/api/csrf")
echo "$csrf" | grep -q "$TOKEN" || fail "csrf payload: $csrf"

code=$(curl -s -o /dev/null -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/api/probe" -H 'content-type: application/json' -d '{}')
[ "$code" = "403" ] || fail "POST without CSRF should be 403, got $code"

probe=$(curl -sf -X POST "http://127.0.0.1:$PORT/api/probe" \
  -H 'content-type: application/json' -H "x-csrf-token: $TOKEN" \
  -d '{"root":0,"path":"tools/examples/tiny_mlp.json","input":[1,2,3],"top_k":2,"max_passes":1}')
echo "$probe" | grep -q '"passes":1' || fail "probe payload: $probe"

code=$(curl -s -o /dev/null -w '%{http_code}' \
  "http://127.0.0.1:$PORT/api/tensor?root=0&path=../../../etc/passwd&name=x")
[ "$code" = "403" ] || fail "path escape should be 403, got $code"

micro=$(curl -sf -X POST "http://127.0.0.1:$PORT/api/microscope" \
  -H 'content-type: application/json' -H "x-csrf-token: $TOKEN" \
  -d '{"root":0,"path":"tools/examples/tiny_mlp.json","input":[1,2,3],"top_k":2,"max_passes":1,"capture":"behavior,logits"}')
echo "$micro" | grep -q '"url":"/files?path=labs/microscope_' || fail "microscope payload: $micro"
page_url=$(echo "$micro" | sed -E 's/.*"url":"([^"]+)".*/\1/')
page=$(curl -sf "http://127.0.0.1:$PORT$page_url") || fail "microscope page not served"
case "$page" in *'id="wsp-data"'*) ;; *) fail "microscope page not served" ;; esac
case "$page" in *'"tool":"wsp-microscope"'*) ;; *) fail "microscope page payload missing" ;; esac
# A/B through the API
micro_ab=$(curl -sf -X POST "http://127.0.0.1:$PORT/api/microscope" \
  -H 'content-type: application/json' -H "x-csrf-token: $TOKEN" \
  -d '{"root":0,"path":"tools/examples/tiny_mlp.json","compare":{"root":0,"path":"tools/examples/tiny_mlp.json"},"input":[1,2,3],"top_k":2,"max_passes":1,"capture":"attention,activations,logit_lens"}')
echo "$micro_ab" | grep -q '"views":2' || fail "microscope A/B views: $micro_ab"


stream=$(curl -sf -N -X POST "http://127.0.0.1:$PORT/api/compare/stream" \
  -H 'content-type: application/json' -H "x-csrf-token: $TOKEN" \
  -d '{"base":{"root":0,"path":"tools/examples/tiny_mlp.json"},"edited":{"root":0,"path":"tools/examples/tiny_mlp_edited.json"},"input":[1,2,3],"top_k":2,"max_passes":1}')
for event in start base edited delta done; do
  echo "$stream" | grep -q "event: $event" || fail "missing SSE event $event"
done

echo "serve smoke OK"
