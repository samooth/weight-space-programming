# `wspz` — WSP engine in Zig

Experimental, dependency-free engine for the WSP toolbench: reads weights,
runs transformers and generates text without Python, PyTorch or transformers.

Full design notes: [`../docs/19-rama-zig.md`](../docs/19-rama-zig.md).
Attribution for ported code: [`NOTICE.md`](NOTICE.md).

## Requirements

- Zig 0.16 or 0.17
- No external Zig packages (`.dependencies = .{}` in `build.zig.zon`)

## Build and test

```bash
cd zig
zig build                 # binary at zig-out/bin/wspz
zig build test            # unit tests
bash tests/parity.sh      # parity against the Python reference
```

The parity script uses the Python toolbench as the oracle and needs a working
Python with NumPy. Some checks are skipped when the optional local models are
absent.

## Commands

```bash
wspz info MODEL.gguf                  # GGUF header, tensor table, quant profile
wspz fingerprint MODEL.gguf           # SHA-256 identical to the Python tool
wspz inspect MODEL.gguf               # norm, mean, std, sparsity per tensor
wspz diff A B                         # changed params and delta norm
wspz audit MODEL --against hashes.json
wspz probe MODEL "1,2,3" --json        # forward pass, logits, behavior
wspz probe MODEL --text "Once upon a time" -n 0
wspz tokenize MODEL --text "hola"      # ids
wspz detokenize MODEL --ids 1,2,3
wspz generate MODEL --text "Once upon a time" -n 16 \
  --temperature 0.6 --top-k-sample 40 --seed 3 \
  --compare OTHER.gguf --out page.html
wspz edit MODEL --op rank1 --tensor blk.0.attn_q.weight \
  --u 1,0 --v 0,1 --strength 0.5 --out edited.gguf
wspz jspace MODEL "1,2,3" --suggest 3  # local sensitivity directions
wspz search MODEL "1,0,-1" --goal margin --max-passes 9 \
  --out edited.json --json             # jspace -> project_out -> bounded probe
wspz microscope MODEL "1,2,3" --out page.html
wspz bench --tasks ../tools/cases/search_suite.json
wspz mcp --allow-root ../tools/examples            # MCP stdio server
wspz serve --allow-root ../tools/examples --port 8765
```

Inputs can be GGUF (single file or sharded directory) or the WSP JSON bundle
format. `edit`/`search --out *.gguf` also write `*.gguf.manifest.json` with
`verification.status = "not_run"`; JSON outputs preserve model metadata
(`n_head`, `n_ctx`, `rope_theta`, ...). `search` enforces its total
`--max-passes` budget (base probe + Jacobian + candidate probes) and never
mutates the input file.

## Architectures

- **Dense transformer**: GPT-2 style IR + Llama/Qwen (RoPE, RMSNorm, GQA,
  SwiGLU), arbitrary `head_dim`.
- **MoE (`qwen3moe`)**: router `ffn_gate_inp` + top-k experts
  (`ffn_{gate,up,down}_exps`) in both full and incremental paths. `probe --json`
  on an MoE model also emits per-layer `router` selections
  (`experts` + softmax `weights`, last token), useful for microscope/bench
  inspection. Validated with `loggenix-moe-0.4B` and the deterministic
  `tools/examples/tiny_moe.json` fixture (`zig/tests/parity.sh`).
- **Qwen3.5 hybrid** (`qwen35`): per-layer dispatch between Gated DeltaNet
  (SSM: `attn_qkv`/`attn_gate`/`ssm_*`, causal conv1d + delta-rule recurrence)
  and GQA full-attention blocks (fused Q+G projection, Q/K RMS norm, partial
  RoPE via `rope.dimension_count`). `probe`/`generate` smoke-tested with
  `Qwen3.5-0.8B-Q8_0.gguf` (24 layers: 18 SSM + 6 GQA). `generate` uses the
  full-forward path for SSM models (no incremental SSM KV state yet).

## Layout

```text
build.zig, build.zig.zon   build definition (no dependencies)
src/main.zig              CLI
src/wsp.zig               bundles, SHA-256 fingerprint, GGUF/JSON loading+writes
src/gguf.zig              GGUF v2/v3 reader/writer, tensor data bridge
src/dequant.zig           GGML CPU dequantizers (F32/F16/BF16/Q4_K/Q6_K/Q8_0/...)
src/quantize.zig          Q8_0 / Q4_K quantization for GGUF output
src/matmul.zig            portable vectorized matmul
src/transformer.zig       transformer forward, KV cache, sampling, jspace, generation
src/probe.zig             MLP forward, softmax, behavior, Jacobian
src/hooks.zig             WspHooks instrumentation (ctx + optional callbacks)
src/tokenizer.zig         GGUF vocabulary adapter
src/tokenizer/            byte-level BPE + Unicode pre-tokenization
src/search.zig            bounded direction search (jspace -> project_out -> probe)
src/microscope.zig        microscope payload + A/B comparison
src/ab_page.zig           self-contained A/B generation HTML
src/bench.zig             JSON task suites (diff/probe/search)
src/mcp.zig               MCP stdio JSON-RPC server
src/serve.zig             localhost HTTP/SSE workbench
src/safe_path.zig         path allowlist helper
tests/parity.sh           Zig vs Python parity checks
tests/serve_smoke.sh      serve smoke test
```

## Principles

- CPU first; no GPU dependency.
- No training: forward passes only, bounded by `--max-passes`.
- Local files only: no downloads, no remote code.
- Results are intervention effects, not proof of causation.
