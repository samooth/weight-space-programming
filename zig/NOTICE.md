# NOTICE

The `zig-native` branch is an independent implementation written for the WSP
project. Its design was informed by the public MIT-licensed project
[`samooth/zig-ai`](https://github.com/samooth/zig-ai), in particular its
Zig 0.16 build conventions, GGUF-oriented architecture and the
`MetricHooks` instrumentation pattern in `src/engine_api/contract.zig`.

No source code from `zig-ai` is vendored in this branch. No third-party Zig
packages are declared: `build.zig.zon` has `.dependencies = .{}`.

The WSP Python implementation in `tools/` remains the reference oracle for
parity tests (`zig/tests/parity.sh`).

`zig/src/dequant.zig` ports the self-contained GGML CPU dequantizers from
zig-ai (`src/loader/gguf.zig`, MIT), by the same author:
https://github.com/samooth/zig-ai
Only the dequantizers that need no external lookup grids are included
(F32/F16/BF16/F64, I8/I16/I32/I64, Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1,
Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_K, MXFP4 and NVFP4); IQ-family types are omitted.

`zig/src/tokenizer/` (``bpe.zig``, ``unicode.zig``, ``unicode_data.zig``) is
ported from zig-ai's tokenizer (MIT), by the same author:
https://github.com/samooth/zig-ai
The GGUF adapter (``zig/src/tokenizer.zig``) is WSP-specific.
