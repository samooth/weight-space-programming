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
