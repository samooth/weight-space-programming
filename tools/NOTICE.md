# NOTICE

`wsp.gguf` is a local-only, dependency-free port of the GGUF parser and GGML
dequantizers from CORTEX (`cortex_lab/gguf_xray.py`, and the bfloat16 decoder
from `cortex_lab/frontier_xray.py`), both MIT-licensed and written by
James Jackson:

- https://github.com/jacksonjp0311-gif/cortex-artificial-cognition

Changes in this port: HTTP range/remote loading removed (local files and
sharded GGUF directories only), WSP-style errors and data structures, and
integration with `wsp.io.TensorBundle`. The quantization layouts follow
llama.cpp/ggml conventions.

The rest of the WSP toolbench is original to the Weight-Space Programming
project.
