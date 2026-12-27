const std = @import("std");

test {
    _ = @import("wsp.zig");
    _ = @import("probe.zig");
    _ = @import("gguf.zig");
    _ = @import("dequant.zig");
    _ = @import("tokenizer.zig");
    _ = @import("matmul.zig");
    _ = @import("quantize.zig");
    _ = @import("bench.zig");
    _ = @import("search.zig");
    _ = @import("mcp.zig");
    _ = @import("serve.zig");
    _ = @import("hooks.zig");
    _ = @import("transformer.zig");
}
