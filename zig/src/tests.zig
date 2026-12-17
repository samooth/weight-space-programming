const std = @import("std");

test {
    _ = @import("wsp.zig");
    _ = @import("probe.zig");
    _ = @import("gguf.zig");
    _ = @import("dequant.zig");
    _ = @import("tokenizer.zig");
    _ = @import("hooks.zig");
    _ = @import("transformer.zig");
}
