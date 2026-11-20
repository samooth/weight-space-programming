//! Instrumentation hooks for WSP probes.
//!
//! Follows the `MetricHooks` pattern from zig-ai: optional function pointers
//! plus an opaque context, so two concurrent probes cannot interfere through
//! globals. Passing `.{}` (all callbacks null) has no runtime effect.

const std = @import("std");

pub const LayerEvent = struct {
    layer_index: usize,
    input_dim: usize,
    output_dim: usize,
};

pub const WspHooks = struct {
    ctx: *anyopaque = undefined,

    on_layer: ?*const fn (*anyopaque, LayerEvent, []const f32) void = null,
    on_logits: ?*const fn (*anyopaque, []const f32) void = null,

    pub fn layer(self: WspHooks, event: LayerEvent, values: []const f32) void {
        if (self.on_layer) |cb| cb(self.ctx, event, values);
    }

    pub fn logits(self: WspHooks, values: []const f32) void {
        if (self.on_logits) |cb| cb(self.ctx, values);
    }
};

test "null hooks are no-ops" {
    const hooks = WspHooks{};
    hooks.layer(.{ .layer_index = 0, .input_dim = 2, .output_dim = 3 }, &[_]f32{ 1, 2, 3 });
    hooks.logits(&[_]f32{ 1, 2 });
}
