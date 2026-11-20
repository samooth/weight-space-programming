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

pub const HiddenEvent = struct {
    layer_index: usize,
    values: []const f32,
};

pub const AttentionEvent = struct {
    layer_index: usize,
    head: usize,
    rows: usize,
    cols: usize,
    values: []const f32,
};

pub const WspHooks = struct {
    ctx: *anyopaque = undefined,

    on_layer: ?*const fn (*anyopaque, LayerEvent, []const f32) void = null,
    on_hidden: ?*const fn (*anyopaque, HiddenEvent) void = null,
    on_attention: ?*const fn (*anyopaque, AttentionEvent) void = null,
    on_logits: ?*const fn (*anyopaque, []const f32) void = null,

    pub fn layer(self: WspHooks, event: LayerEvent, values: []const f32) void {
        if (self.on_layer) |cb| cb(self.ctx, event, values);
    }

    pub fn hidden(self: WspHooks, event: HiddenEvent) void {
        if (self.on_hidden) |cb| cb(self.ctx, event);
    }

    pub fn attention(self: WspHooks, event: AttentionEvent) void {
        if (self.on_attention) |cb| cb(self.ctx, event);
    }

    pub fn logits(self: WspHooks, values: []const f32) void {
        if (self.on_logits) |cb| cb(self.ctx, values);
    }
};

test "null hooks are no-ops" {
    const hooks = WspHooks{};
    hooks.layer(.{ .layer_index = 0, .input_dim = 2, .output_dim = 3 }, &[_]f32{ 1, 2, 3 });
    hooks.hidden(.{ .layer_index = 0, .values = &[_]f32{ 1, 2, 3 } });
    hooks.attention(.{ .layer_index = 0, .head = 0, .rows = 2, .cols = 2, .values = &[_]f32{ 1, 0, 0, 1 } });
    hooks.logits(&[_]f32{ 1, 2 });
}

test "attention hook receives its event" {
    const Capture = struct { called: usize = 0 };
    const on_attention = struct {
        fn go(ctx: *anyopaque, event: AttentionEvent) void {
            _ = event;
            const c: *Capture = @ptrCast(@alignCast(ctx));
            c.called += 1;
        }
    }.go;
    var capture = Capture{};
    const hooks = WspHooks{ .ctx = &capture, .on_attention = on_attention };
    hooks.attention(.{ .layer_index = 3, .head = 1, .rows = 2, .cols = 2, .values = &[_]f32{ 0.5, 0.5, 0.5, 0.5 } });
    try std.testing.expectEqual(@as(usize, 1), capture.called);
}
