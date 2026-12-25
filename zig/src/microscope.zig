//! Self-contained microscope HTML builder shared by the CLI and the server.

const std = @import("std");
const wsp = @import("wsp.zig");
const transformer = @import("transformer.zig");
const probe_mod = @import("probe.zig");
const hooks_mod = @import("hooks.zig");
const tokenizer_mod = @import("tokenizer.zig");

fn appendFmt(allocator: std.mem.Allocator, list: *std.ArrayList(u8), comptime fmt: []const u8, args: anytype) !void {
    const part = try std.fmt.allocPrint(allocator, fmt, args);
    defer allocator.free(part);
    try list.appendSlice(allocator, part);
}

const AttentionMap = struct {
    layer: usize,
    head: usize,
    rows: usize,
    cols: usize,
    values: []f32,
};

const HiddenState = struct {
    layer: usize,
    values: []f32,
};

const CaptureState = struct {
    allocator: std.mem.Allocator,
    attention_maps: std.ArrayList(AttentionMap) = .empty,
    hidden_states: std.ArrayList(HiddenState) = .empty,
    want_attention: bool = false,
    want_hidden: bool = false,

    fn onAttention(ctx: *anyopaque, event: hooks_mod.AttentionEvent) void {
        const self: *CaptureState = @ptrCast(@alignCast(ctx));
        const values = self.allocator.dupe(f32, event.values) catch return;
        self.attention_maps.append(self.allocator, .{
            .layer = event.layer_index,
            .head = event.head,
            .rows = event.rows,
            .cols = event.cols,
            .values = values,
        }) catch {};
    }

    fn onHidden(ctx: *anyopaque, event: hooks_mod.HiddenEvent) void {
        const self: *CaptureState = @ptrCast(@alignCast(ctx));
        const values = self.allocator.dupe(f32, event.values) catch return;
        self.hidden_states.append(self.allocator, .{
            .layer = event.layer_index,
            .values = values,
        }) catch {};
    }

    fn hooks(self: *CaptureState) hooks_mod.WspHooks {
        var result = hooks_mod.WspHooks{ .ctx = self };
        if (self.want_attention) result.on_attention = onAttention;
        if (self.want_hidden) result.on_hidden = onHidden;
        return result;
    }
};

fn jsonEscape(allocator: std.mem.Allocator, text: []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    for (text) |ch| switch (ch) {
        '"' => try out.appendSlice(allocator, "\\\""),
        '\\' => try out.appendSlice(allocator, "\\\\"),
        '\n' => try out.appendSlice(allocator, "\\n"),
        '\r' => try out.appendSlice(allocator, "\\r"),
        '\t' => try out.appendSlice(allocator, "\\t"),
        else => if (ch < 0x20) {
            try appendFmt(allocator, &out, "\\u{x:0>4}", .{ch});
        } else try out.append(allocator, ch),
    };
    return out.toOwnedSlice(allocator);
}

fn activationsJson(allocator: std.mem.Allocator, states: []const HiddenState, max_values: usize) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.append(allocator, '[');
    for (states, 0..) |state, si| {
        if (si > 0) try out.append(allocator, ',');
        const total = state.values.len;
        const shown = @min(total, max_values);
        try appendFmt(allocator, &out, "{{\"layer\":{d},\"name\":\"layer{d}\",\"pre_activation\":{{\"shape\":[{d}],\"values\":[", .{ state.layer, state.layer, total });
        for (0..shown) |i| {
            if (i > 0) try out.append(allocator, ',');
            const index = if (total > shown) i * total / shown else i;
            try appendFmt(allocator, &out, "{d}", .{state.values[index]});
        }
        try appendFmt(allocator, &out, "],\"sampled\":{s},\"total\":{d}}},\"post_activation\":{{\"shape\":[{d}],\"values\":[", .{ if (total > shown) "true" else "false", total, total });
        for (0..shown) |i| {
            if (i > 0) try out.append(allocator, ',');
            const index = if (total > shown) i * total / shown else i;
            try appendFmt(allocator, &out, "{d}", .{state.values[index]});
        }
        try out.appendSlice(allocator, "],\"sampled\":false}");
        var norm: f64 = 0;
        var mean: f64 = 0;
        for (state.values) |v| {
            norm += @as(f64, v) * @as(f64, v);
            mean += v;
        }
        mean /= @as(f64, @floatFromInt(@max(total, 1)));
        try appendFmt(allocator, &out, ",\"summary\":{{\"norm\":{d},\"mean\":{d},\"total\":{d}}}}}", .{ @sqrt(norm), mean, total });
    }
    try out.append(allocator, ']');
    return out.toOwnedSlice(allocator);
}

fn logitLensJson(
    allocator: std.mem.Allocator,
    bundle: *wsp.Bundle,
    config: transformer.Config,
    states: []const HiddenState,
    top_k: usize,
) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.append(allocator, '[');
    var first = true;
    for (states) |state| {
        const top = transformer.logitLens(allocator, bundle, config, state.values, top_k) catch continue;
        if (!first) try out.append(allocator, ',');
        first = false;
        try appendFmt(allocator, &out, "{{\"layer\":{d},\"top_k\":[", .{state.layer});
        for (top, 0..) |item, i| {
            if (i > 0) try out.append(allocator, ',');
            const raw_label = if (bundle.tokenizer_tokens) |tokens|
                (if (item.index < tokens.len) tokens[item.index] else "")
            else
                "";
            const label = tokenizer_mod.displayToken(allocator, raw_label) catch raw_label;
            const escaped = try jsonEscape(allocator, label);
            defer allocator.free(escaped);
            try appendFmt(allocator, &out, "{{\"index\":{d},\"label\":\"{s}\",\"logit\":{d}}}", .{ item.index, escaped, item.logit });
        }
        try out.appendSlice(allocator, "]}");
    }
    try out.append(allocator, ']');
    return out.toOwnedSlice(allocator);
}

fn extrasJson(
    allocator: std.mem.Allocator,
    bundle: *wsp.Bundle,
    capture: *CaptureState,
    want_activations: bool,
    want_logit_lens: bool,
    top_k: usize,
    max_values: usize,
) !?[]u8 {
    if (!want_activations and !want_logit_lens) return null;
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    if (want_activations) {
        const json = try activationsJson(allocator, capture.hidden_states.items, max_values);
        try out.appendSlice(allocator, ",\"activations\":");
        try out.appendSlice(allocator, json);
    }
    if (want_logit_lens and transformer.isTransformer(bundle)) {
        const config: ?transformer.Config = transformer.inferConfig(allocator, bundle) catch null;
        if (config) |cfg| {
            const json = try logitLensJson(allocator, bundle, cfg, capture.hidden_states.items, top_k);
            try out.appendSlice(allocator, ",\"logit_lens\":");
            try out.appendSlice(allocator, json);
        }
    }
    return try out.toOwnedSlice(allocator);
}

fn attentionJson(allocator: std.mem.Allocator, maps: []const AttentionMap) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.append(allocator, '[');
    for (maps, 0..) |map, m| {
        if (m > 0) try out.append(allocator, ',');
        try appendFmt(allocator, &out, "{{\"layer\":{d},\"head\":{d},\"shape\":[{d},{d}],\"downsampled\":false,\"values\":[", .{ map.layer, map.head, map.rows, map.cols });
        for (map.values, 0..) |v, i| {
            if (i > 0) try out.append(allocator, ',');
            try appendFmt(allocator, &out, "{d}", .{v});
        }
        try out.appendSlice(allocator, "],\"row_sums\":[");
        var entropy: f64 = 0;
        for (0..map.rows) |r| {
            var sum: f64 = 0;
            var row_entropy: f64 = 0;
            for (0..map.cols) |c| {
                const p = map.values[r * map.cols + c];
                sum += p;
                if (p > 0) row_entropy -= @as(f64, p) * @log(@as(f64, p));
            }
            if (r > 0) try out.append(allocator, ',');
            try appendFmt(allocator, &out, "{d}", .{sum});
            entropy += row_entropy;
        }
        try appendFmt(allocator, &out, "],\"entropy\":{d}}}", .{entropy / @as(f64, @floatFromInt(@max(map.rows, 1)))});
    }
    try out.append(allocator, ']');
    return out.toOwnedSlice(allocator);
}

fn appendMicroscopeView(
    allocator: std.mem.Allocator,
    list: *std.ArrayList(u8),
    input: []const f32,
    fp: []const u8,
    arch_json: []const u8,
    result: probe_mod.ProbeResult,
    side: []const u8,
    pair: usize,
    attention_json: ?[]const u8,
    extra_json: ?[]const u8,
) !void {
    try appendFmt(allocator, list, "{{\"id\":\"view-{d}\",\"label\":\"{s}\",\"pair\":{d},\"side\":\"{s}\",\"input\":{{\"kind\":\"vector\",\"values\":[", .{ pair, side, pair, side });
    for (input, 0..) |v, i| {
        if (i > 0) try list.append(allocator, ',');
        try appendFmt(allocator, list, "{d}", .{v});
    }
    try appendFmt(allocator, list, "]}},\"result\":{{\"model_fingerprint\":\"{s}\",\"architecture\":{s},\"behavior\":{{\"predicted\":{d},\"predicted_label\":\"{d}\",\"entropy\":{d},\"margin\":{d},\"top_k\":[", .{ fp, arch_json, result.behavior.predicted, result.behavior.predicted, result.behavior.entropy, result.behavior.margin });
    for (result.behavior.top_k, 0..) |item, i| {
        if (i > 0) try list.append(allocator, ',');
        try appendFmt(allocator, list, "{{\"index\":{d},\"label\":\"{s}\",\"logit\":{d},\"probability\":{d}}}", .{ item.index, item.label, item.logit, item.probability });
    }
    try list.appendSlice(allocator, "]},\"logits\":[");
    for (result.logits, 0..) |v, i| {
        if (i > 0) try list.append(allocator, ',');
        try appendFmt(allocator, list, "{d}", .{v});
    }
    try list.appendSlice(allocator, "],\"budget_used\":");
    try appendFmt(allocator, list, "{{\"passes\":{d},\"tokens\":{d}}}", .{ result.passes, result.tokens });
    if (attention_json) |att| {
        try list.appendSlice(allocator, ",\"attention\":");
        try list.appendSlice(allocator, att);
    }
    if (extra_json) |extra| try list.appendSlice(allocator, extra);
    try list.appendSlice(allocator, "}}");
}

pub const Captures = struct {
    attention: bool = false,
    activations: bool = false,
    logit_lens: bool = false,
};

pub const Options = struct {
    template_path: []const u8,
    title: []const u8,
    source: []const u8,
    input: []const f32,
    top_k: usize = 5,
    max_passes: ?usize = null,
    max_values: usize = 200_000,
    captures: Captures = .{},
};

/// Run the probe(s) and render the self-contained microscope page.
pub fn buildHtml(
    allocator: std.mem.Allocator,
    io: std.Io,
    bundle: *wsp.Bundle,
    compare: ?*wsp.Bundle,
    options: Options,
) ![]u8 {
    const fp = try bundle.fingerprintHex(allocator);
    const is_tf = transformer.isTransformer(bundle);
    const arch_json = if (is_tf) blk: {
        const cfg = try transformer.inferConfig(allocator, bundle);
        break :blk try std.fmt.allocPrint(
            allocator,
            "{{\"type\":\"transformer\",\"layer_count\":{d},\"hidden_dim\":{d},\"heads\":{d},\"vocab_size\":{d}}}",
            .{ cfg.n_layer, cfg.n_embd, cfg.n_head, cfg.vocab },
        );
    } else "{\"type\":\"mlp\",\"layer_count\":2}";

    const want_hidden = options.captures.activations or options.captures.logit_lens;
    var capture_state = CaptureState{
        .allocator = allocator,
        .want_attention = options.captures.attention,
        .want_hidden = want_hidden,
    };
    const result = try transformer.run(
        allocator,
        bundle,
        options.input,
        options.top_k,
        options.max_passes,
        capture_state.hooks(),
    );
    const base_attention = if (options.captures.attention)
        try attentionJson(allocator, capture_state.attention_maps.items)
    else
        null;
    const base_extra = try extrasJson(
        allocator,
        bundle,
        &capture_state,
        options.captures.activations,
        options.captures.logit_lens,
        options.top_k,
        options.max_values,
    );

    var edited_result: ?probe_mod.ProbeResult = null;
    var edited_fp: []const u8 = "";
    var edited_attention: ?[]const u8 = null;
    var edited_extra: ?[]const u8 = null;
    if (compare) |other| {
        edited_fp = try other.fingerprintHex(allocator);
        var edited_capture = CaptureState{
            .allocator = allocator,
            .want_attention = options.captures.attention,
            .want_hidden = want_hidden,
        };
        edited_result = try transformer.run(
            allocator,
            other,
            options.input,
            options.top_k,
            options.max_passes,
            edited_capture.hooks(),
        );
        edited_attention = if (options.captures.attention)
            try attentionJson(allocator, edited_capture.attention_maps.items)
        else
            null;
        edited_extra = try extrasJson(
            allocator,
            other,
            &edited_capture,
            options.captures.activations,
            options.captures.logit_lens,
            options.top_k,
            options.max_values,
        );
    }

    const view_count: usize = if (compare != null) 2 else 1;
    var payload = std.ArrayList(u8).empty;
    defer payload.deinit(allocator);
    try appendFmt(
        allocator,
        &payload,
        "{{\"tool\":\"wsp-microscope\",\"version\":\"0.1.0\",\"meta\":{{\"title\":\"{s}\",\"view_count\":{d},\"captures\":[\"behavior\",\"logits\"]}},\"model\":{{\"adapter\":\"zig\",\"fingerprint\":\"{s}\",\"source\":\"{s}\",\"architecture\":{s}}},\"budget\":{{\"top_k\":{d},\"views\":{d},\"captures\":[\"behavior\",\"logits\"]}},\"comparison\":",
        .{ options.title, view_count, fp, options.source, arch_json, options.top_k, view_count },
    );
    if (compare) |_| {
        try appendFmt(
            allocator,
            &payload,
            "{{\"enabled\":true,\"pairs\":[{{\"base\":\"view-0\",\"edited\":\"view-1\"}}],\"base_source\":\"{s}\",\"edited_source\":\"edited\"}},",
            .{options.source},
        );
    } else {
        try payload.appendSlice(allocator, "null,");
    }
    try payload.appendSlice(allocator, "\"views\":[");
    try appendMicroscopeView(
        allocator,
        &payload,
        options.input,
        fp,
        arch_json,
        result,
        if (compare != null) "base" else "input 1",
        0,
        base_attention,
        base_extra,
    );
    if (edited_result) |edited| {
        try payload.append(allocator, ',');
        try appendMicroscopeView(
            allocator,
            &payload,
            options.input,
            edited_fp,
            arch_json,
            edited,
            "edited",
            1,
            edited_attention,
            edited_extra,
        );
    }
    try payload.appendSlice(allocator, "],\"verification\":{\"status\":\"not_run\"}}");

    var embedded = std.ArrayList(u8).empty;
    defer embedded.deinit(allocator);
    for (payload.items) |ch| {
        if (ch == '<') {
            try embedded.appendSlice(allocator, "\\u003c");
        } else {
            try embedded.append(allocator, ch);
        }
    }

    const template = try std.Io.Dir.cwd().readFileAlloc(io, options.template_path, allocator, .limited(8 * 1024 * 1024));
    var page = std.ArrayList(u8).empty;
    defer page.deinit(allocator);
    var pos: usize = 0;
    while (pos < template.len) {
        if (std.mem.startsWith(u8, template[pos..], "__WSP_TITLE__")) {
            try page.appendSlice(allocator, options.title);
            pos += "__WSP_TITLE__".len;
        } else if (std.mem.startsWith(u8, template[pos..], "__WSP_DATA__")) {
            try page.appendSlice(allocator, embedded.items);
            pos += "__WSP_DATA__".len;
        } else {
            try page.append(allocator, template[pos]);
            pos += 1;
        }
    }
    return page.toOwnedSlice(allocator);
}
