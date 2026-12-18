const std = @import("std");
const wsp = @import("wsp.zig");
const probe_mod = @import("probe.zig");
const gguf = @import("gguf.zig");
const hooks_mod = @import("hooks.zig");
const transformer = @import("transformer.zig");
const tokenizer_mod = @import("tokenizer.zig");
const ab_page = @import("ab_page.zig");
const bench_mod = @import("bench.zig");
const mcp_mod = @import("mcp.zig");
const serve_mod = @import("serve.zig");

fn writeOut(io: std.Io, text: []const u8) !void {
    std.Io.File.stdout().writeStreamingAll(io, text) catch |err| switch (err) {
        error.BrokenPipe => return,
        else => return err,
    };
}

fn writeErr(io: std.Io, text: []const u8) !void {
    try std.Io.File.stderr().writeStreamingAll(io, text);
}

fn flagValue(args: []const []const u8, name: []const u8) ?[]const u8 {
    for (args, 0..) |a, i| {
        if (std.mem.eql(u8, a, name) and i + 1 < args.len) return args[i + 1];
    }
    return null;
}

fn hasFlag(args: []const []const u8, name: []const u8) bool {
    for (args) |a| if (std.mem.eql(u8, a, name)) return true;
    return false;
}

fn parseVector(allocator: std.mem.Allocator, text: []const u8) ![]f32 {
    const wide = try parseVectorF64(allocator, text);
    const out = try allocator.alloc(f32, wide.len);
    for (wide, 0..) |v, i| out[i] = @floatCast(v);
    return out;
}

fn parseVectorF64(allocator: std.mem.Allocator, text: []const u8) ![]f64 {
    var out = std.ArrayList(f64).empty;
    var it = std.mem.splitScalar(u8, text, ',');
    while (it.next()) |part| {
        const cleaned = std.mem.trim(u8, part, " \t[]\n");
        if (cleaned.len == 0) continue;
        try out.append(allocator, try std.fmt.parseFloat(f64, cleaned));
    }
    return out.toOwnedSlice(allocator);
}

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
    try appendFmt(allocator, list, "]}},\"result\":{{\"model_fingerprint\":\"{s}\",\"architecture\":{{\"type\":\"mlp\"}},\"behavior\":{{\"predicted\":{d},\"predicted_label\":\"{d}\",\"entropy\":{d},\"margin\":{d},\"top_k\":[", .{ fp, result.behavior.predicted, result.behavior.predicted, result.behavior.entropy, result.behavior.margin });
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

fn commandUsage(cmd: []const u8) ?[]const u8 {
    const entries = [_][2][]const u8{
        .{ "info", "wspz info FILE.gguf" },
        .{ "fingerprint", "wspz fingerprint FILE" },
        .{ "manifest", "wspz manifest FILE" },
        .{ "inspect", "wspz inspect FILE" },
        .{ "diff", "wspz diff A B" },
        .{ "audit", "wspz audit FILE --against MANIFEST" },
        .{ "probe", "wspz probe FILE INPUT|--text TEXT [--top-k N] [--max-passes N] [--json]" },
        .{ "tokenize", "wspz tokenize FILE --text TEXT" },
        .{ "detokenize", "wspz detokenize FILE --ids IDS" },
        .{ "generate", "wspz generate FILE (--ids IDS|--text TEXT) [-n N] [--temperature T] [--top-k-sample K] [--top-p P] [--min-p P] [--repetition-penalty R] [--kv-quant q8_0] [--seed S] [--compare OTHER] [--out PAGE]" },
        .{ "edit", "wspz edit FILE --op OP --tensor NAME --out OUT [--other FILE] [--alpha F|--tensors NAMES] [--quant f32|q8_0|q4_k]" },
        .{ "jspace", "wspz jspace FILE INPUT|--text TEXT [--suggest N] [--dim N] [--max-passes N]" },
        .{ "microscope", "wspz microscope FILE INPUT [--compare OTHER] --out PAGE [--template FILE]" },
        .{ "bench", "wspz bench [--tasks SUITE.json] [--reveal-hidden] [--json]" },
        .{ "mcp", "wspz mcp --allow-root DIR [--allow-root DIR]... [--allow-any]" },
        .{ "serve", "wspz serve --allow-root DIR [--output-root DIR] [--host H] [--port P] [--csrf-token T]" },
    };
    for (entries) |entry| {
        if (std.mem.eql(u8, cmd, entry[0])) return entry[1];
    }
    return null;
}

fn loadAny(io: std.Io, allocator: std.mem.Allocator, path: []const u8) !wsp.Bundle {
    return wsp.loadAny(io, allocator, path);
}

fn decodeTokens(allocator: std.mem.Allocator, bundle: *wsp.Bundle, tokens: []const usize) ![]u8 {
    const ids = try allocator.alloc(u32, tokens.len);
    defer allocator.free(ids);
    for (tokens, 0..) |token, i| ids[i] = @intCast(token);
    return tokenizer_mod.decode(allocator, bundle, ids);
}

fn runProbeHooks(
    allocator: std.mem.Allocator,
    bundle: *wsp.Bundle,
    input: []const f32,
    top_k: usize,
    max_passes: ?usize,
    hooks: hooks_mod.WspHooks,
) !probe_mod.ProbeResult {
    return transformer.run(allocator, bundle, input, top_k, max_passes, hooks);
}

fn runProbe(
    allocator: std.mem.Allocator,
    bundle: *wsp.Bundle,
    input: []const f32,
    top_k: usize,
    max_passes: ?usize,
) !probe_mod.ProbeResult {
    return runProbeHooks(allocator, bundle, input, top_k, max_passes, .{});
}

fn appendFmtTo(io: std.Io, allocator: std.mem.Allocator, comptime fmt: []const u8, args: anytype) !void {
    const text = try std.fmt.allocPrint(allocator, fmt, args);
    defer allocator.free(text);
    try writeOut(io, text);
}

fn require(args: []const []const u8, index: usize, io: std.Io, usage: []const u8) ![]const u8 {
    if (index >= args.len) {
        try writeErr(io, usage);
        std.process.exit(2);
    }
    return args[index];
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const allocator = init.arena.allocator();
    const args = try init.minimal.args.toSlice(allocator);
    if (args.len < 2) {
        try writeErr(io, "usage: wspz <command> [args]\n");
        std.process.exit(2);
    }
    const cmd = args[1];

    if (args.len >= 3 and (std.mem.eql(u8, args[2], "--help") or std.mem.eql(u8, args[2], "-h"))) {
        if (commandUsage(cmd)) |usage| {
            try writeOut(io, usage);
            try writeOut(io, "\n");
            return;
        }
    }

    if (std.mem.eql(u8, cmd, "--help") or std.mem.eql(u8, cmd, "-h")) {
        try writeOut(
            io,
            "wspz commands:\n" ++
                "  info FILE.gguf | fingerprint FILE | manifest FILE | inspect FILE\n" ++
                "  diff A B | audit FILE --against MANIFEST\n" ++
                "  probe FILE INPUT|--text TEXT [--top-k N] [--max-passes N]\n" ++
                "  tokenize FILE --text TEXT | detokenize FILE --ids IDS\n" ++
                "  generate FILE (--ids IDS|--text TEXT) [-n N] [--max-passes N]\n" ++
                "           [--temperature T] [--top-k-sample K] [--top-p P] [--min-p P] [--repetition-penalty R] [--kv-quant q8_0] [--seed S] [--compare OTHER] [--out PAGE]\n" ++
                "  jspace FILE INPUT\n" ++
                "  edit FILE --op scale|prune|rank1|project_out|merge|graft --tensor NAME --out OUT\n" ++
                "           (merge/graft use --other FILE [--alpha F|--tensors NAMES])\n" ++
                "  microscope FILE INPUT --out page.html\n" ++
                "  bench [--tasks SUITE.json] [--reveal-hidden] [--json]\n" ++
                "  mcp --allow-root DIR   (stdio JSON-RPC MCP server)\n" ++
                "  serve --allow-root DIR [--port P]  (localhost HTTP workbench)\n",
        );
        return;
    }

    if (std.mem.eql(u8, cmd, "info")) {
        const path = try require(args, 2, io, "usage: wspz info FILE.gguf\n");
        const data = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(2 * 1024 * 1024 * 1024));
        var info = try gguf.readInfo(allocator, data);
        defer gguf.freeInfo(allocator, &info);
        const head = try std.fmt.allocPrint(allocator, "GGUF version={d} metadata={d} tensors={d}\n", .{ info.version, info.metadata_count, info.tensors.items.len });
        try writeOut(io, head);
        for (info.tensors.items) |t| {
            var name = std.ArrayList(u8).empty;
            defer name.deinit(allocator);
            try name.appendSlice(allocator, t.name);
            try name.appendSlice(allocator, " shape=[");
            for (t.dims, 0..) |d, i| {
                if (i > 0) try name.appendSlice(allocator, ",");
                const part = try std.fmt.allocPrint(allocator, "{d}", .{d});
                defer allocator.free(part);
                try name.appendSlice(allocator, part);
            }
            const line = try std.fmt.allocPrint(allocator, "{s}] dtype={d}\n", .{ name.items, t.dtype });
            try writeOut(io, line);
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "fingerprint") or std.mem.eql(u8, cmd, "manifest")) {
        const path = try require(args, 2, io, "usage: wspz fingerprint FILE\n");
        var bundle = try loadAny(io, allocator, path);
        defer bundle.deinit();
        const fp = try bundle.fingerprintHex(allocator);
        if (std.mem.eql(u8, cmd, "fingerprint")) {
            const line = try std.fmt.allocPrint(allocator, "{s}\n", .{fp});
            try writeOut(io, line);
        } else {
            const line = try std.fmt.allocPrint(
                allocator,
                "{{\"source\":\"{s}\",\"tensor_count\":{d},\"total_parameters\":{d},\"fingerprint\":\"{s}\"}}\n",
                .{ path, bundle.tensors.items.len, bundle.totalParameters(), fp },
            );
            try writeOut(io, line);
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "inspect")) {
        const path = try require(args, 2, io, "usage: wspz inspect FILE\n");
        var bundle = try loadAny(io, allocator, path);
        defer bundle.deinit();
        for (bundle.tensors.items) |t| {
            const s = t.stats();
            const shape = try t.shapeString(allocator);
            defer allocator.free(shape);
            const line = try std.fmt.allocPrint(
                allocator,
                "{s} shape={s} params={d} norm={d:.6} mean={d:.6} std={d:.6} sparsity={d:.6}\n",
                .{ t.name, shape, t.numel(), s.l2_norm, s.mean, s.std, s.sparsity },
            );
            try writeOut(io, line);
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "diff")) {
        const a_path = try require(args, 2, io, "usage: wspz diff A B\n");
        const b_path = try require(args, 3, io, "usage: wspz diff A B\n");
        var a = try loadAny(io, allocator, a_path);
        defer a.deinit();
        var b = try loadAny(io, allocator, b_path);
        defer b.deinit();
        const line = try std.fmt.allocPrint(allocator, "tool=wspz diff source={s} edited={s}\n", .{ a_path, b_path });
        try writeOut(io, line);
        for (a.tensors.items) |*ta| {
            const tb = b.get(ta.name) orelse continue;
            var changed: usize = 0;
            var sum_sq: f64 = 0;
            for (ta.values, tb.values) |x, y| {
                const d = @as(f64, x) - @as(f64, y);
                if (d != 0) changed += 1;
                sum_sq += d * d;
            }
            const row = try std.fmt.allocPrint(
                allocator,
                "{s} changed_params={d} delta_norm={d:.6}\n",
                .{ ta.name, changed, @sqrt(sum_sq) },
            );
            try writeOut(io, row);
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "audit")) {
        const path = try require(args, 2, io, "usage: wspz audit FILE --against MANIFEST\n");
        const against = flagValue(args, "--against") orelse {
            try writeErr(io, "--against is required\n");
            std.process.exit(2);
        };
        var bundle = try loadAny(io, allocator, path);
        defer bundle.deinit();
        const data = try std.Io.Dir.cwd().readFileAlloc(io, against, allocator, .limited(64 * 1024 * 1024));
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, data, .{});
        defer parsed.deinit();
        const obj = switch (parsed.value) {
            .object => |o| o,
            else => return error.InvalidManifest,
        };
        const list = switch (obj.get("tensors") orelse return error.InvalidManifest) {
            .array => |a| a,
            else => return error.InvalidManifest,
        };
        var modified: usize = 0;
        for (list.items) |item| {
            const io_obj = switch (item) {
                .object => |o| o,
                else => continue,
            };
            const name_v = io_obj.get("name") orelse continue;
            const name = switch (name_v) {
                .string => |s| s,
                else => continue,
            };
            const expected_v = io_obj.get("sha256_bytes") orelse io_obj.get("sha256") orelse continue;
            const expected = switch (expected_v) {
                .string => |s| s,
                else => continue,
            };
            const actual = (try bundle.tensorByteHashHex(allocator, name)) orelse {
                const row = try std.fmt.allocPrint(allocator, "removed {s}\n", .{name});
                try writeOut(io, row);
                modified += 1;
                continue;
            };
            if (!std.mem.eql(u8, actual, expected)) {
                const row = try std.fmt.allocPrint(allocator, "modified {s}\n", .{name});
                try writeOut(io, row);
                modified += 1;
            }
        }
        const summary = try std.fmt.allocPrint(allocator, "status={s} modified={d}\n", .{ if (modified == 0) "pass" else "fail", modified });
        try writeOut(io, summary);
        return;
    }

    if (std.mem.eql(u8, cmd, "probe")) {
        const path = try require(args, 2, io, "usage: wspz probe FILE INPUT\n");
        const input_text = try require(args, 3, io, "usage: wspz probe FILE INPUT\n");
        const top_k = if (flagValue(args, "--top-k")) |v| try std.fmt.parseInt(usize, v, 10) else 5;
        const max_passes = if (flagValue(args, "--max-passes")) |v| try std.fmt.parseInt(usize, v, 10) else null;
        var bundle = try loadAny(io, allocator, path);
        defer bundle.deinit();
        const input: []f32 = if (flagValue(args, "--text")) |text| blk: {
            const ids = tokenizer_mod.encode(allocator, &bundle, text) catch |err| {
                const msg = try std.fmt.allocPrint(allocator, "tokenizer failed: {s}\n", .{@errorName(err)});
                try writeErr(io, msg);
                std.process.exit(2);
            };
            const as_f32 = try allocator.alloc(f32, ids.len);
            for (ids, 0..) |id, i| as_f32[i] = @floatFromInt(id);
            break :blk as_f32;
        } else try parseVector(allocator, input_text);
        const result = runProbe(allocator, &bundle, input, top_k, max_passes) catch |err| {
            const msg = try std.fmt.allocPrint(allocator, "probe failed: {s}\n", .{@errorName(err)});
            try writeErr(io, msg);
            std.process.exit(2);
        };
        if (hasFlag(args, "--json")) {
            var payload = std.ArrayList(u8).empty;
            defer payload.deinit(allocator);
            try payload.appendSlice(allocator, "{\"logits\":[");
            for (result.logits, 0..) |v, i| {
                if (i > 0) try payload.append(allocator, ',');
                try appendFmt(allocator, &payload, "{d}", .{v});
            }
            try appendFmt(allocator, &payload, "],\"predicted\":{d},\"entropy\":{d},\"margin\":{d},\"passes\":{d},\"tokens\":{d}}}", .{ result.behavior.predicted, result.behavior.entropy, result.behavior.margin, result.passes, result.tokens });
            try writeOut(io, payload.items);
            try writeOut(io, "\n");
        } else {
            const line = try std.fmt.allocPrint(
                allocator,
                "prediction={d} entropy={d:.6} margin={d:.6} passes={d} tokens={d} top=[{s} {d:.6}]\n",
                .{ result.behavior.predicted, result.behavior.entropy, result.behavior.margin, result.passes, result.tokens, result.behavior.top_k[0].label, result.behavior.top_k[0].probability },
            );
            try writeOut(io, line);
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "microscope")) {
        const path = try require(args, 2, io, "usage: wspz microscope FILE INPUT --out OUT\n");
        const input_text = try require(args, 3, io, "usage: wspz microscope FILE INPUT --out OUT\n");
        const out_path = flagValue(args, "--out") orelse {
            try writeErr(io, "--out required\n");
            std.process.exit(2);
        };
        const template_path = flagValue(args, "--template") orelse "tools/wsp/templates/microscope.html";
        const title = flagValue(args, "--title") orelse "WSP Microscope (Zig)";
        const top_k = if (flagValue(args, "--top-k")) |v| try std.fmt.parseInt(usize, v, 10) else 5;
        const max_passes = if (flagValue(args, "--max-passes")) |v| try std.fmt.parseInt(usize, v, 10) else null;

        const capture = flagValue(args, "--capture") orelse "behavior,logits";
        const want_attention = std.mem.indexOf(u8, capture, "attention") != null;
        const want_activations = std.mem.indexOf(u8, capture, "activations") != null;
        const want_logit_lens = std.mem.indexOf(u8, capture, "logit_lens") != null;
        const max_values = if (flagValue(args, "--max-capture-elements")) |v| try std.fmt.parseInt(usize, v, 10) else 200_000;

        const input = try parseVector(allocator, input_text);
        var bundle = try loadAny(io, allocator, path);
        defer bundle.deinit();
        const fp = try bundle.fingerprintHex(allocator);
        const is_tf = transformer.isTransformer(&bundle);
        const arch_json = if (is_tf) blk: {
            const cfg = try transformer.inferConfig(allocator, &bundle);
            break :blk try std.fmt.allocPrint(allocator, "{{\"type\":\"transformer\",\"layer_count\":{d},\"hidden_dim\":{d},\"heads\":{d},\"vocab_size\":{d}}}", .{ cfg.n_layer, cfg.n_embd, cfg.n_head, cfg.vocab });
        } else "{\"type\":\"mlp\",\"layer_count\":2}";
        var capture_state = CaptureState{
            .allocator = allocator,
            .want_attention = want_attention,
            .want_hidden = want_activations or want_logit_lens,
        };
        const result = try runProbeHooks(allocator, &bundle, input, top_k, max_passes, capture_state.hooks());
        const base_attention = if (want_attention) try attentionJson(allocator, capture_state.attention_maps.items) else null;
        const base_extra = try extrasJson(allocator, &bundle, &capture_state, want_activations, want_logit_lens, top_k, max_values);

        const compare_path = flagValue(args, "--compare");
        var edited_bundle: ?wsp.Bundle = null;
        var edited_result: ?probe_mod.ProbeResult = null;
        var edited_fp: []const u8 = "";
        var edited_attention: ?[]const u8 = null;
        var edited_extra: ?[]const u8 = null;
        if (compare_path) |cp| {
            edited_bundle = try loadAny(io, allocator, cp);
            edited_fp = try edited_bundle.?.fingerprintHex(allocator);
            var edited_capture = CaptureState{
                .allocator = allocator,
                .want_attention = want_attention,
                .want_hidden = want_activations or want_logit_lens,
            };
            edited_result = try runProbeHooks(allocator, &edited_bundle.?, input, top_k, max_passes, edited_capture.hooks());
            edited_attention = if (want_attention) try attentionJson(allocator, edited_capture.attention_maps.items) else null;
            edited_extra = try extrasJson(allocator, &edited_bundle.?, &edited_capture, want_activations, want_logit_lens, top_k, max_values);
        }
        defer if (edited_bundle) |*b| b.deinit();

        const view_count: usize = if (compare_path != null) 2 else 1;
        var payload = std.ArrayList(u8).empty;
        defer payload.deinit(allocator);
        try appendFmt(allocator, &payload, "{{\"tool\":\"wsp-microscope\",\"version\":\"0.1.0\",\"meta\":{{\"title\":\"{s}\",\"view_count\":{d},\"captures\":[\"behavior\",\"logits\"]}},\"model\":{{\"adapter\":\"zig\",\"fingerprint\":\"{s}\",\"source\":\"{s}\",\"architecture\":{s}}},\"budget\":{{\"top_k\":{d},\"views\":{d},\"captures\":[\"behavior\",\"logits\"]}},\"comparison\":", .{ title, view_count, fp, path, arch_json, top_k, view_count });
        if (compare_path) |cp| {
            try appendFmt(allocator, &payload, "{{\"enabled\":true,\"pairs\":[{{\"base\":\"view-0\",\"edited\":\"view-1\"}}],\"base_source\":\"{s}\",\"edited_source\":\"{s}\"}},", .{ path, cp });
        } else {
            try payload.appendSlice(allocator, "null,");
        }
        try payload.appendSlice(allocator, "\"views\":[");
        try appendMicroscopeView(allocator, &payload, input, fp, result, if (compare_path != null) "base" else "input 1", 0, base_attention, base_extra);
        if (edited_result) |er| {
            try payload.append(allocator, ',');
            try appendMicroscopeView(allocator, &payload, input, edited_fp, er, "edited", 1, edited_attention, edited_extra);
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

        const template = try std.Io.Dir.cwd().readFileAlloc(io, template_path, allocator, .limited(8 * 1024 * 1024));
        var page = std.ArrayList(u8).empty;
        defer page.deinit(allocator);
        var pos: usize = 0;
        while (pos < template.len) {
            if (std.mem.startsWith(u8, template[pos..], "__WSP_TITLE__")) {
                try page.appendSlice(allocator, title);
                pos += "__WSP_TITLE__".len;
            } else if (std.mem.startsWith(u8, template[pos..], "__WSP_DATA__")) {
                try page.appendSlice(allocator, embedded.items);
                pos += "__WSP_DATA__".len;
            } else {
                try page.append(allocator, template[pos]);
                pos += 1;
            }
        }
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = out_path, .data = page.items });
        const line = try std.fmt.allocPrint(allocator, "wrote {s}\n", .{out_path});
        try writeOut(io, line);
        return;
    }

    if (std.mem.eql(u8, cmd, "generate")) {
        const path = try require(args, 2, io, "usage: wspz generate FILE (--ids IDS|--text TEXT) [-n N]\n");
        var bundle = try loadAny(io, allocator, path);
        defer bundle.deinit();
        var prompt = std.ArrayList(usize).empty;
        defer prompt.deinit(allocator);
        if (flagValue(args, "--text")) |text| {
            const ids = try tokenizer_mod.encode(allocator, &bundle, text);
            for (ids) |id| try prompt.append(allocator, id);
        } else if (flagValue(args, "--ids")) |raw| {
            var it = std.mem.splitScalar(u8, raw, ',');
            while (it.next()) |part| {
                const cleaned = std.mem.trim(u8, part, " \t");
                if (cleaned.len == 0) continue;
                try prompt.append(allocator, try std.fmt.parseInt(usize, cleaned, 10));
            }
        } else {
            try writeErr(io, "--ids or --text required\n");
            std.process.exit(2);
        }
        const n_new = if (flagValue(args, "-n")) |v| try std.fmt.parseInt(usize, v, 10) else if (flagValue(args, "--max-new-tokens")) |v| try std.fmt.parseInt(usize, v, 10) else 8;
        const max_passes = if (flagValue(args, "--max-passes")) |v| try std.fmt.parseInt(usize, v, 10) else null;
        const sampling: transformer.Sampling = .{
            .temperature = if (flagValue(args, "--temperature")) |v| try std.fmt.parseFloat(f32, v) else 0,
            .top_k = if (flagValue(args, "--top-k-sample")) |v| try std.fmt.parseInt(usize, v, 10) else 0,
            .top_p = if (flagValue(args, "--top-p")) |v| try std.fmt.parseFloat(f32, v) else 1.0,
            .min_p = if (flagValue(args, "--min-p")) |v| try std.fmt.parseFloat(f32, v) else 0.0,
            .repetition_penalty = if (flagValue(args, "--repetition-penalty")) |v| try std.fmt.parseFloat(f32, v) else 1.0,
            .kv_dtype = if (flagValue(args, "--kv-quant")) |v|
                (if (std.mem.eql(u8, v, "q8_0")) .q8_0 else .f32)
            else
                .f32,
            .seed = if (flagValue(args, "--seed")) |v| try std.fmt.parseInt(u64, v, 10) else 0,
        };
        const base = transformer.generate(allocator, &bundle, prompt.items, n_new, max_passes, sampling) catch |err| {
            const msg = try std.fmt.allocPrint(allocator, "generate failed: {s}\n", .{@errorName(err)});
            try writeErr(io, msg);
            std.process.exit(2);
        };
        const base_text = decodeTokens(allocator, &bundle, base.tokens) catch "";

        const compare_path = flagValue(args, "--compare");
        var edited_bundle: ?wsp.Bundle = null;
        defer if (edited_bundle) |*b| b.deinit();
        var edited: ?transformer.GenerateResult = null;
        var edited_text: []const u8 = "";
        if (compare_path) |cp| {
            edited_bundle = try loadAny(io, allocator, cp);
            edited = transformer.generate(allocator, &edited_bundle.?, prompt.items, n_new, max_passes, sampling) catch |err| {
                const msg = try std.fmt.allocPrint(allocator, "generate (compare) failed: {s}\n", .{@errorName(err)});
                try writeErr(io, msg);
                std.process.exit(2);
            };
            // The edited GGUF may not carry tokenizer metadata; decode with base's.
            edited_text = decodeTokens(allocator, &bundle, edited.?.tokens) catch "";
        }

        if (flagValue(args, "--out")) |out_path| {
            var prompt_display = std.ArrayList(u8).empty;
            defer prompt_display.deinit(allocator);
            if (flagValue(args, "--text")) |text| {
                try prompt_display.appendSlice(allocator, text);
            } else {
                for (prompt.items, 0..) |id, i| {
                    if (i > 0) try prompt_display.append(allocator, ',');
                    try appendFmt(allocator, &prompt_display, "{d}", .{id});
                }
            }
            const other = edited orelse base;
            const page = try ab_page.render(
                allocator,
                prompt_display.items,
                .{ .label = "Base", .text = base_text, .tokens = base.tokens, .passes = base.passes, .cached_tokens = base.cached_tokens },
                .{ .label = "Editado", .text = edited_text, .tokens = other.tokens, .passes = other.passes, .cached_tokens = other.cached_tokens },
            );
            try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = out_path, .data = page });
            const line = try std.fmt.allocPrint(allocator, "wrote {s}\n", .{out_path});
            try writeOut(io, line);
            return;
        }

        if (compare_path != null) {
            const line = try std.fmt.allocPrint(
                allocator,
                "base:    {s}\nedited:  {s}\n",
                .{ base_text, edited_text },
            );
            try writeOut(io, line);
            return;
        }

        if (hasFlag(args, "--json")) {
            var payload = std.ArrayList(u8).empty;
            defer payload.deinit(allocator);
            try payload.appendSlice(allocator, "{\"tokens\":[");
            for (base.tokens, 0..) |t, i| {
                if (i > 0) try payload.append(allocator, ',');
                try appendFmt(allocator, &payload, "{d}", .{t});
            }
            try appendFmt(allocator, &payload, "],\"text\":\"{s}\",\"passes\":{d},\"cached_tokens\":{d}}}", .{ base_text, base.passes, base.cached_tokens });
            try writeOut(io, payload.items);
            try writeOut(io, "\n");
        } else {
            const line = try std.fmt.allocPrint(allocator, "tokens={any} passes={d} cached_tokens={d} text={s}\n", .{ base.tokens, base.passes, base.cached_tokens, base_text });
            try writeOut(io, line);
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "tokenize") or std.mem.eql(u8, cmd, "detokenize")) {
        const path = try require(args, 2, io, "usage: wspz tokenize FILE --text TEXT | --ids IDS\n");
        var bundle = try loadAny(io, allocator, path);
        defer bundle.deinit();
        var out = std.ArrayList(u8).empty;
        defer out.deinit(allocator);
        if (std.mem.eql(u8, cmd, "tokenize")) {
            const text = flagValue(args, "--text") orelse {
                try writeErr(io, "--text required\n");
                std.process.exit(2);
            };
            const ids = try tokenizer_mod.encode(allocator, &bundle, text);
            for (ids, 0..) |id, i| {
                if (i > 0) try out.append(allocator, ',');
                try appendFmt(allocator, &out, "{d}", .{id});
            }
        } else {
            const raw = flagValue(args, "--ids") orelse {
                try writeErr(io, "--ids required\n");
                std.process.exit(2);
            };
            var ids = std.ArrayList(u32).empty;
            defer ids.deinit(allocator);
            var it = std.mem.splitScalar(u8, raw, ',');
            while (it.next()) |part| {
                const cleaned = std.mem.trim(u8, part, " \t");
                if (cleaned.len == 0) continue;
                try ids.append(allocator, try std.fmt.parseInt(u32, cleaned, 10));
            }
            const text = try tokenizer_mod.decode(allocator, &bundle, ids.items);
            try out.appendSlice(allocator, text);
        }
        try out.append(allocator, '\n');
        try writeOut(io, out.items);
        return;
    }

    if (std.mem.eql(u8, cmd, "jspace")) {
        const path = try require(args, 2, io, "usage: wspz jspace FILE INPUT|--text TEXT [--suggest N]\n");
        var bundle = try loadAny(io, allocator, path);
        defer bundle.deinit();
        const suggest = if (flagValue(args, "--suggest")) |v| try std.fmt.parseInt(usize, v, 10) else 1;
        const max_passes = if (flagValue(args, "--max-passes")) |v| try std.fmt.parseInt(usize, v, 10) else null;
        // Embedding coordinates explored by the finite-difference Jacobian.
        const dim = if (flagValue(args, "--dim")) |v| try std.fmt.parseInt(usize, v, 10) else 64;

        if (transformer.isTransformer(&bundle)) {
            const config = try transformer.inferConfig(allocator, &bundle);
            var tokens = std.ArrayList(usize).empty;
            defer tokens.deinit(allocator);
            if (flagValue(args, "--text")) |text| {
                const ids = try tokenizer_mod.encode(allocator, &bundle, text);
                for (ids) |id| try tokens.append(allocator, id);
            } else {
                const input_text = try require(args, 3, io, "usage: wspz jspace FILE INPUT|--text TEXT\n");
                const values = try parseVector(allocator, input_text);
                for (values) |value| {
                    if (value < 0 or value != @floor(value)) {
                        try writeErr(io, "transformer jspace expects integer token ids\n");
                        std.process.exit(2);
                    }
                    try tokens.append(allocator, @intFromFloat(value));
                }
            }
            const j = transformer.jacobianLastEmbedding(allocator, &bundle, tokens.items, config, 8, max_passes, dim) catch |err| {
                const msg = try std.fmt.allocPrint(allocator, "jspace failed: {s}\n", .{@errorName(err)});
                try writeErr(io, msg);
                std.process.exit(2);
            };
            const directions = try probe_mod.topSensitivityDirections(allocator, j.matrix, j.rows, j.cols, suggest, 64);
            try appendFmtTo(io, allocator, "jspace(transformer) shape=[{d},{d}] passes={d} directions={d}\n", .{ j.rows, j.cols, j.passes, directions.len });
            for (j.outputs, 0..) |output, r| {
                try appendFmtTo(io, allocator, "  output[{d}] = token {d}\n", .{ r, output });
            }
            for (directions, 0..) |d, i| {
                var line = std.ArrayList(u8).empty;
                defer line.deinit(allocator);
                try appendFmt(allocator, &line, "  {d}: singular={d:.6} direction=[", .{ i + 1, d.singular_value });
                for (d.vector, 0..) |v, k| {
                    if (k > 0) try line.appendSlice(allocator, ",");
                    try appendFmt(allocator, &line, "{d:.6}", .{v});
                }
                try line.appendSlice(allocator, "]\n");
                try writeOut(io, line.items);
            }
            return;
        }

        const input_text = try require(args, 3, io, "usage: wspz jspace FILE INPUT\n");
        const input = try parseVector(allocator, input_text);
        const j = try probe_mod.jacobian(allocator, &bundle, input, .relu, null);
        const directions = try probe_mod.topSensitivityDirections(allocator, j.matrix, j.rows, j.cols, suggest, 256);
        try appendFmtTo(io, allocator, "jspace shape=[{d},{d}] passes={d} directions={d}\n", .{ j.rows, j.cols, j.passes, directions.len });
        for (directions, 0..) |d, i| {
            var line = std.ArrayList(u8).empty;
            defer line.deinit(allocator);
            try appendFmt(allocator, &line, "  {d}: singular={d:.6} direction=[", .{ i + 1, d.singular_value });
            for (d.vector, 0..) |v, k| {
                if (k > 0) try line.appendSlice(allocator, ",");
                try appendFmt(allocator, &line, "{d:.6}", .{v});
            }
            try line.appendSlice(allocator, "]\n");
            try writeOut(io, line.items);
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "edit")) {
        const path = try require(args, 2, io, "usage: wspz edit FILE --op OP --tensor NAME --out OUT\n");
        const op = flagValue(args, "--op") orelse {
            try writeErr(io, "--op required\n");
            std.process.exit(2);
        };
        const tensor_name = flagValue(args, "--tensor") orelse "";
        const out_path = flagValue(args, "--out") orelse {
            try writeErr(io, "--out required\n");
            std.process.exit(2);
        };
        const quant: gguf.Quant = if (flagValue(args, "--quant")) |value|
            (if (std.mem.eql(u8, value, "q8_0"))
                .q8_0
            else if (std.mem.eql(u8, value, "q4_k"))
                .q4_k
            else
                .f32)
        else
            .f32;
        var bundle = try loadAny(io, allocator, path);
        defer bundle.deinit();

        if (std.mem.eql(u8, op, "merge") or std.mem.eql(u8, op, "graft")) {
            const other_path = flagValue(args, "--other") orelse {
                try writeErr(io, "--other required for merge/graft\n");
                std.process.exit(2);
            };
            var other = try loadAny(io, allocator, other_path);
            defer other.deinit();
            if (std.mem.eql(u8, op, "merge")) {
                const alpha = try std.fmt.parseFloat(f64, flagValue(args, "--alpha") orelse "0.5");
                for (bundle.tensors.items) |*t| {
                    const twin = other.get(t.name) orelse continue;
                    if (twin.numel() != t.numel()) return error.ShapeMismatch;
                    for (t.values, twin.values) |*v, w| {
                        const a: f64 = v.*;
                        const b: f64 = w;
                        v.* = @floatCast((1 - alpha) * a + alpha * b);
                    }
                }
            } else {
                const names = flagValue(args, "--tensors") orelse {
                    try writeErr(io, "--tensors required for graft\n");
                    std.process.exit(2);
                };
                var it = std.mem.splitScalar(u8, names, ',');
                while (it.next()) |raw| {
                    const name = std.mem.trim(u8, raw, " \t");
                    if (name.len == 0) continue;
                    const src = other.get(name) orelse {
                        try writeErr(io, "tensor not found in donor\n");
                        std.process.exit(2);
                    };
                    if (bundle.get(name)) |dst| {
                        if (dst.numel() != src.numel()) return error.ShapeMismatch;
                        @memcpy(dst.values, src.values);
                    } else {
                        try bundle.tensors.append(allocator, .{
                            .name = try allocator.dupe(u8, src.name),
                            .shape = try allocator.dupe(usize, src.shape),
                            .dtype = try allocator.dupe(u8, src.dtype),
                            .values = try allocator.dupe(f32, src.values),
                        });
                    }
                }
            }
            const write_path = out_path;
            const fp_merged = try bundle.fingerprintHex(allocator);
            if (std.mem.endsWith(u8, write_path, ".gguf")) {
                var tensors = try allocator.alloc(gguf.WriteTensor, bundle.tensors.items.len);
                for (bundle.tensors.items, 0..) |t, i| tensors[i] = .{ .name = t.name, .shape = t.shape, .values = t.values };
                try gguf.writeBundle(allocator, tensors, write_path, io, bundle.architecture orelse "llama", &bundle.meta, quant);
                const manifest_path = try std.fmt.allocPrint(allocator, "{s}.manifest.json", .{write_path});
                const manifest = try std.fmt.allocPrint(allocator, "{{\"tool\":\"wspz\",\"operator\":\"{s}\",\"result\":{{\"fingerprint\":\"{s}\"}},\"verification\":{{\"status\":\"not_run\"}}}}\n", .{ op, fp_merged });
                try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = manifest_path, .data = manifest });
                const line = try std.fmt.allocPrint(allocator, "wrote {s} {s}\n", .{ write_path, manifest_path });
                try writeOut(io, line);
            } else {
                try wsp.writeBundle(io, allocator, &bundle, write_path);
                const line = try std.fmt.allocPrint(allocator, "wrote {s}\n", .{write_path});
                try writeOut(io, line);
            }
            return;
        }

        if (tensor_name.len == 0) {
            try writeErr(io, "--tensor required\n");
            std.process.exit(2);
        }
        const tensor = bundle.get(tensor_name) orelse {
            try writeErr(io, "tensor not found\n");
            std.process.exit(2);
        };
        if (std.mem.eql(u8, op, "scale")) {
            const factor = try std.fmt.parseFloat(f32, flagValue(args, "--factor") orelse "1");
            for (tensor.values) |*v| v.* *= factor;
        } else if (std.mem.eql(u8, op, "prune")) {
            const fraction = try std.fmt.parseFloat(f32, flagValue(args, "--fraction") orelse "0.1");
            const count: usize = @intFromFloat(@as(f32, @floatFromInt(tensor.numel())) * fraction);
            var order = try allocator.alloc(usize, tensor.numel());
            for (order, 0..) |*v, i| v.* = i;
            std.mem.sort(usize, order, tensor.values, struct {
                fn lt(ctx: []const f32, a: usize, b: usize) bool {
                    return @abs(ctx[a]) < @abs(ctx[b]);
                }
            }.lt);
            for (order[0..@min(count, order.len)]) |i| tensor.values[i] = 0;
        } else if (std.mem.eql(u8, op, "rank1")) {
            if (tensor.shape.len != 2) return error.NotAMatrix;
            const u = try parseVectorF64(allocator, flagValue(args, "--u") orelse return error.MissingU);
            const v = try parseVectorF64(allocator, flagValue(args, "--v") orelse return error.MissingV);
            const strength = try std.fmt.parseFloat(f64, flagValue(args, "--strength") orelse "1");
            if (u.len != tensor.shape[0] or v.len != tensor.shape[1]) return error.ShapeMismatch;
            for (0..tensor.shape[0]) |r| {
                for (0..tensor.shape[1]) |c| {
                    const idx = r * tensor.shape[1] + c;
                    const value: f64 = @floatCast(tensor.values[idx]);
                    tensor.values[idx] = @floatCast(value + strength * u[r] * v[c]);
                }
            }
        } else if (std.mem.eql(u8, op, "project_out")) {
            if (tensor.shape.len != 2) return error.NotAMatrix;
            const d = try parseVectorF64(allocator, flagValue(args, "--direction") orelse return error.MissingDirection);
            const axis = flagValue(args, "--axis") orelse "output";
            const rows = tensor.shape[0];
            const cols = tensor.shape[1];
            const original = try allocator.alloc(f64, tensor.values.len);
            for (tensor.values, 0..) |v, i| original[i] = v;
            if (std.mem.eql(u8, axis, "output")) {
                if (d.len != rows) return error.ShapeMismatch;
                var norm: f64 = 0;
                for (d) |x| norm += x * x;
                norm = @sqrt(norm);
                for (d) |*x| x.* /= norm;
                for (0..rows) |r| {
                    for (0..cols) |c| {
                        var dot: f64 = 0;
                        for (0..rows) |k| dot += d[k] * original[k * cols + c];
                        tensor.values[r * cols + c] = @floatCast(original[r * cols + c] - d[r] * dot);
                    }
                }
            } else {
                if (d.len != cols) return error.ShapeMismatch;
                var norm: f64 = 0;
                for (d) |x| norm += x * x;
                norm = @sqrt(norm);
                for (d) |*x| x.* /= norm;
                for (0..rows) |r| {
                    var dot: f64 = 0;
                    for (0..cols) |k| dot += original[r * cols + k] * d[k];
                    for (0..cols) |c| tensor.values[r * cols + c] = @floatCast(original[r * cols + c] - dot * d[c]);
                }
            }
        } else {
            try writeErr(io, "unsupported op\n");
            std.process.exit(2);
        }
        const fp_out = try bundle.fingerprintHex(allocator);
        if (std.mem.endsWith(u8, out_path, ".gguf")) {
            var tensors = try allocator.alloc(gguf.WriteTensor, bundle.tensors.items.len);
            for (bundle.tensors.items, 0..) |t, i| {
                tensors[i] = .{ .name = t.name, .shape = t.shape, .values = t.values };
            }
            try gguf.writeBundle(allocator, tensors, out_path, io, bundle.architecture orelse "llama", &bundle.meta, quant);
            const manifest_path = try std.fmt.allocPrint(allocator, "{s}.manifest.json", .{out_path});
            const manifest = try std.fmt.allocPrint(
                allocator,
                "{{\"tool\":\"wspz\",\"operator\":\"{s}\",\"tensor\":\"{s}\",\"result\":{{\"fingerprint\":\"{s}\"}},\"verification\":{{\"status\":\"not_run\"}}}}\n",
                .{ op, tensor_name, fp_out },
            );
            try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = manifest_path, .data = manifest });
            const line = try std.fmt.allocPrint(allocator, "wrote {s} {s}\n", .{ out_path, manifest_path });
            try writeOut(io, line);
        } else {
            try wsp.writeBundle(io, allocator, &bundle, out_path);
            const line = try std.fmt.allocPrint(allocator, "wrote {s}\n", .{out_path});
            try writeOut(io, line);
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "serve")) {
        var roots = std.ArrayList([]const u8).empty;
        defer roots.deinit(allocator);
        for (args, 0..) |arg, i| {
            if (std.mem.eql(u8, arg, "--allow-root") and i + 1 < args.len) {
                try roots.append(allocator, args[i + 1]);
            }
        }
        if (roots.items.len == 0) {
            try writeErr(io, "serve requires at least one --allow-root\n");
            std.process.exit(2);
        }
        const host = flagValue(args, "--host") orelse "127.0.0.1";
        const port = if (flagValue(args, "--port")) |v| try std.fmt.parseInt(u16, v, 10) else 7860;
        const output_root = flagValue(args, "--output-root") orelse roots.items[0];
        const csrf_token = if (flagValue(args, "--csrf-token")) |v|
            v
        else blk: {
            var token_bytes: [16]u8 = undefined;
            io.random(&token_bytes);
            const hex = std.fmt.bytesToHex(token_bytes, .lower);
            break :blk try std.fmt.allocPrint(allocator, "{s}", .{&hex});
        };
        try serve_mod.run(io, allocator, .{
            .roots = roots.items,
            .host = host,
            .port = port,
            .output_root = output_root,
            .csrf_token = csrf_token,
        });
        return;
    }

    if (std.mem.eql(u8, cmd, "mcp")) {
        var roots = std.ArrayList([]const u8).empty;
        defer roots.deinit(allocator);
        for (args, 0..) |arg, i| {
            if (std.mem.eql(u8, arg, "--allow-root") and i + 1 < args.len) {
                try roots.append(allocator, args[i + 1]);
            }
        }
        var server = try mcp_mod.Server.init(allocator, io, roots.items, hasFlag(args, "--allow-any"));
        try server.serve();
        return;
    }

    if (std.mem.eql(u8, cmd, "bench")) {
        var tasks: []bench_mod.Task = undefined;
        if (flagValue(args, "--tasks")) |task_path| {
            const data = try std.Io.Dir.cwd().readFileAlloc(io, task_path, allocator, .limited(64 * 1024 * 1024));
            var parsed = try std.json.parseFromSlice(std.json.Value, allocator, data, .{});
            defer parsed.deinit();
            const root_dir = std.fs.path.dirname(task_path);
            tasks = try bench_mod.parseTasks(allocator, io, parsed.value, root_dir);
        } else {
            tasks = try bench_mod.builtinTasks(allocator, io);
        }
        const report = try bench_mod.runSuite(allocator, io, tasks, hasFlag(args, "--reveal-hidden"));
        if (hasFlag(args, "--json")) {
            const text = try bench_mod.renderJson(allocator, report);
            try writeOut(io, text);
            try writeOut(io, "\n");
        } else {
            const text = try bench_mod.renderText(allocator, report);
            try writeOut(io, text);
        }
        if (report.errors > 0) std.process.exit(1);
        return;
    }

    const msg = try std.fmt.allocPrint(allocator, "wspz: unknown command {s}\n", .{cmd});
    try writeErr(io, msg);
    std.process.exit(2);
}
