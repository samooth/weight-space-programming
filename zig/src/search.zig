//! Deterministic, budget-bounded direction search for weight edits.
//!
//! Pipeline: probe base behavior -> compute local Jacobian sensitivity
//! directions (same numerical recipe as `wspz jspace`) -> apply a
//! `project_out` edit for each candidate direction on a target tensor ->
//! probe the edited model -> rank candidates by a behavioral objective
//! (`margin` maximize or `entropy` minimize).
//!
//! The search never mutates the caller's bundle: candidate edits are applied
//! temporarily to the target tensor and restored afterwards. Measurements come
//! from bounded forward passes and describe an intervention effect on a single
//! input, not a proof of causation.

const std = @import("std");
const wsp = @import("wsp.zig");
const probe_mod = @import("probe.zig");
const transformer = @import("transformer.zig");

pub const VERSION = "0.1.0";

pub const Axis = enum { input, output };
pub const Goal = enum { margin, entropy };

pub fn parseAxis(text: []const u8) !Axis {
    if (std.mem.eql(u8, text, "input")) return .input;
    if (std.mem.eql(u8, text, "output")) return .output;
    return error.InvalidAxis;
}

pub fn parseGoal(text: []const u8) !Goal {
    if (std.mem.eql(u8, text, "margin")) return .margin;
    if (std.mem.eql(u8, text, "entropy")) return .entropy;
    return error.InvalidGoal;
}

pub fn axisName(axis: Axis) []const u8 {
    return switch (axis) {
        .input => "input",
        .output => "output",
    };
}

pub fn goalName(goal: Goal) []const u8 {
    return switch (goal) {
        .margin => "margin",
        .entropy => "entropy",
    };
}

pub const Options = struct {
    input: []const f32,
    tensor: []const u8 = "",
    axis: Axis = .input,
    candidates: usize = 3,
    goal: Goal = .margin,
    top_k: usize = 2,
    dim: usize = 64,
    max_passes: ?usize = null,
};

pub const Measure = struct {
    predicted: usize,
    predicted_label: []const u8,
    entropy: f64,
    margin: f64,
    passes: usize,
    tokens: usize,
};

pub const Candidate = struct {
    rank: usize,
    singular_value: f64,
    direction: []const f32,
    margin: f64,
    entropy: f64,
    predicted: usize,
    predicted_label: []const u8,
    improvement: f64,
    changed_params: usize,
    passes: usize,
};

pub const Result = struct {
    source: []const u8,
    input: []const f32,
    base_fingerprint: []const u8,
    base: Measure,
    tensor: []const u8,
    axis: Axis,
    goal: Goal,
    candidates_requested: usize,
    jspace_rows: usize,
    jspace_cols: usize,
    jspace_passes: usize,
    passes_used: usize,
    max_passes: ?usize,
    candidates: []Candidate,
    best_index: usize,
    best_fingerprint: []const u8,
    out_path: ?[]const u8 = null,
};

/// Project `direction` out of a 2-D tensor along `axis` (same math as
/// `wspz edit --op project_out`). A direction shorter than the axis is
/// zero-padded, which lets transformer searches use `--dim < n_embd`.
/// Returns the number of f32 parameters whose value changed.
pub fn applyProjectOut(
    allocator: std.mem.Allocator,
    tensor: *wsp.Tensor,
    axis: Axis,
    direction: []const f32,
) !usize {
    if (tensor.shape.len != 2) return error.NotAMatrix;
    const rows = tensor.shape[0];
    const cols = tensor.shape[1];
    const expected = switch (axis) {
        .input => cols,
        .output => rows,
    };
    if (direction.len == 0 or direction.len > expected) return error.ShapeMismatch;

    const d = try allocator.alloc(f64, expected);
    defer allocator.free(d);
    @memset(d, 0);
    var norm: f64 = 0;
    for (direction, 0..) |value, i| {
        const wide: f64 = value;
        d[i] = wide;
        norm += wide * wide;
    }
    if (!(norm > 0) or !std.math.isFinite(norm)) return error.InvalidDirection;
    norm = @sqrt(norm);
    for (d) |*value| value.* /= norm;

    const original = try allocator.alloc(f64, tensor.values.len);
    defer allocator.free(original);
    for (tensor.values, 0..) |value, i| original[i] = value;

    var changed: usize = 0;
    switch (axis) {
        .input => {
            for (0..rows) |r| {
                var dot: f64 = 0;
                for (0..cols) |k| dot += original[r * cols + k] * d[k];
                for (0..cols) |c| {
                    const updated: f32 = @floatCast(original[r * cols + c] - dot * d[c]);
                    if (updated != tensor.values[r * cols + c]) changed += 1;
                    tensor.values[r * cols + c] = updated;
                }
            }
        },
        .output => {
            for (0..cols) |c| {
                var dot: f64 = 0;
                for (0..rows) |k| dot += d[k] * original[k * cols + c];
                for (0..rows) |r| {
                    const updated: f32 = @floatCast(original[r * cols + c] - d[r] * dot);
                    if (updated != tensor.values[r * cols + c]) changed += 1;
                    tensor.values[r * cols + c] = updated;
                }
            }
        },
    }
    return changed;
}

fn resolveTargetTensor(bundle: *wsp.Bundle, requested: []const u8) ![]const u8 {
    if (requested.len > 0) {
        if (bundle.get(requested) == null) return error.TensorNotFound;
        return requested;
    }
    if (transformer.isTransformer(bundle)) {
        if (bundle.get("tok_emb.weight") != null) return "tok_emb.weight";
        if (bundle.get("token_embd.weight") != null) return "token_embd.weight";
        return error.TensorNotFound;
    }
    if (bundle.get("layer1.weight") != null) return "layer1.weight";
    return error.TensorNotFound;
}

fn measureFrom(allocator: std.mem.Allocator, result: probe_mod.ProbeResult) !Measure {
    return .{
        .predicted = result.behavior.predicted,
        .predicted_label = try allocator.dupe(u8, result.behavior.predicted_label),
        .entropy = result.behavior.entropy,
        .margin = result.behavior.margin,
        .passes = result.passes,
        .tokens = result.tokens,
    };
}

pub fn run(
    allocator: std.mem.Allocator,
    bundle: *wsp.Bundle,
    options: Options,
) !Result {
    if (options.candidates == 0) return error.InvalidCandidateCount;
    if (options.input.len == 0) return error.InvalidInput;
    if (options.top_k == 0) return error.InvalidTopK;

    const is_transformer = transformer.isTransformer(bundle);
    const tensor_name = try resolveTargetTensor(bundle, options.tensor);
    const tensor = bundle.get(tensor_name) orelse return error.TensorNotFound;
    if (tensor.shape.len != 2) return error.NotAMatrix;

    // Budget accounting: 1 base probe + jspace passes + 1 probe per candidate.
    const config: ?transformer.Config = if (is_transformer)
        try transformer.inferConfig(allocator, bundle)
    else
        null;
    const jspace_cols: usize = if (config) |cfg|
        @min(@max(1, options.dim), cfg.n_embd)
    else
        options.input.len;
    const jspace_passes = 1 + 2 * jspace_cols;
    if (options.max_passes) |limit| {
        // Base probe plus at least one candidate probe must fit.
        if (jspace_passes + 2 > limit) return error.BudgetExceeded;
    }

    const base_fp = try bundle.fingerprintHex(allocator);
    const original = try allocator.dupe(f32, tensor.values);
    defer allocator.free(original);
    defer @memcpy(tensor.values, original);

    // Base behavior (1 pass).
    const base_probe = try transformer.run(allocator, bundle, options.input, options.top_k, 1, .{});
    const base = try measureFrom(allocator, base_probe);

    // Jacobian sensitivity directions (same recipe as `wspz jspace`).
    var matrix: []f32 = undefined;
    var rows: usize = 0;
    var cols: usize = 0;
    var iterations: usize = 256;
    if (is_transformer) {
        const cfg = config.?;
        const tokens = try allocator.alloc(usize, options.input.len);
        for (options.input, 0..) |value, i| {
            if (value < 0 or value != @floor(value)) return error.InvalidTokenId;
            tokens[i] = @intFromFloat(value);
        }
        const j = try transformer.jacobianLastEmbedding(allocator, bundle, tokens, cfg, 8, null, options.dim);
        matrix = j.matrix;
        rows = j.rows;
        cols = j.cols;
        iterations = 64;
    } else {
        const j = try probe_mod.jacobian(allocator, bundle, options.input, .relu, null);
        matrix = j.matrix;
        rows = j.rows;
        cols = j.cols;
        iterations = 256;
    }
    const directions = try probe_mod.topSensitivityDirections(allocator, matrix, rows, cols, options.candidates, iterations);
    if (directions.len == 0) return error.NoSensitivityDirections;

    const total_required = 1 + jspace_passes + directions.len;
    if (options.max_passes) |limit| {
        if (total_required > limit) return error.BudgetExceeded;
    }

    var candidates = std.ArrayList(Candidate).empty;
    for (directions, 0..) |direction, i| {
        @memcpy(tensor.values, original);
        const changed = try applyProjectOut(allocator, tensor, options.axis, direction.vector);
        const probe_result = try transformer.run(allocator, bundle, options.input, options.top_k, 1, .{});
        const measure = try measureFrom(allocator, probe_result);
        const improvement: f64 = switch (options.goal) {
            .margin => measure.margin - base.margin,
            .entropy => base.entropy - measure.entropy,
        };
        try candidates.append(allocator, .{
            .rank = i + 1,
            .singular_value = direction.singular_value,
            .direction = try allocator.dupe(f32, direction.vector),
            .margin = measure.margin,
            .entropy = measure.entropy,
            .predicted = measure.predicted,
            .predicted_label = measure.predicted_label,
            .improvement = improvement,
            .changed_params = changed,
            .passes = measure.passes,
        });
    }

    // Deterministic argmax: first candidate (highest singular value) wins ties.
    var best_index: usize = 0;
    for (candidates.items[1..], 1..) |candidate, i| {
        if (candidate.improvement > candidates.items[best_index].improvement) best_index = i;
    }

    // Fingerprint the selected edit without keeping it applied.
    @memcpy(tensor.values, original);
    _ = try applyProjectOut(allocator, tensor, options.axis, candidates.items[best_index].direction);
    const best_fp = try bundle.fingerprintHex(allocator);
    @memcpy(tensor.values, original);

    return .{
        .source = try allocator.dupe(u8, bundle.source),
        .input = try allocator.dupe(f32, options.input),
        .base_fingerprint = base_fp,
        .base = base,
        .tensor = try allocator.dupe(u8, tensor_name),
        .axis = options.axis,
        .goal = options.goal,
        .candidates_requested = options.candidates,
        .jspace_rows = rows,
        .jspace_cols = cols,
        .jspace_passes = jspace_passes,
        .passes_used = 1 + jspace_passes + candidates.items.len,
        .max_passes = options.max_passes,
        .candidates = try candidates.toOwnedSlice(allocator),
        .best_index = best_index,
        .best_fingerprint = best_fp,
    };
}

// ---------------------------------------------------------------------------
// Output
// ---------------------------------------------------------------------------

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
            const part = try std.fmt.allocPrint(allocator, "\\u{x:0>4}", .{ch});
            defer allocator.free(part);
            try out.appendSlice(allocator, part);
        } else try out.append(allocator, ch),
    };
    return out.toOwnedSlice(allocator);
}

fn appendJsonString(allocator: std.mem.Allocator, out: *std.ArrayList(u8), text: []const u8) !void {
    const escaped = try jsonEscape(allocator, text);
    defer allocator.free(escaped);
    try out.append(allocator, '"');
    try out.appendSlice(allocator, escaped);
    try out.append(allocator, '"');
}

fn appendJsonNumber(allocator: std.mem.Allocator, out: *std.ArrayList(u8), value: f64) !void {
    const part = try std.fmt.allocPrint(allocator, "{d}", .{value});
    defer allocator.free(part);
    try out.appendSlice(allocator, part);
}

fn appendJsonVector(allocator: std.mem.Allocator, out: *std.ArrayList(u8), values: []const f32) !void {
    try out.append(allocator, '[');
    for (values, 0..) |value, i| {
        if (i > 0) try out.append(allocator, ',');
        try appendJsonNumber(allocator, out, @as(f64, value));
    }
    try out.append(allocator, ']');
}

pub fn renderJson(allocator: std.mem.Allocator, result: Result) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    const best = result.candidates[result.best_index];

    try out.appendSlice(allocator, "{\"tool\":\"wsp-search\",\"engine\":\"zig\",\"version\":\"");
    try out.appendSlice(allocator, VERSION);
    try out.appendSlice(allocator, "\",\"model\":{\"source\":");
    try appendJsonString(allocator, &out, result.source);
    try out.appendSlice(allocator, ",\"fingerprint\":");
    try appendJsonString(allocator, &out, result.base_fingerprint);
    try out.appendSlice(allocator, "},\"input\":");
    try appendJsonVector(allocator, &out, result.input);
    try out.appendSlice(allocator, ",\"base\":{\"predicted\":");
    try appendJsonNumber(allocator, &out, @floatFromInt(result.base.predicted));
    try out.appendSlice(allocator, ",\"predicted_label\":");
    try appendJsonString(allocator, &out, result.base.predicted_label);
    try out.appendSlice(allocator, ",\"entropy\":");
    try appendJsonNumber(allocator, &out, result.base.entropy);
    try out.appendSlice(allocator, ",\"margin\":");
    try appendJsonNumber(allocator, &out, result.base.margin);
    try out.appendSlice(allocator, ",\"passes\":");
    try appendJsonNumber(allocator, &out, @floatFromInt(result.base.passes));
    try out.appendSlice(allocator, ",\"tokens\":");
    try appendJsonNumber(allocator, &out, @floatFromInt(result.base.tokens));
    try out.appendSlice(allocator, "},\"search\":{\"op\":\"project_out\",\"tensor\":");
    try appendJsonString(allocator, &out, result.tensor);
    try out.appendSlice(allocator, ",\"axis\":");
    try appendJsonString(allocator, &out, axisName(result.axis));
    try out.appendSlice(allocator, ",\"goal\":");
    try appendJsonString(allocator, &out, goalName(result.goal));
    try out.appendSlice(allocator, ",\"candidates_requested\":");
    try appendJsonNumber(allocator, &out, @floatFromInt(result.candidates_requested));
    try out.appendSlice(allocator, ",\"jspace\":{\"shape\":[");
    try appendJsonNumber(allocator, &out, @floatFromInt(result.jspace_rows));
    try out.append(allocator, ',');
    try appendJsonNumber(allocator, &out, @floatFromInt(result.jspace_cols));
    try out.appendSlice(allocator, "],\"passes\":");
    try appendJsonNumber(allocator, &out, @floatFromInt(result.jspace_passes));
    try out.appendSlice(allocator, "},\"budget\":{\"max_passes\":");
    if (result.max_passes) |limit| {
        try appendJsonNumber(allocator, &out, @floatFromInt(limit));
    } else {
        try out.appendSlice(allocator, "null");
    }
    try out.appendSlice(allocator, ",\"passes_used\":");
    try appendJsonNumber(allocator, &out, @floatFromInt(result.passes_used));
    try out.appendSlice(allocator, ",\"jspace_passes\":");
    try appendJsonNumber(allocator, &out, @floatFromInt(result.jspace_passes));
    try out.appendSlice(allocator, ",\"probe_passes\":");
    try appendJsonNumber(allocator, &out, @floatFromInt(1 + result.candidates.len));
    try out.appendSlice(allocator, "},\"candidates\":[");
    for (result.candidates, 0..) |candidate, i| {
        if (i > 0) try out.append(allocator, ',');
        try out.appendSlice(allocator, "{\"rank\":");
        try appendJsonNumber(allocator, &out, @floatFromInt(candidate.rank));
        try out.appendSlice(allocator, ",\"singular_value\":");
        try appendJsonNumber(allocator, &out, candidate.singular_value);
        try out.appendSlice(allocator, ",\"direction\":");
        try appendJsonVector(allocator, &out, candidate.direction);
        try out.appendSlice(allocator, ",\"margin\":");
        try appendJsonNumber(allocator, &out, candidate.margin);
        try out.appendSlice(allocator, ",\"entropy\":");
        try appendJsonNumber(allocator, &out, candidate.entropy);
        try out.appendSlice(allocator, ",\"predicted\":");
        try appendJsonNumber(allocator, &out, @floatFromInt(candidate.predicted));
        try out.appendSlice(allocator, ",\"predicted_label\":");
        try appendJsonString(allocator, &out, candidate.predicted_label);
        try out.appendSlice(allocator, ",\"improvement\":");
        try appendJsonNumber(allocator, &out, candidate.improvement);
        try out.appendSlice(allocator, ",\"changed_params\":");
        try appendJsonNumber(allocator, &out, @floatFromInt(candidate.changed_params));
        try out.appendSlice(allocator, ",\"passes\":");
        try appendJsonNumber(allocator, &out, @floatFromInt(candidate.passes));
        try out.append(allocator, '}');
    }
    try out.appendSlice(allocator, "],\"best\":{\"rank\":");
    try appendJsonNumber(allocator, &out, @floatFromInt(best.rank));
    try out.appendSlice(allocator, ",\"singular_value\":");
    try appendJsonNumber(allocator, &out, best.singular_value);
    try out.appendSlice(allocator, ",\"improvement\":");
    try appendJsonNumber(allocator, &out, best.improvement);
    try out.appendSlice(allocator, ",\"changed_params\":");
    try appendJsonNumber(allocator, &out, @floatFromInt(best.changed_params));
    try out.appendSlice(allocator, ",\"direction\":");
    try appendJsonVector(allocator, &out, best.direction);
    try out.appendSlice(allocator, ",\"fingerprint\":");
    try appendJsonString(allocator, &out, result.best_fingerprint);
    try out.appendSlice(allocator, "}},\"out\":");
    if (result.out_path) |path| {
        try appendJsonString(allocator, &out, path);
    } else {
        try out.appendSlice(allocator, "null");
    }
    try out.appendSlice(allocator, ",\"verification\":{\"status\":\"not_run\",\"note\":\"Single-input intervention effect with a bounded pass budget; verify with a behavioral panel before trusting this edit.\"}}\n");
    return out.toOwnedSlice(allocator);
}

fn appendFmt(allocator: std.mem.Allocator, out: *std.ArrayList(u8), comptime fmt: []const u8, args: anytype) !void {
    const part = try std.fmt.allocPrint(allocator, fmt, args);
    defer allocator.free(part);
    try out.appendSlice(allocator, part);
}

pub fn renderText(allocator: std.mem.Allocator, result: Result) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try appendFmt(
        allocator,
        &out,
        "search: tensor={s} axis={s} op=project_out goal={s} candidates={d} passes={d}\n",
        .{ result.tensor, axisName(result.axis), goalName(result.goal), result.candidates.len, result.passes_used },
    );
    try appendFmt(
        allocator,
        &out,
        "base: predicted={d} entropy={d:.6} margin={d:.6} fingerprint={s}\n",
        .{ result.base.predicted, result.base.entropy, result.base.margin, result.base_fingerprint },
    );
    for (result.candidates) |candidate| {
        try appendFmt(
            allocator,
            &out,
            "  {d}: singular={d:.6} margin={d:.6} entropy={d:.6} predicted={d} improvement={d:.6} changed={d}\n",
            .{ candidate.rank, candidate.singular_value, candidate.margin, candidate.entropy, candidate.predicted, candidate.improvement, candidate.changed_params },
        );
    }
    const best = result.candidates[result.best_index];
    try appendFmt(
        allocator,
        &out,
        "best: rank={d} improvement={d:.6} changed={d} fingerprint={s}\n",
        .{ best.rank, best.improvement, best.changed_params, result.best_fingerprint },
    );
    try out.appendSlice(allocator, "best_direction=[");
    for (best.direction, 0..) |value, i| {
        if (i > 0) try out.append(allocator, ',');
        try appendFmt(allocator, &out, "{d:.6}", .{value});
    }
    try out.appendSlice(allocator, "]\n");
    if (result.out_path) |path| {
        try appendFmt(allocator, &out, "wrote {s}\n", .{path});
    }
    return out.toOwnedSlice(allocator);
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

fn addTestTensor(bundle: *wsp.Bundle, name: []const u8, shape: []const usize, values: []const f32) !void {
    const allocator = bundle.allocator;
    try bundle.tensors.append(allocator, .{
        .name = try allocator.dupe(u8, name),
        .shape = try allocator.dupe(usize, shape),
        .dtype = try allocator.dupe(u8, "float32"),
        .values = try allocator.dupe(f32, values),
    });
}

fn loopBundle() !wsp.Bundle {
    const allocator = std.testing.allocator;
    var bundle = wsp.Bundle.init(allocator, "tiny_loop_mlp");
    try addTestTensor(&bundle, "layer1.weight", &[_]usize{ 4, 3 }, &[_]f32{
        0.9,  -0.1, 0.2,
        -0.2, 0.8,  -0.3,
        0.4,  0.3,  0.7,
        -0.6, 0.1,  0.5,
    });
    try addTestTensor(&bundle, "layer1.bias", &[_]usize{4}, &[_]f32{ -0.5, -0.2, 0.05, 0.0 });
    try addTestTensor(&bundle, "layer2.weight", &[_]usize{ 2, 4 }, &[_]f32{
        2.5, -0.3, 0.2,  0.4,
        0.0, 0.25, -0.1, 0.8,
    });
    try addTestTensor(&bundle, "layer2.bias", &[_]usize{2}, &[_]f32{ 0.0, 0.5 });
    return bundle;
}

test "project_out matches reference formula on both axes" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var tensor = wsp.Tensor{
        .name = try allocator.dupe(u8, "m"),
        .shape = try allocator.dupe(usize, &[_]usize{ 2, 2 }),
        .dtype = try allocator.dupe(u8, "float32"),
        .values = try allocator.dupe(f32, &[_]f32{ 1, 2, 3, 4 }),
    };
    defer tensor.deinit(allocator);

    const changed_input = try applyProjectOut(a, &tensor, .input, &[_]f32{ 1, 0 });
    try std.testing.expectEqual(@as(usize, 2), changed_input);
    try std.testing.expectApproxEqAbs(@as(f32, 0), tensor.values[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2), tensor.values[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0), tensor.values[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 4), tensor.values[3], 1e-6);

    @memcpy(tensor.values, &[_]f32{ 1, 2, 3, 4 });
    const changed_output = try applyProjectOut(a, &tensor, .output, &[_]f32{ 1, 0 });
    try std.testing.expectEqual(@as(usize, 2), changed_output);
    try std.testing.expectApproxEqAbs(@as(f32, 0), tensor.values[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0), tensor.values[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 3), tensor.values[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 4), tensor.values[3], 1e-6);

    // A shorter direction is zero-padded: [1] behaves as [1, 0].
    var wide = wsp.Tensor{
        .name = try allocator.dupe(u8, "w"),
        .shape = try allocator.dupe(usize, &[_]usize{ 2, 3 }),
        .dtype = try allocator.dupe(u8, "float32"),
        .values = try allocator.dupe(f32, &[_]f32{ 1, 2, 3, 4, 5, 6 }),
    };
    defer wide.deinit(allocator);
    const changed_padded = try applyProjectOut(a, &wide, .input, &[_]f32{1});
    try std.testing.expectEqual(@as(usize, 2), changed_padded);
    try std.testing.expectApproxEqAbs(@as(f32, 0), wide.values[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2), wide.values[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0), wide.values[3], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 5), wide.values[4], 1e-6);
}

test "search breaks the loop tie using the top jspace direction" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var bundle = try loopBundle();
    defer bundle.deinit();
    const before_fp = try bundle.fingerprintHex(a);

    const result = try run(a, &bundle, .{
        .input = &[_]f32{ 1, 0, -1 },
        .candidates = 3,
        .goal = .margin,
        .top_k = 2,
        .max_passes = 9,
    });
    try std.testing.expectEqual(@as(usize, 1), result.candidates.len); // rank-1 Jacobian
    try std.testing.expectEqual(@as(usize, 0), result.best_index);
    try std.testing.expect(result.base.margin < 1e-4);
    try std.testing.expect(result.candidates[0].margin > 0.5);
    try std.testing.expect(result.candidates[0].improvement > 0.5);
    try std.testing.expect(result.candidates[0].changed_params > 0);
    try std.testing.expectEqual(@as(usize, 9), result.passes_used);
    try std.testing.expectEqual(@as(usize, 7), result.jspace_passes);
    try std.testing.expectEqualStrings("layer1.weight", result.tensor);

    // Search is read-only on the caller's bundle.
    const after_fp = try bundle.fingerprintHex(a);
    try std.testing.expectEqualStrings(before_fp, after_fp);

    const entropy_result = try run(a, &bundle, .{
        .input = &[_]f32{ 1, 0, -1 },
        .candidates = 2,
        .goal = .entropy,
        .top_k = 2,
        .max_passes = 9,
    });
    try std.testing.expectEqual(@as(usize, 0), entropy_result.best_index);
    try std.testing.expect(entropy_result.candidates[0].improvement > 0.03);
    try std.testing.expect(entropy_result.candidates[0].entropy < entropy_result.base.entropy);
}

test "search selects the candidate with the largest improvement" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var bundle = wsp.Bundle.init(allocator, "rank2");
    defer bundle.deinit();
    try addTestTensor(&bundle, "layer1.weight", &[_]usize{ 2, 2 }, &[_]f32{ 2, 0, 0, 1 });
    try addTestTensor(&bundle, "layer1.bias", &[_]usize{2}, &[_]f32{ 1, 1 });
    try addTestTensor(&bundle, "layer2.weight", &[_]usize{ 2, 2 }, &[_]f32{ 1, 0, 0, 0.5 });
    try addTestTensor(&bundle, "layer2.bias", &[_]usize{2}, &[_]f32{ 0, 0 });

    const result = try run(a, &bundle, .{
        .input = &[_]f32{ 1, 2 },
        .candidates = 3,
        .goal = .margin,
        .top_k = 2,
        .max_passes = 8,
    });
    try std.testing.expectEqual(@as(usize, 2), result.candidates.len); // rank-2 Jacobian
    try std.testing.expectEqual(@as(usize, 1), result.best_index); // rank 2 improves more
    try std.testing.expectEqual(@as(usize, 2), result.candidates[result.best_index].rank);
    try std.testing.expect(result.candidates[0].improvement < 0);
    try std.testing.expect(result.candidates[1].improvement > 0.9);
    // Finite differences run in f32, so singular values carry ~1e-3 noise.
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), result.candidates[0].singular_value, 1e-2);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), result.candidates[1].singular_value, 1e-2);
    try std.testing.expectEqual(@as(usize, 8), result.passes_used);
}

test "search enforces the total pass budget" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var bundle = try loopBundle();
    defer bundle.deinit();
    try std.testing.expectError(error.BudgetExceeded, run(a, &bundle, .{
        .input = &[_]f32{ 1, 0, -1 },
        .candidates = 1,
        .max_passes = 8,
    }));
    try std.testing.expectError(error.InvalidCandidateCount, run(a, &bundle, .{
        .input = &[_]f32{ 1, 0, -1 },
        .candidates = 0,
    }));
}
