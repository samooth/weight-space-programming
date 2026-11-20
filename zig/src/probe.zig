//! NumPy-compatible MLP forward pass, behavior computation and finite-difference
//! Jacobian analysis, implemented with the Zig standard library only.

const std = @import("std");
const wsp = @import("wsp.zig");
const hooks_mod = @import("hooks.zig");

pub const Activation = enum { relu, tanh, gelu, sigmoid, identity };

pub const TopK = struct {
    index: usize,
    label: []const u8,
    logit: f32,
    probability: f32,
};

pub const Behavior = struct {
    predicted: usize,
    predicted_label: []const u8,
    top_k: []TopK,
    entropy: f64,
    margin: f64,
    logit_norm: f64,
    probability_sum: f64,
};

pub fn deinitBehavior(allocator: std.mem.Allocator, b: *Behavior) void {
    for (b.top_k) |item| allocator.free(item.label);
    allocator.free(b.top_k);
}

pub const ProbeResult = struct {
    logits: []f32,
    behavior: Behavior,
    passes: usize,
    tokens: usize,
};

pub const Layer = struct {
    weight: *wsp.Tensor,
    bias: ?*wsp.Tensor,
};

fn activate(value: f32, kind: Activation) f32 {
    return switch (kind) {
        .relu => @max(0, value),
        .tanh => std.math.tanh(value),
        .identity => value,
        .sigmoid => 1.0 / (1.0 + @exp(-value)),
        .gelu => 0.5 * value * (1.0 + std.math.tanh(0.7978845608 * (value + 0.044715 * value * value * value))),
    };
}

pub fn inferLayers(allocator: std.mem.Allocator, bundle: *wsp.Bundle) ![]Layer {
    var layers = std.ArrayList(Layer).empty;
    errdefer layers.deinit(allocator);
    var index: usize = 1;
    while (true) : (index += 1) {
        const wname = try std.fmt.allocPrint(allocator, "layer{d}.weight", .{index});
        defer allocator.free(wname);
        const bname = try std.fmt.allocPrint(allocator, "layer{d}.bias", .{index});
        defer allocator.free(bname);
        const w = bundle.get(wname) orelse break;
        try layers.append(allocator, .{ .weight = w, .bias = bundle.get(bname) });
    }
    if (layers.items.len < 2) return error.NotAnMlp;
    return layers.toOwnedSlice(allocator);
}

pub fn forwardWithHooks(
    allocator: std.mem.Allocator,
    layers: []const Layer,
    input: []const f32,
    kind: Activation,
    hooks: hooks_mod.WspHooks,
) ![]f32 {
    if (input.len != layers[0].weight.shape[1]) return error.InputShapeMismatch;
    var current = try allocator.dupe(f32, input);

    for (layers, 0..) |layer, li| {
        const out_dim = layer.weight.shape[0];
        const in_dim = layer.weight.shape[1];
        const next = try allocator.alloc(f32, out_dim);
        errdefer allocator.free(next);
        for (0..out_dim) |r| {
            var sum: f32 = 0;
            const base = r * in_dim;
            for (0..in_dim) |c| sum += layer.weight.values[base + c] * current[c];
            if (layer.bias) |b| sum += b.values[r];
            next[r] = if (li + 1 < layers.len) activate(sum, kind) else sum;
        }
        hooks.layer(.{
            .layer_index = li,
            .input_dim = in_dim,
            .output_dim = out_dim,
        }, next);
        hooks.hidden(.{ .layer_index = li, .values = next });
        allocator.free(current);
        current = next;
    }
    hooks.logits(current);
    return current;
}

pub fn forward(
    allocator: std.mem.Allocator,
    layers: []const Layer,
    input: []const f32,
    kind: Activation,
) ![]f32 {
    return forwardWithHooks(allocator, layers, input, kind, .{});
}

pub fn softmax(allocator: std.mem.Allocator, logits: []const f32) ![]f32 {
    const out = try allocator.alloc(f32, logits.len);
    var max: f32 = -std.math.floatMax(f32);
    for (logits) |v| max = @max(max, v);
    var sum: f32 = 0;
    for (logits, 0..) |v, i| {
        out[i] = @exp(v - max);
        sum += out[i];
    }
    for (out) |*p| p.* /= sum;
    return out;
}

fn lessLogit(ctx: []const f32, a: usize, b: usize) bool {
    return ctx[a] > ctx[b];
}

pub fn behavior(
    allocator: std.mem.Allocator,
    logits: []const f32,
    top_k: usize,
    labels: ?[]const []const u8,
) !Behavior {
    const probs = try softmax(allocator, logits);
    defer allocator.free(probs);

    const order = try allocator.alloc(usize, logits.len);
    defer allocator.free(order);
    for (order, 0..) |*v, i| v.* = i;
    std.mem.sort(usize, order, logits, lessLogit);

    const k = @min(top_k, logits.len);
    var top = try allocator.alloc(TopK, k);
    for (0..k) |i| {
        const idx = order[i];
        const label = if (labels) |ls| blk: {
            if (idx < ls.len) break :blk try allocator.dupe(u8, ls[idx]);
            break :blk try std.fmt.allocPrint(allocator, "{d}", .{idx});
        } else try std.fmt.allocPrint(allocator, "{d}", .{idx});
        top[i] = .{ .index = idx, .label = label, .logit = logits[idx], .probability = probs[idx] };
    }

    var entropy: f64 = 0;
    var logit_norm: f64 = 0;
    var probability_sum: f64 = 0;
    for (logits, probs) |l, p| {
        logit_norm += @as(f64, l) * @as(f64, l);
        probability_sum += p;
        if (p > 0) entropy -= @as(f64, p) * @log(@as(f64, p));
    }
    const margin: f64 = if (logits.len > 1)
        @as(f64, logits[order[0]]) - @as(f64, logits[order[1]])
    else
        0;

    return .{
        .predicted = order[0],
        .predicted_label = top[0].label,
        .top_k = top,
        .entropy = entropy,
        .margin = margin,
        .logit_norm = @sqrt(logit_norm),
        .probability_sum = probability_sum,
    };
}

pub fn probeWithHooks(
    allocator: std.mem.Allocator,
    bundle: *wsp.Bundle,
    input: []const f32,
    kind: Activation,
    top_k: usize,
    labels: ?[]const []const u8,
    max_passes: ?usize,
    hooks: hooks_mod.WspHooks,
) !ProbeResult {
    if (max_passes) |limit| {
        if (limit < 1) return error.BudgetExceeded;
    }
    const layers = try inferLayers(allocator, bundle);
    defer allocator.free(layers);
    const logits = try forwardWithHooks(allocator, layers, input, kind, hooks);
    return .{
        .logits = logits,
        .behavior = try behavior(allocator, logits, top_k, labels),
        .passes = 1,
        .tokens = input.len,
    };
}

pub fn probe(
    allocator: std.mem.Allocator,
    bundle: *wsp.Bundle,
    input: []const f32,
    kind: Activation,
    top_k: usize,
    labels: ?[]const []const u8,
    max_passes: ?usize,
) !ProbeResult {
    if (max_passes) |limit| {
        if (limit < 1) return error.BudgetExceeded;
    }
    const layers = try inferLayers(allocator, bundle);
    defer allocator.free(layers);
    const logits = try forward(allocator, layers, input, kind);
    return .{
        .logits = logits,
        .behavior = try behavior(allocator, logits, top_k, labels),
        .passes = 1,
        .tokens = input.len,
    };
}

/// Finite-difference Jacobian J[d][i] = d logit_d / d input_i.
pub fn jacobian(
    allocator: std.mem.Allocator,
    bundle: *wsp.Bundle,
    input: []const f32,
    kind: Activation,
    max_passes: ?usize,
) !struct { matrix: []f32, rows: usize, cols: usize, passes: usize } {
    const eps: f32 = 1e-4;
    const base = try probe(allocator, bundle, input, kind, 2, null, null);
    defer allocator.free(base.logits);
    const rows = base.logits.len;
    const cols = input.len;
    const passes_needed = 1 + 2 * cols;
    if (max_passes) |limit| {
        if (passes_needed > limit) return error.BudgetExceeded;
    }

    const matrix = try allocator.alloc(f32, rows * cols);
    const perturbed = try allocator.dupe(f32, input);
    defer allocator.free(perturbed);
    for (0..cols) |c| {
        perturbed[c] += eps;
        const plus = try probe(allocator, bundle, perturbed, kind, 2, null, null);
        defer allocator.free(plus.logits);
        perturbed[c] -= 2 * eps;
        const minus = try probe(allocator, bundle, perturbed, kind, 2, null, null);
        defer allocator.free(minus.logits);
        perturbed[c] += eps;
        for (0..rows) |r| matrix[r * cols + c] = (plus.logits[r] - minus.logits[r]) / (2 * eps);
    }
    return .{ .matrix = matrix, .rows = rows, .cols = cols, .passes = passes_needed };
}

pub const Direction = struct {
    vector: []f32,
    singular_value: f64,
};

/// Top-k right-singular directions of J via power iteration on JᵀJ with deflation.
pub fn topSensitivityDirections(
    allocator: std.mem.Allocator,
    matrix: []const f32,
    rows: usize,
    cols: usize,
    count: usize,
    iterations: usize,
) ![]Direction {
    const a = try allocator.alloc(f64, cols * cols);
    defer allocator.free(a);
    for (0..cols) |c| {
        for (0..cols) |d| {
            var sum: f64 = 0;
            for (0..rows) |r| {
                sum += @as(f64, matrix[r * cols + c]) * @as(f64, matrix[r * cols + d]);
            }
            a[c * cols + d] = sum;
        }
    }

    var directions = std.ArrayList(Direction).empty;
    errdefer directions.deinit(allocator);
    const k = @min(count, cols);
    for (0..k) |_| {
        const v = try allocator.alloc(f64, cols);
        defer allocator.free(v);
        for (v, 0..) |*x, i| x.* = @floatFromInt(i + 1);
        var norm: f64 = 0;
        for (v) |x| norm += x * x;
        norm = @sqrt(norm);
        if (norm > 0) {
            for (v) |*x| x.* /= norm;
        }

        var eigenvalue: f64 = 0;
        for (0..iterations) |_| {
            const next = try allocator.alloc(f64, cols);
            defer allocator.free(next);
            for (0..cols) |c| {
                var sum: f64 = 0;
                for (0..cols) |d| sum += a[c * cols + d] * v[d];
                next[c] = sum;
            }
            norm = 0;
            for (next) |x| norm += x * x;
            norm = @sqrt(norm);
            if (norm < 1e-12) break;
            for (next) |*x| x.* /= norm;
            @memcpy(v, next);
        }
        eigenvalue = 0;
        for (0..cols) |c| {
            for (0..cols) |d| eigenvalue += v[c] * a[c * cols + d] * v[d];
        }
        if (eigenvalue < 1e-12) break;

        const out_v = try allocator.alloc(f32, cols);
        for (v, 0..) |x, i| out_v[i] = @floatCast(x);
        try directions.append(allocator, .{ .vector = out_v, .singular_value = @sqrt(eigenvalue) });

        // Deflate A by the discovered rank-1 component.
        for (0..cols) |c| {
            for (0..cols) |d| a[c * cols + d] -= eigenvalue * v[c] * v[d];
        }
    }
    return directions.toOwnedSlice(allocator);
}

/// Top right-singular direction of J via power iteration on J^T J.
pub fn topSensitivityDirection(
    allocator: std.mem.Allocator,
    matrix: []const f32,
    rows: usize,
    cols: usize,
    iterations: usize,
) !struct { vector: []f32, singular_value: f64 } {
    const v = try allocator.alloc(f32, cols);
    defer allocator.free(v);
    for (v, 0..) |*x, i| x.* = @floatFromInt(i + 1);
    var norm: f32 = 0;
    for (v) |x| norm += x * x;
    norm = @sqrt(norm);
    if (norm > 0) {
        for (v) |*x| x.* /= norm;
    }

    var singular: f64 = 0;
    for (0..iterations) |_| {
        const next = try allocator.alloc(f32, cols);
        defer allocator.free(next);
        for (0..cols) |c| {
            var sum: f32 = 0;
            for (0..rows) |r| {
                var jcv: f32 = 0;
                for (0..cols) |k| jcv += matrix[r * cols + k] * v[k];
                sum += matrix[r * cols + c] * jcv;
            }
            next[c] = sum;
        }
        norm = 0;
        for (next) |x| norm += x * x;
        norm = @sqrt(norm);
        if (norm < 1e-12) break;
        for (next) |*x| x.* /= norm;
        @memcpy(v, next);
        singular = norm;
    }
    return .{ .vector = try allocator.dupe(f32, v), .singular_value = @sqrt(@max(0, singular)) };
}

test "hooks receive layer activations and logits" {
    const Capture = struct {
        layers: usize = 0,
        hidden: usize = 0,
        logits: usize = 0,
    };
    const on_layer = struct {
        fn go(ctx: *anyopaque, event: hooks_mod.LayerEvent, values: []const f32) void {
            _ = event;
            _ = values;
            const c: *Capture = @ptrCast(@alignCast(ctx));
            c.layers += 1;
        }
    }.go;
    const on_hidden = struct {
        fn go(ctx: *anyopaque, event: hooks_mod.HiddenEvent) void {
            _ = event.values;
            const c: *Capture = @ptrCast(@alignCast(ctx));
            c.hidden += 1;
        }
    }.go;
    const on_logits = struct {
        fn go(ctx: *anyopaque, values: []const f32) void {
            _ = values;
            const c: *Capture = @ptrCast(@alignCast(ctx));
            c.logits += 1;
        }
    }.go;

    const allocator = std.testing.allocator;
    var bundle = wsp.Bundle.init(allocator, "tiny");
    defer bundle.deinit();
    const w1 = try allocator.alloc(f32, 4);
    @memcpy(w1, &[_]f32{ 1, 0, 0, 1 });
    try bundle.tensors.append(allocator, .{ .name = try allocator.dupe(u8, "layer1.weight"), .shape = try allocator.dupe(usize, &[_]usize{ 2, 2 }), .dtype = try allocator.dupe(u8, "float32"), .values = w1 });
    try bundle.tensors.append(allocator, .{ .name = try allocator.dupe(u8, "layer1.bias"), .shape = try allocator.dupe(usize, &[_]usize{2}), .dtype = try allocator.dupe(u8, "float32"), .values = try allocator.dupe(f32, &[_]f32{ 0, 0 }) });
    try bundle.tensors.append(allocator, .{ .name = try allocator.dupe(u8, "layer2.weight"), .shape = try allocator.dupe(usize, &[_]usize{ 2, 2 }), .dtype = try allocator.dupe(u8, "float32"), .values = try allocator.dupe(f32, &[_]f32{ 1, 0, 0, 1 }) });
    try bundle.tensors.append(allocator, .{ .name = try allocator.dupe(u8, "layer2.bias"), .shape = try allocator.dupe(usize, &[_]usize{2}), .dtype = try allocator.dupe(u8, "float32"), .values = try allocator.dupe(f32, &[_]f32{ 0, 0 }) });

    var capture = Capture{};
    var result = try probeWithHooks(allocator, &bundle, &[_]f32{ 1, 2 }, .relu, 2, null, 1, .{
        .ctx = &capture,
        .on_layer = on_layer,
        .on_hidden = on_hidden,
        .on_logits = on_logits,
    });
    defer allocator.free(result.logits);
    defer deinitBehavior(allocator, &result.behavior);
    try std.testing.expectEqual(@as(usize, 2), capture.layers);
    try std.testing.expectEqual(@as(usize, 2), capture.hidden);
    try std.testing.expectEqual(@as(usize, 1), capture.logits);
}

test "softmax sums to one" {
    const allocator = std.testing.allocator;
    const logits = [_]f32{ 1, 2, 3 };
    const p = try softmax(allocator, &logits);
    defer allocator.free(p);
    var sum: f32 = 0;
    for (p) |x| sum += x;
    try std.testing.expect(@abs(sum - 1.0) < 1e-6);
}
