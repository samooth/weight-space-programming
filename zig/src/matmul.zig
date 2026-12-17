//! Portable SIMD-friendly matrix–vector kernels.
//!
//! `@Vector` lowers to the target's SIMD instructions (SSE/AVX/NEON) and falls
//! back to scalar code elsewhere, so the same source runs on any CPU.

const std = @import("std");

const lanes = 8;
const Vec = @Vector(lanes, f32);

/// Dot product with a vectorized main loop and a scalar tail.
pub fn dot(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var acc: Vec = @splat(0);
    var i: usize = 0;
    while (i + lanes <= a.len) : (i += lanes) {
        const va: Vec = a[i..][0..lanes].*;
        const vb: Vec = b[i..][0..lanes].*;
        acc += va * vb;
    }
    var sum: f32 = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) sum += a[i] * b[i];
    return sum;
}

/// out[r] = dot(weight[r * x.len ..], x) (+ bias[r] when provided).
pub fn matvec(
    out: []f32,
    weight: []const f32,
    x: []const f32,
    bias: ?[]const f32,
) void {
    const in_dim = x.len;
    std.debug.assert(weight.len >= out.len * in_dim);
    for (0..out.len) |r| {
        var value = dot(weight[r * in_dim ..][0..in_dim], x);
        if (bias) |b| value += b[r];
        out[r] = value;
    }
}

test "dot and matvec match the naive implementation" {
    var weight: [12]f32 = undefined;
    var x: [3]f32 = undefined;
    var bias: [4]f32 = undefined;
    for (&weight, 0..) |*w, i| w.* = @as(f32, @floatFromInt((i * 7) % 11)) - 3.5;
    for (&x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i + 1)) * 0.3;
    for (&bias, 0..) |*b, i| b.* = @as(f32, @floatFromInt(i)) * 0.1;

    var out: [4]f32 = undefined;
    matvec(&out, &weight, &x, &bias);
    for (0..4) |r| {
        var expected: f32 = bias[r];
        for (0..3) |c| expected += weight[r * 3 + c] * x[c];
        try std.testing.expectApproxEqAbs(expected, out[r], 1e-5);
    }
}
