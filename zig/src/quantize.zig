//! GGML block quantization (write side).
//!
//! Q8_0 layout (34 bytes per 32 values): f16 scale + 32 int8 values.
//! The scale is stored as f16, so quantization uses the *rounded* scale for
//! the integer values, exactly like llama.cpp does.

const std = @import("std");

pub const QK8_0 = 32;
pub const Q8_0_BLOCK_BYTES = 34;

pub fn q8_0ByteLen(numel: usize) usize {
    return (numel / QK8_0) * Q8_0_BLOCK_BYTES;
}

/// Quantize f32 values into Q8_0 blocks. `values.len` must be a multiple of 32.
pub fn quantizeQ8_0(allocator: std.mem.Allocator, values: []const f32) ![]u8 {
    if (values.len % QK8_0 != 0) return error.NotBlockAligned;
    const out = try allocator.alloc(u8, q8_0ByteLen(values.len));
    errdefer allocator.free(out);

    var block: usize = 0;
    while (block * QK8_0 < values.len) : (block += 1) {
        const src = values[block * QK8_0 ..][0..QK8_0];
        var amax: f32 = 0;
        for (src) |v| amax = @max(amax, @abs(v));
        const d: f16 = @floatCast(amax / 127.0);
        const d_back: f32 = @floatCast(d);
        const id: f32 = if (d_back != 0) 1.0 / d_back else 0;

        const base = block * Q8_0_BLOCK_BYTES;
        std.mem.writeInt(u16, out[base..][0..2], @bitCast(d), .little);
        for (src, 0..) |v, j| {
            const q: i32 = @intFromFloat(@round(v * id));
            const clamped: i8 = @intCast(@max(-127, @min(127, q)));
            out[base + 2 + j] = @bitCast(clamped);
        }
    }
    return out;
}

test "q8_0 roundtrip is close to the original" {
    const dequant = @import("dequant.zig");
    const allocator = std.testing.allocator;
    var values: [64]f32 = undefined;
    for (&values, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 32)) * 0.037;

    const encoded = try quantizeQ8_0(allocator, &values);
    defer allocator.free(encoded);
    try std.testing.expectEqual(@as(usize, 68), encoded.len);

    var decoded: [64]f32 = undefined;
    dequant.dequantQ8_0(encoded, &decoded);
    for (values, decoded) |original, restored| {
        try std.testing.expectApproxEqAbs(original, restored, 0.02);
    }
}

test "q8_0 rejects partial blocks" {
    const allocator = std.testing.allocator;
    var values: [10]f32 = undefined;
    for (&values) |*v| v.* = 1;
    try std.testing.expectError(error.NotBlockAligned, quantizeQ8_0(allocator, &values));
}
