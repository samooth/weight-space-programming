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

// ---------------------------------------------------------------------------
// Q4_K: 256-value super-block, 144 bytes
//   d f16 | dmin f16 | scales 12B | qs 128B
//   dequant: x = d*sc[j]*q - dmin*mn[j]
// ---------------------------------------------------------------------------

pub const QK_K = 256;
pub const Q4_K_BLOCK_BYTES = 144;

pub fn q4_KByteLen(numel: usize) usize {
    return (numel / QK_K) * Q4_K_BLOCK_BYTES;
}

fn packScaleMin(dst: []u8, sc: [8]u8, mn: [8]u8) void {
    for (0..4) |j| {
        dst[j] = sc[j] | ((sc[j + 4] >> 4) << 6);
        dst[j + 4] = mn[j] | ((mn[j + 4] >> 4) << 6);
        dst[j + 8] = (sc[j + 4] & 0x0F) | ((mn[j + 4] & 0x0F) << 4);
    }
}

/// Quantize f32 values into Q4_K super-blocks. `values.len` must be a multiple
/// of 256. Scales and mins are 6-bit values with f16 super-scales.
pub fn quantizeQ4_K(allocator: std.mem.Allocator, values: []const f32) ![]u8 {
    if (values.len % QK_K != 0) return error.NotBlockAligned;
    const out = try allocator.alloc(u8, q4_KByteLen(values.len));
    errdefer allocator.free(out);

    var block: usize = 0;
    while (block * QK_K < values.len) : (block += 1) {
        const src = values[block * QK_K ..][0..QK_K];
        const base = block * Q4_K_BLOCK_BYTES;

        var scales: [8]f32 = undefined;
        var mins: [8]f32 = undefined;
        for (0..8) |j| {
            const sub = src[j * 32 ..][0..32];
            var lo: f32 = sub[0];
            var hi: f32 = sub[0];
            for (sub) |v| {
                lo = @min(lo, v);
                hi = @max(hi, v);
            }
            const m = @max(0, -lo);
            mins[j] = m;
            scales[j] = (hi + m) / 15.0;
        }
        var max_scale: f32 = 0;
        var max_min: f32 = 0;
        for (scales) |v| max_scale = @max(max_scale, v);
        for (mins) |v| max_min = @max(max_min, v);

        const d16: f16 = @floatCast(max_scale / 63.0);
        const dmin16: f16 = @floatCast(max_min / 63.0);
        const d: f32 = @floatCast(d16);
        const dmin: f32 = @floatCast(dmin16);
        std.mem.writeInt(u16, out[base..][0..2], @bitCast(d16), .little);
        std.mem.writeInt(u16, out[base + 2 ..][0..2], @bitCast(dmin16), .little);

        var sc6: [8]u8 = undefined;
        var mn6: [8]u8 = undefined;
        for (0..8) |j| {
            sc6[j] = if (d > 0) @intFromFloat(@max(0, @min(63, @round(scales[j] / d)))) else 0;
            mn6[j] = if (dmin > 0) @intFromFloat(@max(0, @min(63, @round(mins[j] / dmin)))) else 0;
        }
        packScaleMin(out[base + 4 .. base + 16], sc6, mn6);

        for (0..8) |j| {
            const sub = src[j * 32 ..][0..32];
            const scale = d * @as(f32, @floatFromInt(sc6[j]));
            const min = dmin * @as(f32, @floatFromInt(mn6[j]));
            const inv: f32 = if (scale > 0) 1.0 / scale else 0;
            const group = j / 2;
            for (sub, 0..) |v, i| {
                const q: u8 = if (scale > 0)
                    @intFromFloat(@max(0, @min(15, @round((v + min) * inv))))
                else
                    0;
                const at = base + 16 + group * 32 + i;
                if (j % 2 == 0) {
                    out[at] = (out[at] & 0xF0) | q;
                } else {
                    out[at] = (out[at] & 0x0F) | (q << 4);
                }
            }
        }
    }
    return out;
}

test "q4_K roundtrip stays close" {
    const dequant = @import("dequant.zig");
    const allocator = std.testing.allocator;
    var values: [512]f32 = undefined;
    for (&values, 0..) |*v, i| {
        const x: f32 = @floatFromInt(@as(i32, @intCast(i % 64)) - 32);
        v.* = x * 0.05 + @as(f32, @floatFromInt(i / 64)) * 0.3;
    }
    const encoded = try quantizeQ4_K(allocator, &values);
    defer allocator.free(encoded);
    try std.testing.expectEqual(@as(usize, 288), encoded.len);

    var decoded: [512]f32 = undefined;
    dequant.dequantQ4_K(encoded, &decoded);
    for (values, decoded) |original, restored| {
        try std.testing.expectApproxEqAbs(original, restored, 0.15);
    }
}

test "q4_K rejects partial blocks" {
    const allocator = std.testing.allocator;
    var values: [100]f32 = undefined;
    for (&values) |*v| v.* = 1;
    try std.testing.expectError(error.NotBlockAligned, quantizeQ4_K(allocator, &values));
}
