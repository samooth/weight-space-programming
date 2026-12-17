//! GGML block dequantizers (bit-exact, pure Zig).
//!
//! Ported from zig-ai (``src/loader/gguf.zig``), MIT-licensed, authored by
//! the Weight-Space Programming Lab. Only the self-contained CPU
//! dequantizers are included; IQ-family types that need large lookup grids
//! are not.

const std = @import("std");

const ScaleMin = struct { d: u8, m: u8 };

const kvalues_fp4 = [_]i8{
    0, 1,  2,  3,  4,  6,  8,  12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

/// Dispatch a block dequantization by GGML type id.
pub fn dequantBlock(type_id: u32, bytes: []const u8, out: []f32) void {
    switch (type_id) {
        0 => dequantF32(bytes, out),
        1 => dequantF16(bytes, out),
        2 => dequantQ4_0(bytes, out),
        3 => dequantQ4_1(bytes, out),
        6 => dequantQ5_0(bytes, out),
        7 => dequantQ5_1(bytes, out),
        8 => dequantQ8_0(bytes, out),
        9 => dequantQ8_1(bytes, out),
        10 => dequantQ2_K(bytes, out),
        11 => dequantQ3_K(bytes, out),
        12 => dequantQ4_K(bytes, out),
        13 => dequantQ5_K(bytes, out),
        14 => dequantQ6_K(bytes, out),
        15 => dequantQ8_K(bytes, out),
        24 => dequantI8(bytes, out),
        25 => dequantI16(bytes, out),
        26 => dequantI32(bytes, out),
        27 => dequantI64(bytes, out),
        28 => dequantF64(bytes, out),
        30 => dequantBF16(bytes, out),
        39 => dequantMxfp4(bytes, out),
        else => @panic("unsupported GGML type"),
    }
}

pub fn dequantF16(bytes: []const u8, out: []f32) void {
    for (0..out.len) |i| {
        const bits = std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little);
        out[i] = @floatCast(@as(f16, @bitCast(bits)));
    }
}

pub fn dequantBF16(bytes: []const u8, out: []f32) void {
    for (0..out.len) |i| {
        const bits = std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little);
        const f32_bits = @as(u32, @as(u32, bits) << 16);
        out[i] = @as(f32, @bitCast(f32_bits));
    }
}

pub fn dequantF32(bytes: []const u8, out: []f32) void {
    @memcpy(std.mem.sliceAsBytes(out), bytes[0 .. out.len * 4]);
}

pub fn dequantMxfp4(bytes: []const u8, out: []f32) void {
    const block = 32;
    const block_bytes = 17;
    var i: usize = 0;
    while (i < out.len) : (i += block) {
        const e = bytes[(i / block) * block_bytes];
        const qs = bytes[(i / block) * block_bytes + 1 ..];
        const n = @min(block, out.len - i);
        // E8M0 a f32 (espejo de ggml_e8m0_to_fp32_half).
        const bits: u32 = if (e < 2)
            (@as(u32, 0x0020_0000) << @as(u5, @intCast(e)))
        else
            (@as(u32, @intCast(e - 1)) << 23);
        const d: f32 = @bitCast(bits);
        for (0..n) |j| {
            const byte = qs[j / 2];
            const nib: u8 = if (j % 2 == 0) byte & 0x0F else byte >> 4;
            out[i + j] = @as(f32, @floatFromInt(kvalues_fp4[nib])) * d;
        }
    }
}

pub fn dequantNvfp4(bytes: []const u8, out: []f32) void {
    const block = 64;
    const qk_sub = 16;
    const block_bytes = 18;
    var i: usize = 0;
    while (i < out.len) : (i += block) {
        for (0..2) |si| {
            const ue = bytes[(i / block) * block_bytes + si];
            const d = ue4m3_to_fp32(ue);
            const qs = bytes[(i / block) * block_bytes + 2 + si * 8 ..];
            const base = i + si * qk_sub;
            const n = @min(qk_sub, out.len - base);
            for (0..n) |j| {
                const byte = qs[j / 2];
                const nib: u8 = if (j % 2 == 0) byte & 0x0F else byte >> 4;
                out[base + j] = @as(f32, @floatFromInt(kvalues_fp4[nib])) * d;
            }
        }
    }
}

pub fn dequantF64(bytes: []const u8, out: []f32) void {
    for (0..out.len) |i| {
        const bits = std.mem.readInt(u64, bytes[i * 8 ..][0..8], .little);
        out[i] = @floatCast(@as(f64, @bitCast(bits)));
    }
}

pub fn dequantI8(bytes: []const u8, out: []f32) void {
    for (0..out.len) |i| {
        out[i] = @floatFromInt(@as(i8, @bitCast(bytes[i])));
    }
}

pub fn dequantI16(bytes: []const u8, out: []f32) void {
    for (0..out.len) |i| {
        out[i] = @floatFromInt(std.mem.readInt(i16, bytes[i * 2 ..][0..2], .little));
    }
}

pub fn dequantI32(bytes: []const u8, out: []f32) void {
    for (0..out.len) |i| {
        out[i] = @floatFromInt(std.mem.readInt(i32, bytes[i * 4 ..][0..4], .little));
    }
}

pub fn dequantI64(bytes: []const u8, out: []f32) void {
    for (0..out.len) |i| {
        out[i] = @floatFromInt(std.mem.readInt(i64, bytes[i * 8 ..][0..8], .little));
    }
}

pub fn dequantQ5_0(bytes: []const u8, out: []f32) void {
    const block = 32;
    const block_bytes = 22;
    var i: usize = 0;
    while (i < out.len) : (i += block) {
        const base = (i / block) * block_bytes;
        const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes[base..][0..2], .little))));
        const qh = std.mem.readInt(u32, bytes[base + 2 ..][0..4], .little);
        const qs = bytes[base + 6 ..];
        const n = @min(block, out.len - i);
        const half = @min(block / 2, n);
        for (0..half) |j| {
            const xh_0: i32 = @as(i32, @intCast((qh >> @intCast(j)) & 1)) << 4;
            const xh_1: i32 = @as(i32, @intCast((qh >> @intCast(j + 16)) & 1)) << 4;
            const lo: i32 = @as(i32, qs[j] & 0x0F) | xh_0;
            const hi: i32 = @as(i32, qs[j] >> 4) | xh_1;
            out[i + j] = d * @as(f32, @floatFromInt(lo - 16));
            if (j + 16 < n) out[i + j + 16] = d * @as(f32, @floatFromInt(hi - 16));
        }
    }
}

pub fn dequantQ5_1(bytes: []const u8, out: []f32) void {
    const block = 32;
    const block_bytes = 24;
    var i: usize = 0;
    while (i < out.len) : (i += block) {
        const base = (i / block) * block_bytes;
        const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes[base..][0..2], .little))));
        const m: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes[base + 2 ..][0..2], .little))));
        const qh = std.mem.readInt(u32, bytes[base + 4 ..][0..4], .little);
        const qs = bytes[base + 8 ..];
        const n = @min(block, out.len - i);
        const half = @min(block / 2, n);
        for (0..half) |j| {
            const xh_0: i32 = @as(i32, @intCast((qh >> @intCast(j)) & 1)) << 4;
            const xh_1: i32 = @as(i32, @intCast((qh >> @intCast(j + 16)) & 1)) << 4;
            const lo: i32 = @as(i32, qs[j] & 0x0F) | xh_0;
            const hi: i32 = @as(i32, qs[j] >> 4) | xh_1;
            out[i + j] = d * @as(f32, @floatFromInt(lo)) + m;
            if (j + 16 < n) out[i + j + 16] = d * @as(f32, @floatFromInt(hi)) + m;
        }
    }
}

pub fn dequantQ8_0(bytes: []const u8, out: []f32) void {
    const block = 32;
    const block_bytes = 34;
    var i: usize = 0;
    while (i < out.len) : (i += block) {
        const d_bits = std.mem.readInt(u16, bytes[(i / block) * block_bytes ..][0..2], .little);
        const d: f32 = @floatCast(@as(f16, @bitCast(d_bits)));
        const qs = bytes[(i / block) * block_bytes + 2 ..];
        const n = @min(block, out.len - i);
        for (0..n) |j| {
            if (!std.math.isFinite(d)) {
                out[i + j] = 0.0;
            } else {
                out[i + j] = d * @as(f32, @floatFromInt(@as(i8, @bitCast(qs[j]))));
            }
        }
        // Count inf d
        if (i == 0 and !std.math.isFinite(d)) {
            // debug
        }
    }
}

pub fn dequantQ8_1(bytes: []const u8, out: []f32) void {
    const block = 32;
    const block_bytes = 36;
    var i: usize = 0;
    while (i < out.len) : (i += block) {
        const base = (i / block) * block_bytes;
        const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes[base..][0..2], .little))));
        const s: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes[base + 2 ..][0..2], .little))));
        const qs = bytes[base + 4 ..];
        const n = @min(block, out.len - i);
        for (0..n) |j| {
            out[i + j] = d * @as(f32, @floatFromInt(@as(i8, @bitCast(qs[j])))) + s;
        }
    }
}

pub fn dequantQ4_0(bytes: []const u8, out: []f32) void {
    const block = 32;
    const block_bytes = 18;
    var i: usize = 0;
    while (i < out.len) : (i += block) {
        const d_bits = std.mem.readInt(u16, bytes[(i / block) * block_bytes ..][0..2], .little);
        const d: f32 = @floatCast(@as(f16, @bitCast(d_bits)));
        const qs = bytes[(i / block) * block_bytes + 2 ..];
        const n = @min(block, out.len - i);
        const half = @min(block / 2, n);
        for (0..half) |j| {
            const lo = @as(i8, @intCast(qs[j] & 0x0F)) - 8;
            const hi = @as(i8, @intCast(qs[j] >> 4)) - 8;
            out[i + j] = d * @as(f32, @floatFromInt(lo));
            if (j + 16 < n) out[i + j + 16] = d * @as(f32, @floatFromInt(hi));
        }
    }
}

pub fn dequantQ4_1(bytes: []const u8, out: []f32) void {
    const block = 32;
    const block_bytes = 20;
    var i: usize = 0;
    while (i < out.len) : (i += block) {
        const base = (i / block) * block_bytes;
        const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes[base..][0..2], .little))));
        const m: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes[base + 2 ..][0..2], .little))));
        const qs = bytes[base + 4 ..];
        const n = @min(block, out.len - i);
        const half = @min(block / 2, n);
        for (0..half) |j| {
            const lo: i32 = @intCast(qs[j] & 0x0F);
            const hi: i32 = @intCast(qs[j] >> 4);
            out[i + j] = d * @as(f32, @floatFromInt(lo)) + m;
            if (j + 16 < n) out[i + j + 16] = d * @as(f32, @floatFromInt(hi)) + m;
        }
    }
}

inline fn putTail(out: []f32, base: usize, nv: usize, off: usize, v: f32) void {
    if (off < nv) out[base + off] = v;
}

pub fn dequantQ4_K(bytes: []const u8, out: []f32) void {
    const qk = 256;
    const block_bytes = 144;
    var i: usize = 0;
    var nb: usize = 0;
    while (i < out.len) : (i += qk) {
        const nv = @min(qk, out.len - i);
        const base = nb * block_bytes;
        const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes[base..][0..2], .little))));
        const min: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes[base + 2 ..][0..2], .little))));
        const scales = bytes[base + 4 .. base + 16];
        const qs = bytes[base + 16 .. base + 144];
        var is: usize = 0;
        var j: usize = 0;
        while (j < qk) : (j += 64) {
            const s1 = getScaleMinK4(is + 0, scales);
            const d1 = d * @as(f32, @floatFromInt(s1.d));
            const m1 = min * @as(f32, @floatFromInt(s1.m));
            const s2 = getScaleMinK4(is + 1, scales);
            const d2 = d * @as(f32, @floatFromInt(s2.d));
            const m2 = min * @as(f32, @floatFromInt(s2.m));
            const q = qs[(j / 64) * 32 ..];
            for (0..32) |l| {
                putTail(out, i, nv, j + l, d1 * @as(f32, @floatFromInt(q[l] & 0xF)) - m1);
                putTail(out, i, nv, j + 32 + l, d2 * @as(f32, @floatFromInt(q[l] >> 4)) - m2);
            }
            is += 2;
        }
        nb += 1;
    }
}

pub fn dequantQ6_K(bytes: []const u8, out: []f32) void {
    const qk = 256;
    const block_bytes = 210;
    var i: usize = 0;
    var nb: usize = 0;
    while (i < out.len) : (i += qk) {
        const nv = @min(qk, out.len - i);
        const base = nb * block_bytes;
        const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes[base + 208 ..][0..2], .little))));
        const ql = bytes[base .. base + 128];
        const qh = bytes[base + 128 .. base + 192];
        const sc = bytes[base + 192 .. base + 208];
        var n: usize = 0;
        while (n < qk) : (n += 128) {
            const ql2 = ql[(n / 128) * 64 ..];
            const qh2 = qh[(n / 128) * 32 ..];
            const sc2 = sc[(n / 128) * 8 ..];
            for (0..32) |l| {
                const is = l / 16;
                const q1: f32 = @floatFromInt(@as(i8, @bitCast((ql2[l] & 0xF) | ((qh2[l] >> 0) & 3) << 4)) - 32);
                const q2: f32 = @floatFromInt(@as(i8, @bitCast((ql2[l + 32] & 0xF) | ((qh2[l] >> 2) & 3) << 4)) - 32);
                const q3: f32 = @floatFromInt(@as(i8, @bitCast((ql2[l] >> 4) | ((qh2[l] >> 4) & 3) << 4)) - 32);
                const q4: f32 = @floatFromInt(@as(i8, @bitCast((ql2[l + 32] >> 4) | ((qh2[l] >> 6) & 3) << 4)) - 32);
                putTail(out, i, nv, n + l, d * @as(f32, @floatFromInt(@as(i8, @bitCast(sc2[is + 0])))) * q1);
                putTail(out, i, nv, n + l + 32, d * @as(f32, @floatFromInt(@as(i8, @bitCast(sc2[is + 2])))) * q2);
                putTail(out, i, nv, n + l + 64, d * @as(f32, @floatFromInt(@as(i8, @bitCast(sc2[is + 4])))) * q3);
                putTail(out, i, nv, n + l + 96, d * @as(f32, @floatFromInt(@as(i8, @bitCast(sc2[is + 6])))) * q4);
            }
        }
        nb += 1;
    }
}

pub fn dequantQ2_K(bytes: []const u8, out: []f32) void {
    const qk = 256;
    const block_bytes = 84;
    var i: usize = 0;
    var nb: usize = 0;
    while (i < out.len) : (i += qk) {
        const nv = @min(qk, out.len - i);
        const base = nb * block_bytes;
        const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes[base + 80 ..][0..2], .little))));
        const min: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes[base + 82 ..][0..2], .little))));
        const scales = bytes[base .. base + 16];
        const qs = bytes[base + 16 .. base + 80];
        var is: usize = 0;
        var n: usize = 0;
        while (n < qk) : (n += 128) {
            var shift: u8 = 0;
            for (0..4) |j| {
                const sc1 = scales[is];
                is += 1;
                const dl = d * @as(f32, @floatFromInt(sc1 & 0xF));
                const ml = min * @as(f32, @floatFromInt(sc1 >> 4));
                const sc2 = scales[is];
                is += 1;
                const dl2 = d * @as(f32, @floatFromInt(sc2 & 0xF));
                const ml2 = min * @as(f32, @floatFromInt(sc2 >> 4));
                const q = qs[(n / 128) * 32 ..];
                for (0..16) |l| {
                    const q1: i32 = @intCast((q[l] >> @as(u3, @intCast(shift))) & 3);
                    const q2: i32 = @intCast((q[l + 16] >> @as(u3, @intCast(shift))) & 3);
                    putTail(out, i, nv, n + j * 32 + l, dl * @as(f32, @floatFromInt(q1)) - ml);
                    putTail(out, i, nv, n + j * 32 + 16 + l, dl2 * @as(f32, @floatFromInt(q2)) - ml2);
                }
                shift += 2;
            }
        }
        nb += 1;
    }
}

pub fn dequantQ3_K(bytes: []const u8, out: []f32) void {
    const qk = 256;
    const block_bytes = 110;
    var i: usize = 0;
    var nb: usize = 0;
    while (i < out.len) : (i += qk) {
        const nv = @min(qk, out.len - i);
        const base = nb * block_bytes;
        const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes[base + 108 ..][0..2], .little))));
        const hmask = bytes[base .. base + 32];
        const qs = bytes[base + 32 .. base + 96];
        const scales = bytes[base + 96 .. base + 108];
        // Reordenamiento de escalas (16 i8) fiel al C de ggml
        const kmask1: u32 = 0x03030303;
        const kmask2: u32 = 0x0f0f0f0f;
        var aux: [4]u32 = undefined;
        var aux_bytes = std.mem.sliceAsBytes(aux[0..4]);
        @memcpy(aux_bytes[0..12], scales);
        const tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const scales16 = std.mem.sliceAsBytes(aux[0..4]);
        var is: usize = 0;
        var m: u8 = 1;
        var n: usize = 0;
        while (n < qk) : (n += 128) {
            var shift: u8 = 0;
            for (0..4) |j| {
                const dl = d * @as(f32, @floatFromInt(@as(i8, @bitCast(scales16[is])) - 32));
                is += 1;
                const dl2 = d * @as(f32, @floatFromInt(@as(i8, @bitCast(scales16[is])) - 32));
                is += 1;
                const q = qs[(n / 128) * 32 ..];
                for (0..16) |l| {
                    const q1: i32 = @intCast((q[l] >> @as(u3, @intCast(shift))) & 3);
                    const q2: i32 = @intCast((q[l + 16] >> @as(u3, @intCast(shift))) & 3);
                    const h1: i32 = if (hmask[l] & m != 0) 0 else 4;
                    const h2: i32 = if (hmask[l + 16] & m != 0) 0 else 4;
                    putTail(out, i, nv, n + j * 32 + l, dl * @as(f32, @floatFromInt(q1 - h1)));
                    putTail(out, i, nv, n + j * 32 + 16 + l, dl2 * @as(f32, @floatFromInt(q2 - h2)));
                }
                shift += 2;
                m <<= 1;
            }
        }
        nb += 1;
    }
}

pub fn dequantQ8_K(bytes: []const u8, out: []f32) void {
    const qk = 256;
    const block_bytes = 292;
    var i: usize = 0;
    var nb: usize = 0;
    while (i < out.len) : (i += qk) {
        const nv = @min(qk, out.len - i);
        const base = nb * block_bytes;
        const d: f32 = @as(f32, @bitCast(std.mem.readInt(u32, bytes[base..][0..4], .little)));
        const qs = bytes[base + 4 .. base + 4 + qk];
        for (0..qk) |j| {
            putTail(out, i, nv, j, d * @as(f32, @floatFromInt(@as(i8, @bitCast(qs[j])))));
        }
        nb += 1;
    }
}

fn ue4m3_to_fp32(x: u8) f32 {
    if (x == 0 or x == 0x7F) return 0.0;
    const exp: i32 = @intCast((x >> 3) & 0xF);
    const man: i32 = @intCast(x & 0x7);
    if (exp == 0) return std.math.ldexp(@as(f32, @floatFromInt(man)), -9);
    return std.math.ldexp(@as(f32, @floatFromInt(man + 8)), exp - 7 - 3 - 1);
}

pub fn dequantQ5_K(bytes: []const u8, out: []f32) void {
    const qk = 256;
    const block_bytes = 176;
    var i: usize = 0;
    var nb: usize = 0;
    while (i < out.len) : (i += qk) {
        const nv = @min(qk, out.len - i);
        const base = nb * block_bytes;
        const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes[base..][0..2], .little))));
        const min: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes[base + 2 ..][0..2], .little))));
        const scales = bytes[base + 4 .. base + 16];
        const qh = bytes[base + 16 .. base + 48];
        const qs = bytes[base + 48 .. base + 176];
        var is: usize = 0;
        var bit1: u8 = 1;
        var bit2: u8 = 2;
        var j: usize = 0;
        while (j < qk) : (j += 64) {
            const s1 = getScaleMinK4(is + 0, scales);
            const d1 = d * @as(f32, @floatFromInt(s1.d));
            const m1 = min * @as(f32, @floatFromInt(s1.m));
            const s2 = getScaleMinK4(is + 1, scales);
            const d2 = d * @as(f32, @floatFromInt(s2.d));
            const m2 = min * @as(f32, @floatFromInt(s2.m));
            const ql = qs[(j / 64) * 32 ..];
            for (0..32) |l| {
                const v1: f32 = @floatFromInt((ql[l] & 0xF) + @as(u8, @intFromBool(qh[l] & bit1 != 0)) * 16);
                const v2: f32 = @floatFromInt((ql[l] >> 4) + @as(u8, @intFromBool(qh[l] & bit2 != 0)) * 16);
                putTail(out, i, nv, j + l, d1 * v1 - m1);
                putTail(out, i, nv, j + 32 + l, d2 * v2 - m2);
            }
            is += 2;
            bit1 <<= 2;
            bit2 <<= 2;
        }
        nb += 1;
    }
}

fn getScaleMinK4(j: usize, q: []const u8) ScaleMin {
    if (j < 4) {
        return .{ .d = q[j] & 63, .m = q[j + 4] & 63 };
    }
    return .{
        .d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
        .m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
    };
}

/// Block layout for a supported GGML type: (block elements, bytes per block).
pub fn blockLayout(type_id: u32) ?struct { block_size: usize, type_size: usize } {
    return switch (type_id) {
        0 => .{ .block_size = 1, .type_size = 4 }, // F32
        1 => .{ .block_size = 1, .type_size = 2 }, // F16
        2 => .{ .block_size = 32, .type_size = 18 }, // Q4_0
        3 => .{ .block_size = 32, .type_size = 20 }, // Q4_1
        6 => .{ .block_size = 32, .type_size = 22 }, // Q5_0
        7 => .{ .block_size = 32, .type_size = 24 }, // Q5_1
        8 => .{ .block_size = 32, .type_size = 34 }, // Q8_0
        9 => .{ .block_size = 32, .type_size = 36 }, // Q8_1
        10 => .{ .block_size = 256, .type_size = 84 }, // Q2_K
        11 => .{ .block_size = 256, .type_size = 110 }, // Q3_K
        12 => .{ .block_size = 256, .type_size = 144 }, // Q4_K
        13 => .{ .block_size = 256, .type_size = 176 }, // Q5_K
        14 => .{ .block_size = 256, .type_size = 210 }, // Q6_K
        15 => .{ .block_size = 256, .type_size = 292 }, // Q8_K
        24 => .{ .block_size = 1, .type_size = 1 }, // I8
        25 => .{ .block_size = 1, .type_size = 2 }, // I16
        26 => .{ .block_size = 1, .type_size = 4 }, // I32
        27 => .{ .block_size = 1, .type_size = 8 }, // I64
        28 => .{ .block_size = 1, .type_size = 8 }, // F64
        30 => .{ .block_size = 1, .type_size = 2 }, // BF16
        39 => .{ .block_size = 32, .type_size = 17 }, // MXFP4
        else => null,
    };
}

test "K-quant dequant matches the reference implementation" {
    const Case = struct { type_id: u32, block_bytes: usize, scale_offsets: []const usize, expected: [9]f32 };
    const cases = [_]Case{
        .{ .type_id = 12, .block_bytes = 144, .scale_offsets = &[_]usize{ 0, 2 }, .expected = .{ 127, 282, 96, 45.5, 573, 170.5, 82, 455.5, -18 } },
        .{ .type_id = 14, .block_bytes = 210, .scale_offsets = &[_]usize{208}, .expected = .{ -435, 1392, -744, -174, 0, -1045, -992, -638, 2320 } },
        .{ .type_id = 10, .block_bytes = 84, .scale_offsets = &[_]usize{ 80, 82 }, .expected = .{ 11, 22, -1.5, 6.5, 25.5, 8.5, 14.5, -6, -2 } },
        .{ .type_id = 13, .block_bytes = 176, .scale_offsets = &[_]usize{ 0, 2 }, .expected = .{ 902, 65, 375, 25.5, 737, 94.5, 478, 42.5, -18 } },
    };
    const check_at = [_]usize{ 0, 1, 17, 63, 64, 127, 128, 200, 255 };
    for (cases) |case| {
        var block: [256]u8 = undefined;
        for (0..case.block_bytes) |i| block[i] = @intCast((i * 37 + 11) % 251);
        const halves = [_]f16{ 1.0, 0.5 };
        for (case.scale_offsets, 0..) |offset, i| {
            const bits: u16 = @bitCast(halves[i]);
            block[offset] = @intCast(bits & 0xFF);
            block[offset + 1] = @intCast(bits >> 8);
        }
        var out: [256]f32 = undefined;
        dequantBlock(case.type_id, block[0..case.block_bytes], &out);
        for (case.expected, check_at) |want, index| {
            try std.testing.expectApproxEqAbs(want, out[index], 1e-3);
        }
    }
}
