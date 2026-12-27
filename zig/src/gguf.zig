//! Minimal GGUF header/reader: lists metadata and tensor descriptors.
//! Implements the GGUF layout used by llama.cpp/ggml without external deps.

const std = @import("std");
const dequant = @import("dequant.zig");
const quantize = @import("quantize.zig");

pub const TensorInfo = struct {
    name: []const u8,
    dims: []u64,
    dtype: u32,
    offset: u64,
};

/// Scalar metadata values. Strings point into the GGUF file buffer.
pub const MetaValue = union(enum) {
    uint: u64,
    int: i64,
    float: f32,
    boolean: bool,
    string: []const u8,
    /// Kept string arrays (tokenizer vocab/merges). Slices point into the file buffer.
    strings: [][]const u8,
    array_len: u64,
};

pub const Info = struct {
    version: u32,
    metadata_count: u64,
    tensors: std.ArrayList(TensorInfo),
    metadata: std.StringHashMap(MetaValue),
    alignment: u32 = 32,
    data_start: usize = 0,
};

const Reader = struct {
    data: []const u8,
    allocator: std.mem.Allocator,
    pos: usize = 0,

    fn bytes(self: *Reader, n: usize) ![]const u8 {
        if (self.pos + n > self.data.len) return error.TruncatedGguf;
        const out = self.data[self.pos .. self.pos + n];
        self.pos += n;
        return out;
    }

    fn u32le(self: *Reader) !u32 {
        const b = try self.bytes(4);
        return std.mem.readInt(u32, @ptrCast(b.ptr), .little);
    }

    fn u64le(self: *Reader) !u64 {
        const b = try self.bytes(8);
        return std.mem.readInt(u64, @ptrCast(b.ptr), .little);
    }

    fn string(self: *Reader) ![]const u8 {
        const len = try self.u64le();
        return self.bytes(@intCast(len));
    }

    fn value(self: *Reader, value_type: u32, key: []const u8) !MetaValue {
        return switch (value_type) {
            0 => .{ .uint = (try self.bytes(1))[0] },
            1 => .{ .int = @as(i8, @bitCast((try self.bytes(1))[0])) },
            2 => blk: {
                const b = try self.bytes(2);
                break :blk .{ .uint = std.mem.readInt(u16, @ptrCast(b.ptr), .little) };
            },
            3 => blk: {
                const b = try self.bytes(2);
                break :blk .{ .int = std.mem.readInt(i16, @ptrCast(b.ptr), .little) };
            },
            4 => blk: {
                const b = try self.bytes(4);
                break :blk .{ .uint = std.mem.readInt(u32, @ptrCast(b.ptr), .little) };
            },
            5 => blk: {
                const b = try self.bytes(4);
                break :blk .{ .int = std.mem.readInt(i32, @ptrCast(b.ptr), .little) };
            },
            6 => blk: {
                const b = try self.bytes(4);
                break :blk .{ .float = @bitCast(std.mem.readInt(u32, @ptrCast(b.ptr), .little)) };
            },
            7 => .{ .boolean = (try self.bytes(1))[0] != 0 },
            8 => .{ .string = try self.string() },
            10 => blk: {
                const b = try self.bytes(8);
                break :blk .{ .uint = std.mem.readInt(u64, @ptrCast(b.ptr), .little) };
            },
            11 => blk: {
                const b = try self.bytes(8);
                break :blk .{ .int = std.mem.readInt(i64, @ptrCast(b.ptr), .little) };
            },
            12 => blk: {
                const b = try self.bytes(8);
                const bits = std.mem.readInt(u64, @ptrCast(b.ptr), .little);
                const wide: f64 = @bitCast(bits);
                break :blk .{ .float = @floatCast(wide) };
            },
            9 => {
                const element_type = try self.u32le();
                const count = try self.u64le();
                if (element_type == 8 and keepStringArray(key)) {
                    const items = try self.allocator.alloc([]const u8, @intCast(count));
                    var read: u64 = 0;
                    while (read < count) : (read += 1) items[@intCast(read)] = try self.string();
                    return .{ .strings = items };
                }
                var i: u64 = 0;
                while (i < count) : (i += 1) try self.skipValue(element_type);
                return .{ .array_len = count };
            },
            else => error.UnknownGgufValueType,
        };
    }

    fn skipValue(self: *Reader, value_type: u32) !void {
        switch (value_type) {
            0, 1, 7 => _ = try self.bytes(1),
            2, 3 => _ = try self.bytes(2),
            4, 5, 6 => _ = try self.bytes(4),
            10, 11, 12 => _ = try self.bytes(8),
            8 => _ = try self.string(),
            9 => {
                const element_type = try self.u32le();
                const count = try self.u64le();
                var i: u64 = 0;
                while (i < count) : (i += 1) try self.skipValue(element_type);
            },
            else => return error.UnknownGgufValueType,
        }
    }
};

/// Parse only the header and tensor descriptors; tensor data is not loaded.
fn keepStringArray(key: []const u8) bool {
    if (!std.mem.startsWith(u8, key, "tokenizer.ggml.")) return false;
    return std.mem.endsWith(u8, key, ".tokens") or std.mem.endsWith(u8, key, ".merges");
}

pub fn readInfo(allocator: std.mem.Allocator, data: []const u8) !Info {
    var r = Reader{ .data = data, .allocator = allocator };
    const magic = try r.bytes(4);
    if (!std.mem.eql(u8, magic, "GGUF")) return error.InvalidGguf;
    const version = try r.u32le();
    if (version != 2 and version != 3) return error.UnsupportedGgufVersion;
    const tensor_count = try r.u64le();
    const metadata_count = try r.u64le();

    var alignment: u32 = 32;
    var metadata = std.StringHashMap(MetaValue).init(allocator);
    errdefer metadata.deinit();
    var i: u64 = 0;
    while (i < metadata_count) : (i += 1) {
        const key = try r.string();
        const value_type = try r.u32le();
        const parsed = try r.value(value_type, key);
        if (std.mem.eql(u8, key, "general.alignment")) {
            if (parsed == .uint) alignment = @intCast(parsed.uint);
        }
        try metadata.put(key, parsed);
    }

    var tensors = std.ArrayList(TensorInfo).empty;
    errdefer tensors.deinit(allocator);
    i = 0;
    while (i < tensor_count) : (i += 1) {
        const name = try r.string();
        const n_dims = try r.u32le();
        const dims = try allocator.alloc(u64, n_dims);
        for (dims) |*d| d.* = try r.u64le();
        const dtype = try r.u32le();
        const offset = try r.u64le();
        try tensors.append(allocator, .{
            .name = try allocator.dupe(u8, name),
            .dims = dims,
            .dtype = dtype,
            .offset = offset,
        });
    }
    const a: usize = @max(1, alignment);
    const data_start = ((r.pos + a - 1) / a) * a;
    return .{
        .version = version,
        .metadata_count = metadata_count,
        .tensors = tensors,
        .metadata = metadata,
        .alignment = alignment,
        .data_start = data_start,
    };
}

/// Read one tensor's raw values and dequantize them to f32.
/// Block-quantized types (Q4_K, Q6_K, Q8_0, ...) are supported through
/// ``dequant.zig``; unsupported types return ``error.UnsupportedGgufDtype``.
pub fn tensorValues(
    allocator: std.mem.Allocator,
    file_data: []const u8,
    info: Info,
    tensor: TensorInfo,
) ![]f32 {
    var numel: usize = 1;
    for (tensor.dims) |d| numel *= @intCast(d);
    if (numel == 0) return allocator.alloc(f32, 0);

    const layout = dequant.blockLayout(tensor.dtype) orelse return error.UnsupportedGgufDtype;
    if (numel % layout.block_size != 0) return error.InvalidGgufTensor;
    const n_blocks = numel / layout.block_size;
    const nbytes = n_blocks * layout.type_size;

    const start = info.data_start + @as(usize, @intCast(tensor.offset));
    const end = start + nbytes;
    if (end > file_data.len) return error.TruncatedGguf;

    const out = try allocator.alloc(f32, numel);
    errdefer allocator.free(out);
    dequant.dequantBlock(tensor.dtype, file_data[start..end], out);
    return out;
}

pub const Quant = enum { f32, q8_0, q4_k };

pub const WriteTensor = struct {
    name: []const u8,
    shape: []const usize,
    values: []const f32,
};

/// Write a minimal GGUF v3 file with f32 tensors and a manifest path hint.
fn metadataKey(wsp_key: []const u8) ?[]const u8 {
    const pairs = [_][2][]const u8{
        .{ "n_head", "attention.head_count" },
        .{ "n_head_kv", "attention.head_count_kv" },
        .{ "n_ctx", "context_length" },
        .{ "n_layer", "block_count" },
        .{ "n_embd", "embedding_length" },
        .{ "n_ff", "feed_forward_length" },
        .{ "rope_theta", "rope.freq_base" },
        .{ "rms_eps", "attention.layer_norm_rms_epsilon" },
        .{ "head_dim", "attention.key_length" },
        .{ "expert_count", "expert_count" },
        .{ "expert_used_count", "expert_used_count" },
        .{ "expert_ff", "expert_feed_forward_length" },
        .{ "ssm_inner_size", "ssm.inner_size" },
        .{ "ssm_state_size", "ssm.state_size" },
        .{ "ssm_time_step_rank", "ssm.time_step_rank" },
        .{ "ssm_group_count", "ssm.group_count" },
        .{ "ssm_d_conv", "ssm.conv_kernel" },
        .{ "rope_dimension_count", "rope.dimension_count" },
    };
    for (pairs) |pair| {
        if (std.mem.eql(u8, wsp_key, pair[0])) return pair[1];
    }
    return null;
}

fn tensorKind(quant: Quant, t: WriteTensor, numel: usize) u32 {
    if (t.shape.len != 2) return 0; // vectors (norms, biases) stay F32
    if (quant == .q4_k) {
        // Tied embedding/head is the most sensitive tensor: keep it at Q8_0.
        if (std.mem.eql(u8, t.name, "token_embd.weight")) {
            return if (numel % quantize.QK8_0 == 0) 8 else 0;
        }
        return if (numel % quantize.QK_K == 0) 12 else 0;
    }
    if (quant == .q8_0) return if (numel % quantize.QK8_0 == 0) 8 else 0;
    return 0;
}

pub fn writeBundle(
    allocator: std.mem.Allocator,
    tensors: []const WriteTensor,
    path: []const u8,
    io: std.Io,
    arch: []const u8,
    meta: ?*const std.StringHashMap(f64),
    quant: Quant,
) !void {
    const bytes = try encodeBundle(allocator, tensors, arch, meta, quant);
    defer allocator.free(bytes);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = bytes });
}

pub fn encodeBundle(
    allocator: std.mem.Allocator,
    tensors: []const WriteTensor,
    arch: []const u8,
    meta: ?*const std.StringHashMap(f64),
    quant: Quant,
) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    const appendU32 = struct {
        fn go(a: std.mem.Allocator, list: *std.ArrayList(u8), v: u32) !void {
            var buf: [4]u8 = undefined;
            std.mem.writeInt(u32, &buf, v, .little);
            try list.appendSlice(a, &buf);
        }
    }.go;
    const appendU64 = struct {
        fn go(a: std.mem.Allocator, list: *std.ArrayList(u8), v: u64) !void {
            var buf: [8]u8 = undefined;
            std.mem.writeInt(u64, &buf, v, .little);
            try list.appendSlice(a, &buf);
        }
    }.go;
    const appendString = struct {
        fn go(a: std.mem.Allocator, list: *std.ArrayList(u8), s: []const u8) !void {
            try appendU64(a, list, s.len);
            try list.appendSlice(a, s);
        }
    }.go;

    var entries: usize = 2; // general.architecture + general.alignment
    if (meta) |m| {
        // Only count keys that are actually written below (e.g. "alignment"
        // is kept in bundle.meta for diagnostics but not re-emitted).
        var count_it = m.iterator();
        while (count_it.next()) |entry| {
            if (metadataKey(entry.key_ptr.*) != null) entries += 1;
        }
    }

    try out.appendSlice(allocator, "GGUF");
    try appendU32(allocator, &out, 3);
    try appendU64(allocator, &out, tensors.len);
    try appendU64(allocator, &out, entries);

    try appendString(allocator, &out, "general.architecture");
    try appendU32(allocator, &out, 8); // string
    try appendString(allocator, &out, arch);

    try appendString(allocator, &out, "general.alignment");
    try appendU32(allocator, &out, 4); // uint32
    try appendU32(allocator, &out, 32);

    if (meta) |m| {
        var it = m.iterator();
        while (it.next()) |entry| {
            const suffix = metadataKey(entry.key_ptr.*) orelse continue;
            const key = try std.fmt.allocPrint(allocator, "{s}.{s}", .{ arch, suffix });
            defer allocator.free(key);
            try appendString(allocator, &out, key);
            const value = entry.value_ptr.*;
            if (value == @floor(value) and value >= 0) {
                try appendU32(allocator, &out, 4); // uint32
                try appendU32(allocator, &out, @intFromFloat(value));
            } else {
                try appendU32(allocator, &out, 6); // float32
                var buf: [4]u8 = undefined;
                std.mem.writeInt(u32, &buf, @bitCast(@as(f32, @floatCast(value))), .little);
                try out.appendSlice(allocator, &buf);
            }
        }
    }

    var offset: u64 = 0;
    for (tensors) |t| {
        try appendString(allocator, &out, t.name);
        try appendU32(allocator, &out, @intCast(t.shape.len));
        for (0..t.shape.len) |i| try appendU64(allocator, &out, t.shape[t.shape.len - 1 - i]);
        var numel: usize = 1;
        for (t.shape) |d| numel *= d;
        const kind = tensorKind(quant, t, numel);
        try appendU32(allocator, &out, kind);
        try appendU64(allocator, &out, offset);
        offset += @intCast(switch (kind) {
            12 => quantize.q4_KByteLen(numel),
            8 => quantize.q8_0ByteLen(numel),
            else => numel * 4,
        });
    }
    while (out.items.len % 32 != 0) try out.append(allocator, 0);
    for (tensors) |t| {
        var numel: usize = 1;
        for (t.shape) |d| numel *= d;
        const kind = tensorKind(quant, t, numel);
        if (kind == 12) {
            const encoded = try quantize.quantizeQ4_K(allocator, t.values);
            defer allocator.free(encoded);
            try out.appendSlice(allocator, encoded);
        } else if (kind == 8) {
            const encoded = try quantize.quantizeQ8_0(allocator, t.values);
            defer allocator.free(encoded);
            try out.appendSlice(allocator, encoded);
        } else {
            for (t.values) |v| {
                const bits: u32 = @bitCast(v);
                var buf: [4]u8 = undefined;
                std.mem.writeInt(u32, &buf, bits, .little);
                try out.appendSlice(allocator, &buf);
            }
        }
    }
    return out.toOwnedSlice(allocator);
}

pub fn freeInfo(allocator: std.mem.Allocator, info: *Info) void {
    var it = info.metadata.valueIterator();
    while (it.next()) |value| {
        switch (value.*) {
            .strings => |items| allocator.free(items),
            else => {},
        }
    }
    info.metadata.deinit();
    for (info.tensors.items) |t| {
        allocator.free(t.name);
        allocator.free(t.dims);
    }
    info.tensors.deinit(allocator);
}

test "readInfo rejects malformed headers" {
    const allocator = std.testing.allocator;
    try std.testing.expectError(error.TruncatedGguf, readInfo(allocator, ""));

    var buf: [24]u8 = undefined;
    @memcpy(buf[0..4], "NOPE");
    std.mem.writeInt(u32, buf[4..8], 3, .little);
    std.mem.writeInt(u64, buf[8..16], 0, .little);
    std.mem.writeInt(u64, buf[16..24], 0, .little);
    try std.testing.expectError(error.InvalidGguf, readInfo(allocator, &buf));

    @memcpy(buf[0..4], "GGUF");
    std.mem.writeInt(u32, buf[4..8], 99, .little);
    try std.testing.expectError(error.UnsupportedGgufVersion, readInfo(allocator, &buf));

    std.mem.writeInt(u32, buf[4..8], 3, .little);
    std.mem.writeInt(u64, buf[8..16], 1_000_000, .little);
    std.mem.writeInt(u64, buf[16..24], 1_000_000, .little);
    try std.testing.expectError(error.TruncatedGguf, readInfo(allocator, &buf));
}

test "tensorValues validates dtype, blocks and bounds" {
    const allocator = std.testing.allocator;
    var info = Info{
        .version = 3,
        .metadata_count = 0,
        .tensors = .empty,
        .metadata = std.StringHashMap(MetaValue).init(allocator),
        .alignment = 32,
        .data_start = 64,
    };
    defer info.metadata.deinit();

    const data = std.mem.zeroes([256]u8);
    var dims4 = [_]u64{4};
    const good = TensorInfo{ .name = "w", .dims = &dims4, .dtype = 1, .offset = 0 };
    const values = try tensorValues(allocator, &data, info, good);
    defer allocator.free(values);
    try std.testing.expectEqual(@as(usize, 4), values.len);

    const far = TensorInfo{ .name = "w", .dims = &dims4, .dtype = 1, .offset = 10_000 };
    try std.testing.expectError(error.TruncatedGguf, tensorValues(allocator, &data, info, far));

    const bad_type = TensorInfo{ .name = "w", .dims = &dims4, .dtype = 16, .offset = 0 };
    try std.testing.expectError(error.UnsupportedGgufDtype, tensorValues(allocator, &data, info, bad_type));

    var dims10 = [_]u64{10};
    const unaligned = TensorInfo{ .name = "w", .dims = &dims10, .dtype = 8, .offset = 0 };
    try std.testing.expectError(error.InvalidGgufTensor, tensorValues(allocator, &data, info, unaligned));
}

test "encodeBundle counts only mapped metadata entries" {
    const allocator = std.testing.allocator;
    const values = [_]f32{ 1, 2, 3, 4 };
    const tensors = [_]WriteTensor{.{ .name = "w", .shape = &[_]usize{ 2, 2 }, .values = &values }};
    var meta = std.StringHashMap(f64).init(allocator);
    defer meta.deinit();
    try meta.put("alignment", 32); // kept in bundle.meta, not emitted
    try meta.put("unknown_key", 1.5);
    try meta.put("head_dim", 2);
    try meta.put("n_head", 2);
    const bytes = try encodeBundle(allocator, &tensors, "llama", &meta, .f32);
    defer allocator.free(bytes);
    var parsed = try readInfo(allocator, bytes);
    defer freeInfo(allocator, &parsed);
    try std.testing.expectEqual(@as(usize, 1), parsed.tensors.items.len);
    try std.testing.expect(parsed.metadata.contains("llama.attention.key_length"));
    try std.testing.expect(parsed.metadata.contains("llama.attention.head_count"));
}
