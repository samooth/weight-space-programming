//! Minimal GGUF header/reader: lists metadata and tensor descriptors.
//! Implements the GGUF layout used by llama.cpp/ggml without external deps.

const std = @import("std");

pub const TensorInfo = struct {
    name: []const u8,
    dims: []u64,
    dtype: u32,
    offset: u64,
};

pub const Info = struct {
    version: u32,
    metadata_count: u64,
    tensors: std.ArrayList(TensorInfo),
};

const Reader = struct {
    data: []const u8,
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
pub fn readInfo(allocator: std.mem.Allocator, data: []const u8) !Info {
    var r = Reader{ .data = data };
    const magic = try r.bytes(4);
    if (!std.mem.eql(u8, magic, "GGUF")) return error.InvalidGguf;
    const version = try r.u32le();
    const tensor_count = try r.u64le();
    const metadata_count = try r.u64le();

    var i: u64 = 0;
    while (i < metadata_count) : (i += 1) {
        _ = try r.string();
        const value_type = try r.u32le();
        try r.skipValue(value_type);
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
    return .{ .version = version, .metadata_count = metadata_count, .tensors = tensors };
}

pub fn freeInfo(allocator: std.mem.Allocator, info: *Info) void {
    for (info.tensors.items) |t| {
        allocator.free(t.name);
        allocator.free(t.dims);
    }
    info.tensors.deinit(allocator);
}
