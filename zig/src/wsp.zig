//! Core WSP data model in Zig 0.16: tensors, bundles, fingerprints and stats.
//! The JSON layout matches tools/examples/*.json so results are comparable
//! bit-for-bit with the Python implementation.

const std = @import("std");
const gguf = @import("gguf.zig");
const Sha256 = std.crypto.hash.sha2.Sha256;

/// Metadata keys kept in memory (static strings so the map never owns keys).
pub const META_KEYS = [_][]const u8{
    "n_head",
    "n_head_kv",
    "n_ctx",
    "n_layer",
    "n_embd",
    "n_ff",
    "vocab_size",
    "rope_theta",
    "rms_eps",
    "head_dim",
    "expert_count",
    "expert_used_count",
    "expert_ff",
    "ssm_inner_size",
    "ssm_state_size",
    "ssm_time_step_rank",
    "ssm_group_count",
    "ssm_conv_kernel",
    "rope_dimension_count",
};

pub const Tensor = struct {
    name: []const u8,
    shape: []usize,
    dtype: []const u8,
    values: []f32,

    pub fn deinit(self: *Tensor, allocator: std.mem.Allocator) void {
        allocator.free(self.name);
        allocator.free(self.shape);
        allocator.free(self.dtype);
        allocator.free(self.values);
    }

    pub fn numel(self: Tensor) usize {
        return self.values.len;
    }

    /// Shape rendered exactly like Python's str(numpy.ndarray.shape).
    pub fn shapeString(self: Tensor, allocator: std.mem.Allocator) ![]u8 {
        var out = std.ArrayList(u8).empty;
        errdefer out.deinit(allocator);
        try out.append(allocator, '(');
        for (self.shape, 0..) |dim, i| {
            if (i > 0) try out.appendSlice(allocator, ", ");
            const part = try std.fmt.allocPrint(allocator, "{d}", .{dim});
            defer allocator.free(part);
            try out.appendSlice(allocator, part);
        }
        if (self.shape.len == 1) try out.append(allocator, ',');
        try out.append(allocator, ')');
        return out.toOwnedSlice(allocator);
    }

    /// SHA-256 update using the same byte layout as TensorBundle.fingerprint().
    pub fn hashInto(self: Tensor, allocator: std.mem.Allocator, hasher: *Sha256) !void {
        hasher.update(self.name);
        hasher.update("\x00");
        const ss = try self.shapeString(allocator);
        defer allocator.free(ss);
        hasher.update(ss);
        hasher.update("\x00");
        hasher.update(self.dtype);
        hasher.update("\x00");
        var buf: [4]u8 = undefined;
        for (self.values) |v| {
            const bits: u32 = @bitCast(v);
            std.mem.writeInt(u32, &buf, bits, .little);
            hasher.update(&buf);
        }
    }

    pub fn stats(self: Tensor) Stats {
        var sum: f64 = 0;
        var sum_sq: f64 = 0;
        var min: f32 = std.math.floatMax(f32);
        var max: f32 = -std.math.floatMax(f32);
        var zeros: usize = 0;
        for (self.values) |v| {
            const d: f64 = v;
            sum += d;
            sum_sq += d * d;
            if (v < min) min = v;
            if (v > max) max = v;
            if (v == 0) zeros += 1;
        }
        const n: f64 = @floatFromInt(self.values.len);
        const mean = if (n > 0) sum / n else 0;
        const variance = if (n > 0) sum_sq / n - mean * mean else 0;
        return .{
            .mean = mean,
            .std = @sqrt(@max(0, variance)),
            .l2_norm = @sqrt(sum_sq),
            .rms = @sqrt(if (n > 0) sum_sq / n else 0),
            .min = min,
            .max = max,
            .sparsity = if (n > 0) @as(f64, @floatFromInt(zeros)) / n else 0,
            .nonzero = self.values.len - zeros,
        };
    }
};

pub const Stats = struct {
    mean: f64,
    std: f64,
    l2_norm: f64,
    rms: f64,
    min: f32,
    max: f32,
    sparsity: f64,
    nonzero: usize,
};

pub const Bundle = struct {
    allocator: std.mem.Allocator,
    tensors: std.ArrayList(Tensor),
    source: []const u8,
    /// Numeric model metadata (n_head, n_ctx, ...), keyed by name.
    meta: std.StringHashMap(f64),
    /// GGUF tokenizer vocabulary and merges (owned copies, null if absent).
    tokenizer_tokens: ?[][]const u8 = null,
    tokenizer_merges: ?[][]const u8 = null,
    /// Model family read from GGUF metadata (e.g. "llama"), owned copy.
    architecture: ?[]const u8 = null,

    pub fn init(allocator: std.mem.Allocator, source: []const u8) Bundle {
        return .{
            .allocator = allocator,
            .tensors = .empty,
            .source = allocator.dupe(u8, source) catch "",
            .meta = std.StringHashMap(f64).init(allocator),
        };
    }

    pub fn deinit(self: *Bundle) void {
        for (self.tensors.items) |*t| t.deinit(self.allocator);
        self.tensors.deinit(self.allocator);
        self.allocator.free(self.source);
        self.meta.deinit();
        if (self.tokenizer_tokens) |items| freeStringArray(self.allocator, items);
        if (self.tokenizer_merges) |items| freeStringArray(self.allocator, items);
        if (self.architecture) |arch| self.allocator.free(arch);
    }

    pub fn metaInt(self: Bundle, key: []const u8) ?usize {
        const value = self.meta.get(key) orelse return null;
        if (value < 0) return null;
        return @intFromFloat(value);
    }

    pub fn get(self: *Bundle, name: []const u8) ?*Tensor {
        for (self.tensors.items) |*t| {
            if (std.mem.eql(u8, t.name, name)) return t;
        }
        return null;
    }

    pub fn totalParameters(self: Bundle) usize {
        var total: usize = 0;
        for (self.tensors.items) |t| total += t.numel();
        return total;
    }

    pub fn fingerprintHex(self: Bundle, allocator: std.mem.Allocator) ![]u8 {
        var hasher = Sha256.init(.{});
        for (self.tensors.items) |t| try t.hashInto(allocator, &hasher);
        var digest: [32]u8 = undefined;
        hasher.final(&digest);
        const hex = std.fmt.bytesToHex(digest, .lower);
        return std.fmt.allocPrint(allocator, "sha256:{s}", .{&hex});
    }

    /// SHA-256 of raw bytes only (published-checkpoint style).
    pub fn tensorByteHashHex(self: *Bundle, allocator: std.mem.Allocator, name: []const u8) !?[]u8 {
        const t = self.get(name) orelse return null;
        var hasher = Sha256.init(.{});
        var buf: [4]u8 = undefined;
        for (t.values) |v| {
            const bits: u32 = @bitCast(v);
            std.mem.writeInt(u32, &buf, bits, .little);
            hasher.update(&buf);
        }
        var digest: [32]u8 = undefined;
        hasher.final(&digest);
        const hex = std.fmt.bytesToHex(digest, .lower);
        const result = try std.fmt.allocPrint(allocator, "sha256:{s}", .{&hex});
        return @as(?[]u8, result);
    }
};

fn flattenNumbers(allocator: std.mem.Allocator, value: std.json.Value, out: *std.ArrayList(f32)) !void {
    switch (value) {
        .float => |f| try out.append(allocator, @floatCast(f)),
        .integer => |i| try out.append(allocator, @floatFromInt(i)),
        .number_string => |s| try out.append(allocator, try std.fmt.parseFloat(f32, s)),
        .array => |arr| for (arr.items) |item| try flattenNumbers(allocator, item, out),
        else => {},
    }
}

fn ownStringArray(allocator: std.mem.Allocator, items: [][]const u8) ![][]const u8 {
    const out = try allocator.alloc([]const u8, items.len);
    var filled: usize = 0;
    errdefer {
        for (out[0..filled]) |item| allocator.free(item);
        allocator.free(out);
    }
    for (items, 0..) |item, i| {
        out[i] = try allocator.dupe(u8, item);
        filled = i + 1;
    }
    return out;
}

fn freeStringArray(allocator: std.mem.Allocator, items: [][]const u8) void {
    for (items) |item| allocator.free(item);
    allocator.free(items);
}

fn info_metadata_number(info: gguf.Info, key: []const u8) ?f64 {
    const value = info.metadata.get(key) orelse return null;
    return switch (value) {
        .uint => |i| @floatFromInt(i),
        .int => |i| @floatFromInt(i),
        .float => |f| f,
        else => null,
    };
}

fn info_metadata_string(info: gguf.Info, key: []const u8) ?[]const u8 {
    const value = info.metadata.get(key) orelse return null;
    return switch (value) {
        .string => |text| text,
        else => null,
    };
}

/// Load tensor data from a GGUF file into the common Bundle model.
pub fn loadGGUF(io: std.Io, allocator: std.mem.Allocator, path: []const u8) !Bundle {
    const data = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(2 * 1024 * 1024 * 1024));
    var info = try gguf.readInfo(allocator, data);
    defer gguf.freeInfo(allocator, &info);
    var bundle = Bundle.init(allocator, path);
    errdefer bundle.deinit();

    // Map architecture metadata onto the WSP names used by the transformer.
    const arch: []const u8 = if (info_metadata_string(info, "general.architecture")) |name| name else "";
    if (arch.len > 0) bundle.architecture = try allocator.dupe(u8, arch);
    const mapping = [_]struct { gguf: []const u8, wsp: []const u8 }{
        .{ .gguf = "attention.head_count", .wsp = "n_head" },
        .{ .gguf = "attention.head_count_kv", .wsp = "n_head_kv" },
        .{ .gguf = "context_length", .wsp = "n_ctx" },
        .{ .gguf = "block_count", .wsp = "n_layer" },
        .{ .gguf = "embedding_length", .wsp = "n_embd" },
        .{ .gguf = "feed_forward_length", .wsp = "n_ff" },
        .{ .gguf = "rope.freq_base", .wsp = "rope_theta" },
        .{ .gguf = "attention.layer_norm_rms_epsilon", .wsp = "rms_eps" },
        .{ .gguf = "attention.key_length", .wsp = "head_dim" },
        .{ .gguf = "expert_count", .wsp = "expert_count" },
        .{ .gguf = "expert_used_count", .wsp = "expert_used_count" },
        .{ .gguf = "expert_feed_forward_length", .wsp = "expert_ff" },
        .{ .gguf = "ssm.inner_size", .wsp = "ssm_inner_size" },
        .{ .gguf = "ssm.state_size", .wsp = "ssm_state_size" },
        .{ .gguf = "ssm.time_step_rank", .wsp = "ssm_time_step_rank" },
        .{ .gguf = "ssm.group_count", .wsp = "ssm_group_count" },
        .{ .gguf = "ssm.conv_kernel", .wsp = "ssm_d_conv" },
        .{ .gguf = "rope.dimension_count", .wsp = "rope_dimension_count" },
    };
    for (mapping) |item| {
        const key = try std.fmt.allocPrint(allocator, "{s}.{s}", .{ arch, item.gguf });
        defer allocator.free(key);
        if (info_metadata_number(info, key)) |number| try bundle.meta.put(item.wsp, number);
    }
    if (info_metadata_number(info, "general.alignment")) |number| try bundle.meta.put("alignment", number);

    if (info.metadata.get("tokenizer.ggml.tokens")) |value| {
        if (value == .strings) bundle.tokenizer_tokens = try ownStringArray(allocator, value.strings);
    }
    if (info.metadata.get("tokenizer.ggml.merges")) |value| {
        if (value == .strings) bundle.tokenizer_merges = try ownStringArray(allocator, value.strings);
    }

    for (info.tensors.items) |t| {
        const values = try gguf.tensorValues(allocator, data, info, t);
        // GGUF stores dims innermost-first; reverse to NumPy order.
        const shape = try allocator.alloc(usize, t.dims.len);
        for (t.dims, 0..) |d, i| shape[shape.len - 1 - i] = @intCast(d);
        try bundle.tensors.append(allocator, .{
            .name = try allocator.dupe(u8, t.name),
            .shape = shape,
            .dtype = try allocator.dupe(u8, "float32"),
            .values = values,
        });
    }
    return bundle;
}

/// Load a bundle from any supported path (GGUF by suffix, otherwise JSON/WSP).
pub fn loadAny(io: std.Io, allocator: std.mem.Allocator, path: []const u8) !Bundle {
    if (std.mem.endsWith(u8, path, ".gguf")) return loadGGUF(io, allocator, path);
    return loadBundle(io, allocator, path);
}

/// Load the WSP JSON bundle format used by tools/examples.
pub fn loadBundle(io: std.Io, allocator: std.mem.Allocator, path: []const u8) !Bundle {
    const data = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(512 * 1024 * 1024));
    defer allocator.free(data);
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, data, .{});
    defer parsed.deinit();

    var bundle = Bundle.init(allocator, path);
    errdefer bundle.deinit();

    const obj = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidBundle,
    };
    if (obj.get("metadata")) |metadata_value| {
        if (metadata_value == .object) {
            for (META_KEYS) |key| {
                if (metadata_value.object.get(key)) |val| {
                    const number: f64 = switch (val) {
                        .integer => |i| @floatFromInt(i),
                        .float => |f| f,
                        .number_string => |text| std.fmt.parseFloat(f64, text) catch continue,
                        else => continue,
                    };
                    try bundle.meta.put(key, number);
                }
            }
        }
    }
    const tensors_value = obj.get("tensors") orelse return error.InvalidBundle;
    const tensors_obj = switch (tensors_value) {
        .object => |o| o,
        else => return error.InvalidBundle,
    };

    var it = tensors_obj.iterator();
    while (it.next()) |entry| {
        const name = try allocator.dupe(u8, entry.key_ptr.*);
        const tobj = switch (entry.value_ptr.*) {
            .object => |o| o,
            else => return error.InvalidBundle,
        };
        const dtype_val = tobj.get("dtype") orelse return error.InvalidBundle;
        const dtype = try allocator.dupe(u8, switch (dtype_val) {
            .string => |s| s,
            else => return error.InvalidBundle,
        });
        const shape_val = tobj.get("shape") orelse return error.InvalidBundle;
        const shape_arr = switch (shape_val) {
            .array => |a| a,
            else => return error.InvalidBundle,
        };
        const shape = try allocator.alloc(usize, shape_arr.items.len);
        for (shape_arr.items, 0..) |dim, i| {
            shape[i] = switch (dim) {
                .integer => |n| @intCast(@max(0, n)),
                .float => |f| @intFromFloat(@max(0, f)),
                else => return error.InvalidBundle,
            };
        }
        var values = std.ArrayList(f32).empty;
        errdefer values.deinit(allocator);
        const data_val = tobj.get("data") orelse return error.InvalidBundle;
        try flattenNumbers(allocator, data_val, &values);
        try bundle.tensors.append(allocator, .{
            .name = name,
            .shape = shape,
            .dtype = dtype,
            .values = try values.toOwnedSlice(allocator),
        });
    }
    return bundle;
}

/// Encode a bundle in the WSP JSON format, preserving the numeric model
/// metadata (n_head, n_ctx, rope_theta, ...) that `loadBundle` consumes.
pub fn encodeBundle(allocator: std.mem.Allocator, bundle: *Bundle) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "{\"metadata\":{\"name\":\"wspz-output\"");
    for (META_KEYS) |key| {
        const value = bundle.meta.get(key) orelse continue;
        const part = try std.fmt.allocPrint(allocator, ",\"{s}\":{d}", .{ key, value });
        defer allocator.free(part);
        try out.appendSlice(allocator, part);
    }
    try out.appendSlice(allocator, "},\"tensors\":{");
    for (bundle.tensors.items, 0..) |t, ti| {
        if (ti > 0) try out.append(allocator, ',');
        const head = try std.fmt.allocPrint(allocator, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ t.name, t.dtype });
        defer allocator.free(head);
        try out.appendSlice(allocator, head);
        for (t.shape, 0..) |d, i| {
            if (i > 0) try out.append(allocator, ',');
            const part = try std.fmt.allocPrint(allocator, "{d}", .{d});
            defer allocator.free(part);
            try out.appendSlice(allocator, part);
        }
        try out.appendSlice(allocator, "],\"data\":[");
        for (t.values, 0..) |v, i| {
            if (i > 0) try out.append(allocator, ',');
            const part = try std.fmt.allocPrint(allocator, "{d}", .{v});
            defer allocator.free(part);
            try out.appendSlice(allocator, part);
        }
        try out.appendSlice(allocator, "]}");
    }
    try out.appendSlice(allocator, "}}\n");
    return out.toOwnedSlice(allocator);
}

/// Write a bundle back to the WSP JSON format.
pub fn writeBundle(io: std.Io, allocator: std.mem.Allocator, bundle: *Bundle, path: []const u8) !void {
    const bytes = try encodeBundle(allocator, bundle);
    defer allocator.free(bytes);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = bytes });
}

test "python-compatible fingerprint format" {
    const allocator = std.testing.allocator;
    var b = Bundle.init(allocator, "tiny");
    defer b.deinit();
    try b.tensors.append(allocator, .{
        .name = try allocator.dupe(u8, "w"),
        .shape = try allocator.dupe(usize, &[_]usize{ 2, 2 }),
        .dtype = try allocator.dupe(u8, "float32"),
        .values = try allocator.dupe(f32, &[_]f32{ 1, 2, 3, 4 }),
    });
    const fp = try b.fingerprintHex(allocator);
    defer allocator.free(fp);
    try std.testing.expect(std.mem.startsWith(u8, fp, "sha256:"));
}

test "json writer preserves model metadata" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var b = Bundle.init(allocator, "tiny");
    defer b.deinit();
    try b.meta.put("n_head", 2);
    try b.meta.put("rope_theta", 10000);
    try b.meta.put("alignment", 32); // not a model metadata key
    const bytes = try encodeBundle(a, &b);
    try std.testing.expect(std.mem.indexOf(u8, bytes, "\"n_head\":2") != null);
    try std.testing.expect(std.mem.indexOf(u8, bytes, "\"rope_theta\":10000") != null);
    try std.testing.expect(std.mem.indexOf(u8, bytes, "alignment") == null);
}
