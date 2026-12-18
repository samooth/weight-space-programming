//! Minimal MCP (Model Context Protocol) stdio server in Zig.
//!
//! Implements the JSON-RPC methods used by MCP clients: ``initialize``,
//! ``tools/list``, ``tools/call`` and ``ping``. stdio only, no network.
//! Every path argument is resolved and checked against an allowlist.

const std = @import("std");
const wsp = @import("wsp.zig");
const transformer = @import("transformer.zig");
const bench_mod = @import("bench.zig");
const tokenizer_mod = @import("tokenizer.zig");

pub const VERSION = "0.1.0";
pub const PROTOCOL_VERSION = "2024-11-05";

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

fn quoted(allocator: std.mem.Allocator, out: *std.ArrayList(u8), text: []const u8) !void {
    const escaped = try jsonEscape(allocator, text);
    defer allocator.free(escaped);
    try out.append(allocator, '"');
    try out.appendSlice(allocator, escaped);
    try out.append(allocator, '"');
}

fn appendNumber(allocator: std.mem.Allocator, out: *std.ArrayList(u8), value: f64) !void {
    const part = if (value == @floor(value) and @abs(value) < 1e15)
        try std.fmt.allocPrint(allocator, "{d}", .{@as(i64, @intFromFloat(value))})
    else
        try std.fmt.allocPrint(allocator, "{d}", .{value});
    defer allocator.free(part);
    try out.appendSlice(allocator, part);
}

fn appendId(allocator: std.mem.Allocator, out: *std.ArrayList(u8), id: ?std.json.Value) !void {
    const value = id orelse {
        try out.appendSlice(allocator, "null");
        return;
    };
    switch (value) {
        .integer => |i| {
            const part = try std.fmt.allocPrint(allocator, "{d}", .{i});
            defer allocator.free(part);
            try out.appendSlice(allocator, part);
        },
        .float => |f| try appendNumber(allocator, out, f),
        .string => |text| try quoted(allocator, out, text),
        .null => try out.appendSlice(allocator, "null"),
        else => try out.appendSlice(allocator, "null"),
    }
}

const TOOLS_JSON =
    \\[{"name":"fingerprint_model","description":"Deterministic SHA-256 fingerprint of a weight bundle.","inputSchema":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}},
    \\ {"name":"list_tensors","description":"List tensor names, shapes, dtypes and sizes.","inputSchema":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}},
    \\ {"name":"probe","description":"Bounded forward pass: prediction, entropy, margin and passes used.","inputSchema":{"type":"object","properties":{"path":{"type":"string"},"input":{"type":"array","items":{"type":"number"}},"text":{"type":"string"},"top_k":{"type":"integer"},"max_passes":{"type":"integer"}},"required":["path"]}},
    \\ {"name":"diff_weights","description":"Compare two bundles: changed parameter count and top changed tensors.","inputSchema":{"type":"object","properties":{"base":{"type":"string"},"edited":{"type":"string"}},"required":["base","edited"]}},
    \\ {"name":"audit_against","description":"Reconcile a bundle against a published tensor-hash manifest.","inputSchema":{"type":"object","properties":{"path":{"type":"string"},"manifest":{"type":"string"}},"required":["path","manifest"]}},
    \\ {"name":"bench_run","description":"Run the WSP-Bench scripted baseline and return the summary.","inputSchema":{"type":"object","properties":{"tasks":{"type":"string"},"reveal_hidden":{"type":"boolean"}}}}]
;

pub const Server = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    roots: [][]const u8,

    pub fn init(allocator: std.mem.Allocator, io: std.Io, roots: []const []const u8, allow_any: bool) !Server {
        if (roots.len == 0 and !allow_any) return error.AllowRootRequired;
        const resolved = try allocator.alloc([]const u8, roots.len);
        for (roots, 0..) |root, i| resolved[i] = try std.fs.path.resolveAlloc(allocator, &.{root});
        return .{ .allocator = allocator, .io = io, .roots = resolved };
    }

    pub fn deinit(self: *Server) void {
        for (self.roots) |root| self.allocator.free(root);
        self.allocator.free(self.roots);
    }

    fn checkPath(self: *Server, path: []const u8) ![]const u8 {
        const cwd = try std.process.currentPathAlloc(self.io, self.allocator);
        defer self.allocator.free(cwd);
        const resolved = try std.fs.path.resolveAlloc(self.allocator, &.{ cwd, path });
        defer self.allocator.free(resolved);
        if (self.roots.len == 0) return path;
        for (self.roots) |root| {
            if (std.mem.eql(u8, resolved, root)) return path;
            if (std.mem.startsWith(u8, resolved, root) and
                resolved.len > root.len and resolved[root.len] == std.fs.path.sep)
            {
                return path;
            }
        }
        return error.PathNotAllowed;
    }

    fn stringArg(arguments: std.json.ObjectMap, name: []const u8) ![]const u8 {
        const value = arguments.get(name) orelse return error.MissingArgument;
        return switch (value) {
            .string => |text| text,
            else => error.InvalidArgument,
        };
    }

    fn optionalPath(self: *Server, arguments: std.json.ObjectMap, name: []const u8) !?[]const u8 {
        const value = arguments.get(name) orelse return null;
        const text = switch (value) {
            .string => |t| t,
            else => return error.InvalidArgument,
        };
        return try self.checkPath(text);
    }

    fn intArg(arguments: std.json.ObjectMap, name: []const u8, default: usize) usize {
        const value = arguments.get(name) orelse return default;
        return switch (value) {
            .integer => |i| @intCast(@max(0, i)),
            else => default,
        };
    }

    fn toolFingerprint(self: *Server, arguments: std.json.ObjectMap) ![]u8 {
        const path = try self.stringArgChecked(arguments, "path");
        var bundle = try wsp.loadAny(self.io, self.allocator, path);
        defer bundle.deinit();
        const fp = try bundle.fingerprintHex(self.allocator);
        var out = std.ArrayList(u8).empty;
        try out.appendSlice(self.allocator, "{\"path\":");
        try quoted(self.allocator, &out, path);
        try out.appendSlice(self.allocator, ",\"fingerprint\":");
        try quoted(self.allocator, &out, fp);
        try out.append(self.allocator, '}');
        return out.toOwnedSlice(self.allocator);
    }

    fn stringArgChecked(self: *Server, arguments: std.json.ObjectMap, name: []const u8) ![]const u8 {
        return self.checkPath(try stringArg(arguments, name));
    }

    fn toolListTensors(self: *Server, arguments: std.json.ObjectMap) ![]u8 {
        const path = try self.stringArgChecked(arguments, "path");
        var bundle = try wsp.loadAny(self.io, self.allocator, path);
        defer bundle.deinit();
        var out = std.ArrayList(u8).empty;
        try out.appendSlice(self.allocator, "{\"tensor_count\":");
        try appendNumber(self.allocator, &out, @floatFromInt(bundle.tensors.items.len));
        try out.appendSlice(self.allocator, ",\"total_parameters\":");
        try appendNumber(self.allocator, &out, @floatFromInt(bundle.totalParameters()));
        try out.appendSlice(self.allocator, ",\"tensors\":[");
        for (bundle.tensors.items, 0..) |tensor, i| {
            if (i > 0) try out.append(self.allocator, ',');
            try out.appendSlice(self.allocator, "{\"name\":");
            try quoted(self.allocator, &out, tensor.name);
            try out.appendSlice(self.allocator, ",\"shape\":[");
            for (tensor.shape, 0..) |dim, k| {
                if (k > 0) try out.append(self.allocator, ',');
                try appendNumber(self.allocator, &out, @floatFromInt(dim));
            }
            try out.appendSlice(self.allocator, "],\"dtype\":");
            try quoted(self.allocator, &out, tensor.dtype);
            try out.appendSlice(self.allocator, ",\"numel\":");
            try appendNumber(self.allocator, &out, @floatFromInt(tensor.numel()));
            try out.append(self.allocator, '}');
        }
        try out.appendSlice(self.allocator, "]}");
        return out.toOwnedSlice(self.allocator);
    }

    fn toolProbe(self: *Server, arguments: std.json.ObjectMap) ![]u8 {
        const path = try self.stringArgChecked(arguments, "path");
        var bundle = try wsp.loadAny(self.io, self.allocator, path);
        defer bundle.deinit();

        var input = std.ArrayList(f32).empty;
        defer input.deinit(self.allocator);
        if (arguments.get("text")) |value| {
            if (value != .string) return error.InvalidArgument;
            const ids = try tokenizer_mod.encode(self.allocator, &bundle, value.string);
            for (ids) |id| try input.append(self.allocator, @floatFromInt(id));
        } else if (arguments.get("input")) |value| {
            if (value != .array) return error.InvalidArgument;
            for (value.array.items) |item| {
                const number: f64 = switch (item) {
                    .integer => |i| @floatFromInt(i),
                    .float => |f| f,
                    else => return error.InvalidArgument,
                };
                try input.append(self.allocator, @floatCast(number));
            }
        } else {
            return error.MissingArgument;
        }

        const top_k = intArg(arguments, "top_k", 5);
        const max_passes: ?usize = if (arguments.get("max_passes")) |value| switch (value) {
            .integer => |i| @intCast(@max(0, i)),
            else => null,
        } else null;
        const result = try transformer.run(self.allocator, &bundle, input.items, top_k, max_passes, .{});

        var out = std.ArrayList(u8).empty;
        try out.appendSlice(self.allocator, "{\"predicted\":");
        try appendNumber(self.allocator, &out, @floatFromInt(result.behavior.predicted));
        try out.appendSlice(self.allocator, ",\"predicted_label\":");
        try quoted(self.allocator, &out, result.behavior.predicted_label);
        try out.appendSlice(self.allocator, ",\"entropy\":");
        try appendNumber(self.allocator, &out, result.behavior.entropy);
        try out.appendSlice(self.allocator, ",\"margin\":");
        try appendNumber(self.allocator, &out, result.behavior.margin);
        try out.appendSlice(self.allocator, ",\"logits\":");
        try appendNumber(self.allocator, &out, @floatFromInt(result.logits.len));
        try out.appendSlice(self.allocator, ",\"passes\":");
        try appendNumber(self.allocator, &out, @floatFromInt(result.passes));
        try out.appendSlice(self.allocator, ",\"tokens\":");
        try appendNumber(self.allocator, &out, @floatFromInt(result.tokens));
        try out.append(self.allocator, '}');
        return out.toOwnedSlice(self.allocator);
    }

    fn toolDiff(self: *Server, arguments: std.json.ObjectMap) ![]u8 {
        const base_path = try self.stringArgChecked(arguments, "base");
        const edited_path = try self.stringArgChecked(arguments, "edited");
        var base = try wsp.loadAny(self.io, self.allocator, base_path);
        defer base.deinit();
        var edited = try wsp.loadAny(self.io, self.allocator, edited_path);
        defer edited.deinit();

        const Changed = struct { name: []const u8, changed: usize, delta: f64 };
        var list = std.ArrayList(Changed).empty;
        var total: usize = 0;
        for (base.tensors.items) |*tensor| {
            const other = edited.get(tensor.name) orelse continue;
            if (other.numel() != tensor.numel()) continue;
            var changed: usize = 0;
            var delta_sq: f64 = 0;
            for (tensor.values, other.values) |x, y| {
                const diff = @as(f64, x) - @as(f64, y);
                if (diff != 0) changed += 1;
                delta_sq += diff * diff;
            }
            total += changed;
            if (changed > 0) try list.append(self.allocator, .{ .name = tensor.name, .changed = changed, .delta = @sqrt(delta_sq) });
        }
        std.mem.sort(Changed, list.items, {}, struct {
            fn less(_: void, x: Changed, y: Changed) bool {
                return x.delta > y.delta;
            }
        }.less);

        var out = std.ArrayList(u8).empty;
        try out.appendSlice(self.allocator, "{\"changed_params\":");
        try appendNumber(self.allocator, &out, @floatFromInt(total));
        try out.appendSlice(self.allocator, ",\"changed_tensors\":");
        try appendNumber(self.allocator, &out, @floatFromInt(list.items.len));
        try out.appendSlice(self.allocator, ",\"top_tensors\":[");
        for (list.items[0..@min(5, list.items.len)], 0..) |item, i| {
            if (i > 0) try out.append(self.allocator, ',');
            try out.appendSlice(self.allocator, "{\"name\":");
            try quoted(self.allocator, &out, item.name);
            try out.appendSlice(self.allocator, ",\"changed_params\":");
            try appendNumber(self.allocator, &out, @floatFromInt(item.changed));
            try out.appendSlice(self.allocator, ",\"delta_norm\":");
            try appendNumber(self.allocator, &out, item.delta);
            try out.append(self.allocator, '}');
        }
        try out.appendSlice(self.allocator, "]}");
        return out.toOwnedSlice(self.allocator);
    }

    fn toolAudit(self: *Server, arguments: std.json.ObjectMap) ![]u8 {
        const path = try self.stringArgChecked(arguments, "path");
        const manifest_path = try self.stringArgChecked(arguments, "manifest");
        var bundle = try wsp.loadAny(self.io, self.allocator, path);
        defer bundle.deinit();
        const data = try std.Io.Dir.cwd().readFileAlloc(self.io, manifest_path, self.allocator, .limited(64 * 1024 * 1024));
        var parsed = try std.json.parseFromSlice(std.json.Value, self.allocator, data, .{});
        defer parsed.deinit();
        const obj = switch (parsed.value) {
            .object => |o| o,
            else => return error.InvalidManifest,
        };
        const list = switch (obj.get("tensors") orelse return error.InvalidManifest) {
            .array => |arr| arr,
            else => return error.InvalidManifest,
        };
        var modified: usize = 0;
        var missing: usize = 0;
        for (list.items) |item| {
            const entry = switch (item) {
                .object => |o| o,
                else => continue,
            };
            const name = switch (entry.get("name") orelse continue) {
                .string => |text| text,
                else => continue,
            };
            const expected = switch (entry.get("sha256_bytes") orelse entry.get("sha256") orelse continue) {
                .string => |text| text,
                else => continue,
            };
            const actual = (try bundle.tensorByteHashHex(self.allocator, name)) orelse {
                missing += 1;
                continue;
            };
            if (!std.mem.eql(u8, actual, expected)) modified += 1;
        }
        var out = std.ArrayList(u8).empty;
        try out.appendSlice(self.allocator, "{\"status\":");
        try quoted(self.allocator, &out, if (modified == 0 and missing == 0) "pass" else "fail");
        try out.appendSlice(self.allocator, ",\"modified\":");
        try appendNumber(self.allocator, &out, @floatFromInt(modified));
        try out.appendSlice(self.allocator, ",\"missing\":");
        try appendNumber(self.allocator, &out, @floatFromInt(missing));
        try out.append(self.allocator, '}');
        return out.toOwnedSlice(self.allocator);
    }

    fn toolBench(self: *Server, arguments: std.json.ObjectMap) ![]u8 {
        var tasks: []bench_mod.Task = undefined;
        if (try self.optionalPath(arguments, "tasks")) |task_path| {
            const data = try std.Io.Dir.cwd().readFileAlloc(self.io, task_path, self.allocator, .limited(64 * 1024 * 1024));
            var parsed = try std.json.parseFromSlice(std.json.Value, self.allocator, data, .{});
            defer parsed.deinit();
            tasks = try bench_mod.parseTasks(self.allocator, self.io, parsed.value, std.fs.path.dirname(task_path));
        } else {
            tasks = try bench_mod.builtinTasks(self.allocator, self.io);
        }
        const reveal = if (arguments.get("reveal_hidden")) |value| value == .bool and value.bool else false;
        const report = try bench_mod.runSuite(self.allocator, self.io, tasks, reveal);
        var out = std.ArrayList(u8).empty;
        try out.appendSlice(self.allocator, "{\"tasks\":");
        try appendNumber(self.allocator, &out, @floatFromInt(report.tasks));
        try out.appendSlice(self.allocator, ",\"passed\":");
        try appendNumber(self.allocator, &out, @floatFromInt(report.passed));
        try out.appendSlice(self.allocator, ",\"failed\":");
        try appendNumber(self.allocator, &out, @floatFromInt(report.failed));
        try out.appendSlice(self.allocator, ",\"errors\":");
        try appendNumber(self.allocator, &out, @floatFromInt(report.errors));
        try out.appendSlice(self.allocator, ",\"checks\":");
        try appendNumber(self.allocator, &out, @floatFromInt(report.checks));
        try out.appendSlice(self.allocator, ",\"checks_passed\":");
        try appendNumber(self.allocator, &out, @floatFromInt(report.checks_passed));
        try out.appendSlice(self.allocator, ",\"score\":");
        try appendNumber(self.allocator, &out, report.score);
        try out.append(self.allocator, '}');
        return out.toOwnedSlice(self.allocator);
    }

    fn callTool(self: *Server, params: std.json.Value) ![]u8 {
        const obj = switch (params) {
            .object => |o| o,
            else => return error.InvalidParams,
        };
        const name = switch (obj.get("name") orelse return error.InvalidParams) {
            .string => |text| text,
            else => return error.InvalidParams,
        };
        const empty_keys = [_][]const u8{};
        const empty_values = [_]std.json.Value{};
        const empty_arguments = try std.json.ObjectMap.init(self.allocator, &empty_keys, &empty_values);
        const arguments: std.json.ObjectMap = switch (obj.get("arguments") orelse std.json.Value.null) {
            .object => |o| o,
            .null => empty_arguments,
            else => return error.InvalidParams,
        };
        if (std.mem.eql(u8, name, "fingerprint_model")) return self.toolFingerprint(arguments);
        if (std.mem.eql(u8, name, "list_tensors")) return self.toolListTensors(arguments);
        if (std.mem.eql(u8, name, "probe")) return self.toolProbe(arguments);
        if (std.mem.eql(u8, name, "diff_weights")) return self.toolDiff(arguments);
        if (std.mem.eql(u8, name, "audit_against")) return self.toolAudit(arguments);
        if (std.mem.eql(u8, name, "bench_run")) return self.toolBench(arguments);
        return error.UnknownTool;
    }

    /// Handle one JSON-RPC line. Returns null for notifications.
    pub fn handle(self: *Server, line: []const u8) !?[]u8 {
        var parsed = std.json.parseFromSlice(std.json.Value, self.allocator, line, .{}) catch {
            return try errorResponse(self.allocator, null, -32700, "parse error");
        };
        defer parsed.deinit();
        const obj = switch (parsed.value) {
            .object => |o| o,
            else => return try errorResponse(self.allocator, null, -32600, "invalid request"),
        };
        const id = obj.get("id");
        const method_value = obj.get("method") orelse return null;
        const method = switch (method_value) {
            .string => |text| text,
            else => return try errorResponse(self.allocator, id, -32600, "invalid method"),
        };
        if (std.mem.eql(u8, method, "notifications/initialized") or std.mem.eql(u8, method, "notifications/cancelled")) {
            return null;
        }
        if (std.mem.eql(u8, method, "initialize")) {
            const result = try std.fmt.allocPrint(
                self.allocator,
                "{{\"protocolVersion\":\"{s}\",\"capabilities\":{{\"tools\":{{\"listChanged\":false}}}},\"serverInfo\":{{\"name\":\"wspz-mcp\",\"version\":\"{s}\"}}}}",
                .{ PROTOCOL_VERSION, VERSION },
            );
            defer self.allocator.free(result);
            return try successResponse(self.allocator, id, result);
        }
        if (std.mem.eql(u8, method, "ping")) {
            return try successResponse(self.allocator, id, "{}");
        }
        if (std.mem.eql(u8, method, "tools/list")) {
            // JSON-RPC is line-delimited: flatten the readable multi-line schema.
            const flat = try self.allocator.dupe(u8, TOOLS_JSON);
            defer self.allocator.free(flat);
            for (flat) |*ch| {
                if (ch.* == '\n' or ch.* == '\r') ch.* = ' ';
            }
            const result = try std.fmt.allocPrint(self.allocator, "{{\"tools\":{s}}}", .{flat});
            defer self.allocator.free(result);
            return try successResponse(self.allocator, id, result);
        }
        if (std.mem.eql(u8, method, "tools/call")) {
            const params = obj.get("params") orelse return try errorResponse(self.allocator, id, -32602, "missing params");
            const tool_result = self.callTool(params) catch |err| {
                return try errorResponse(self.allocator, id, -32000, @errorName(err));
            };
            defer self.allocator.free(tool_result);
            var out = std.ArrayList(u8).empty;
            try out.appendSlice(self.allocator, "{\"content\":[{\"type\":\"text\",\"text\":");
            try quoted(self.allocator, &out, tool_result);
            try out.appendSlice(self.allocator, "}],\"isError\":false}");
            return try successResponse(self.allocator, id, out.items);
        }
        return try errorResponse(self.allocator, id, -32601, "method not found");
    }

    fn successResponse(allocator: std.mem.Allocator, id: ?std.json.Value, result: []const u8) !?[]u8 {
        var out = std.ArrayList(u8).empty;
        try out.appendSlice(allocator, "{\"jsonrpc\":\"2.0\",\"id\":");
        try appendId(allocator, &out, id);
        try out.appendSlice(allocator, ",\"result\":");
        try out.appendSlice(allocator, result);
        try out.append(allocator, '}');
        return try out.toOwnedSlice(allocator);
    }

    fn errorResponse(allocator: std.mem.Allocator, id: ?std.json.Value, code: i64, message: []const u8) !?[]u8 {
        var out = std.ArrayList(u8).empty;
        try out.appendSlice(allocator, "{\"jsonrpc\":\"2.0\",\"id\":");
        try appendId(allocator, &out, id);
        try out.appendSlice(allocator, ",\"error\":{\"code\":");
        const part = try std.fmt.allocPrint(allocator, "{d}", .{code});
        defer allocator.free(part);
        try out.appendSlice(allocator, part);
        try out.appendSlice(allocator, ",\"message\":");
        try quoted(allocator, &out, message);
        try out.appendSlice(allocator, "}}");
        return try out.toOwnedSlice(allocator);
    }

    /// Serve line-delimited JSON-RPC over stdio until EOF.
    pub fn serve(self: *Server) !void {
        var buffer: [64 * 1024]u8 = undefined;
        var reader = std.Io.File.stdin().reader(self.io, &buffer);
        while (try reader.interface.takeDelimiter('\n')) |line| {
            const trimmed = std.mem.trim(u8, line, " \r\t");
            if (trimmed.len == 0) continue;
            // Per-request arena keeps long-running sessions memory-bounded.
            var arena = std.heap.ArenaAllocator.init(self.allocator);
            defer arena.deinit();
            const saved = self.allocator;
            self.allocator = arena.allocator();
            const response = self.handle(trimmed) catch |err| blk: {
                self.allocator = saved;
                const fallback = try errorResponse(saved, null, -32603, @errorName(err));
                break :blk fallback;
            };
            self.allocator = saved;
            if (response) |text| {
                try std.Io.File.stdout().writeStreamingAll(self.io, text);
                try std.Io.File.stdout().writeStreamingAll(self.io, "\n");
            }
        }
    }
};

test "mcp initialize, tools/list and notifications" {
    var server = try Server.init(std.testing.allocator, std.testing.io, &.{"/tmp"}, false);
    defer server.deinit();

    const init_response = (try server.handle("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\"}")).?;
    defer std.testing.allocator.free(init_response);
    try std.testing.expect(std.mem.indexOf(u8, init_response, "wspz-mcp") != null);

    const list_response = (try server.handle("{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\"}")).?;
    defer std.testing.allocator.free(list_response);
    try std.testing.expect(std.mem.indexOf(u8, list_response, "fingerprint_model") != null);
    try std.testing.expect(std.mem.indexOf(u8, list_response, "\n") == null);

    try std.testing.expect((try server.handle("{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}")) == null);
}

test "mcp rejects paths outside the roots" {
    var server = try Server.init(std.testing.allocator, std.testing.io, &.{"/tmp"}, false);
    defer server.deinit();
    const response = (try server.handle("{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"fingerprint_model\",\"arguments\":{\"path\":\"/etc/passwd\"}}}")).?;
    defer std.testing.allocator.free(response);
    try std.testing.expect(std.mem.indexOf(u8, response, "PathNotAllowed") != null);
}
