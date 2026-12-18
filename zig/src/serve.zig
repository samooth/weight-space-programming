//! Localhost HTTP workbench server in Zig (stdlib only).
//!
//! Endpoints:
//!   GET  /api/health
//!   GET  /api/csrf
//!   GET  /api/models
//!   GET  /api/tensor?root=0&path=MODEL&name=TENSOR
//!   GET  /files?path=RELATIVE
//!   POST /api/probe              {root,path,input|inputs,top_k,max_passes}
//!   POST /api/compare/stream     {base,edited,input,top_k,max_passes}  (SSE)
//!
//! Security: binds to the given host (localhost by default), every model path
//! is checked against --allow-root, POST bodies are size-limited and require
//! the CSRF token returned by /api/csrf.

const std = @import("std");
const wsp = @import("wsp.zig");
const transformer = @import("transformer.zig");
const safe_path = @import("safe_path.zig");
const microscope_mod = @import("microscope.zig");

pub const VERSION = "0.1.0";
const MAX_BODY = 1_000_000;
const SUPPORTED_SUFFIXES = [_][]const u8{ ".json", ".npz", ".safetensors", ".pt", ".pth", ".bin", ".npy", ".gguf" };

pub const Options = struct {
    roots: []const []const u8,
    host: []const u8 = "127.0.0.1",
    port: u16 = 7860,
    output_root: []const u8,
    csrf_token: []const u8,
    template_path: []const u8 = "tools/wsp/templates/microscope.html",
};

const Response = struct {
    status: std.http.Status = .ok,
    content_type: []const u8 = "application/json",
    body: []const u8,
};

fn respond(request: *std.http.Server.Request, response: Response) !void {
    try request.respond(response.body, .{
        .status = response.status,
        .extra_headers = &.{.{ .name = "content-type", .value = response.content_type }},
        .keep_alive = true,
    });
}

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

fn appendArray(allocator: std.mem.Allocator, out: *std.ArrayList(u8), values: []const f32) !void {
    try out.append(allocator, '[');
    for (values, 0..) |value, i| {
        if (i > 0) try out.append(allocator, ',');
        try appendNumber(allocator, out, value);
    }
    try out.append(allocator, ']');
}

fn queryValue(allocator: std.mem.Allocator, target: []const u8, key: []const u8) !?[]const u8 {
    const start = std.mem.indexOfScalar(u8, target, '?') orelse return null;
    var it = std.mem.splitScalar(u8, target[start + 1 ..], '&');
    while (it.next()) |pair| {
        const eq = std.mem.indexOfScalar(u8, pair, '=') orelse continue;
        if (!std.mem.eql(u8, pair[0..eq], key)) continue;
        const buffer = try allocator.dupe(u8, pair[eq + 1 ..]);
        return std.Uri.percentDecodeInPlace(buffer);
    }
    return null;
}

fn headerValue(request: *const std.http.Server.Request, name: []const u8) ?[]const u8 {
    var it = request.iterateHeaders();
    while (it.next()) |header| {
        if (std.ascii.eqlIgnoreCase(header.name, name)) return header.value;
    }
    return null;
}

fn isSupportedFile(name: []const u8) bool {
    for (SUPPORTED_SUFFIXES) |suffix| {
        if (std.mem.endsWith(u8, name, suffix)) return true;
    }
    return false;
}

fn modelsJson(allocator: std.mem.Allocator, io: std.Io, roots: []const []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    try out.append(allocator, '[');
    var first = true;
    var count: usize = 0;
    for (roots, 0..) |root, index| {
        var dir = std.Io.Dir.cwd().openDir(io, root, .{ .iterate = true }) catch continue;
        defer dir.close(io);
        var walker = try dir.walk(allocator);
        defer walker.deinit();
        while (try walker.next(io)) |entry| {
            if (entry.kind != .file) continue;
            if (!isSupportedFile(entry.path)) continue;
            if (std.mem.indexOf(u8, entry.path, ".git") != null) continue;
            if (std.mem.indexOf(u8, entry.path, ".venv") != null) continue;
            if (std.mem.indexOf(u8, entry.path, ".zig-cache") != null) continue;
            if (count >= 500) break;
            count += 1;
            if (!first) try out.append(allocator, ',');
            first = false;
            const part = try std.fmt.allocPrint(allocator, "{{\"root\":{d},\"path\":", .{index});
            defer allocator.free(part);
            try out.appendSlice(allocator, part);
            try quoted(allocator, &out, entry.path);
            try out.append(allocator, '}');
        }
    }
    try out.append(allocator, ']');
    return out.toOwnedSlice(allocator);
}

fn loadModel(
    allocator: std.mem.Allocator,
    io: std.Io,
    roots: []const []const u8,
    root_index: usize,
    relative: []const u8,
) !wsp.Bundle {
    if (root_index >= roots.len) return error.InvalidRoot;
    const base = try safe_path.check(allocator, io, roots, roots[root_index]);
    const joined = try std.fs.path.join(allocator, &.{ base, relative });
    _ = try safe_path.check(allocator, io, roots, joined);
    return wsp.loadAny(io, allocator, joined);
}

fn getInt(value: ?std.json.Value, default: usize) usize {
    const raw = value orelse return default;
    return switch (raw) {
        .integer => |i| @intCast(@max(0, i)),
        else => default,
    };
}

fn getRef(value: ?std.json.Value) ?std.json.ObjectMap {
    const raw = value orelse return null;
    return switch (raw) {
        .object => |o| o,
        else => null,
    };
}

pub const ModelRef = struct { root: usize, path: []const u8 };

fn refPath(allocator: std.mem.Allocator, object: std.json.ObjectMap) !ModelRef {
    const root = getInt(object.get("root"), 0);
    const path_value = object.get("path") orelse return error.MissingArgument;
    const path = switch (path_value) {
        .string => |text| try allocator.dupe(u8, text),
        else => return error.InvalidArgument,
    };
    return .{ .root = root, .path = path };
}

fn inputFromBody(allocator: std.mem.Allocator, object: std.json.ObjectMap) ![]f32 {
    const value = object.get("input") orelse object.get("inputs") orelse return error.MissingArgument;
    const items = switch (value) {
        .array => |arr| arr,
        else => return error.InvalidArgument,
    };
    var out = std.ArrayList(f32).empty;
    for (items.items) |item| {
        const number: f64 = switch (item) {
            .integer => |i| @floatFromInt(i),
            .float => |f| f,
            else => return error.InvalidArgument,
        };
        try out.append(allocator, @floatCast(number));
    }
    return out.toOwnedSlice(allocator);
}

fn probeJson(
    allocator: std.mem.Allocator,
    io: std.Io,
    roots: []const []const u8,
    target: ModelRef,
    input: []const f32,
    top_k: usize,
    max_passes: ?usize,
) ![]u8 {
    var bundle = try loadModel(allocator, io, roots, target.root, target.path);
    defer bundle.deinit();
    const result = try transformer.run(allocator, &bundle, input, top_k, max_passes, .{});
    var out = std.ArrayList(u8).empty;
    try out.appendSlice(allocator, "{\"predicted\":");
    try appendNumber(allocator, &out, @floatFromInt(result.behavior.predicted));
    try out.appendSlice(allocator, ",\"predicted_label\":");
    try quoted(allocator, &out, result.behavior.predicted_label);
    try out.appendSlice(allocator, ",\"entropy\":");
    try appendNumber(allocator, &out, result.behavior.entropy);
    try out.appendSlice(allocator, ",\"margin\":");
    try appendNumber(allocator, &out, result.behavior.margin);
    try out.appendSlice(allocator, ",\"passes\":");
    try appendNumber(allocator, &out, @floatFromInt(result.passes));
    try out.appendSlice(allocator, ",\"tokens\":");
    try appendNumber(allocator, &out, @floatFromInt(result.tokens));
    try out.appendSlice(allocator, ",\"top_k\":[");
    for (result.behavior.top_k, 0..) |item, i| {
        if (i > 0) try out.append(allocator, ',');
        const part = try std.fmt.allocPrint(
            allocator,
            "{{\"index\":{d},\"label\":\"{s}\",\"probability\":",
            .{ item.index, item.label },
        );
        defer allocator.free(part);
        try out.appendSlice(allocator, part);
        try appendNumber(allocator, &out, item.probability);
        try out.append(allocator, '}');
    }
    try out.append(allocator, ']');
    try out.appendSlice(allocator, ",\"logits\":");
    try appendArray(allocator, &out, result.logits);
    try out.append(allocator, '}');
    return out.toOwnedSlice(allocator);
}

fn handleRequest(
    allocator: std.mem.Allocator,
    io: std.Io,
    options: Options,
    request: *std.http.Server.Request,
) !void {
    const target = request.head.target;
    const path = if (std.mem.indexOfScalar(u8, target, '?')) |q| target[0..q] else target;

    if (request.head.method == .GET or request.head.method == .HEAD) {
        if (std.mem.eql(u8, path, "/api/health")) {
            const body = try std.fmt.allocPrint(
                allocator,
                "{{\"status\":\"ok\",\"engine\":\"zig\",\"version\":\"{s}\"}}",
                .{VERSION},
            );
            return respond(request, .{ .body = body });
        }
        if (std.mem.eql(u8, path, "/api/csrf")) {
            const body = try std.fmt.allocPrint(allocator, "{{\"csrf_token\":\"{s}\"}}", .{options.csrf_token});
            return respond(request, .{ .body = body });
        }
        if (std.mem.eql(u8, path, "/api/models")) {
            const body = try modelsJson(allocator, io, options.roots);
            return respond(request, .{ .body = body });
        }
        if (std.mem.eql(u8, path, "/api/tensor")) {
            const root_index = if (try queryValue(allocator, target, "root")) |raw|
                (std.fmt.parseInt(usize, raw, 10) catch 0)
            else
                0;
            const relative = (try queryValue(allocator, target, "path")) orelse return error.MissingArgument;
            const name = (try queryValue(allocator, target, "name")) orelse return error.MissingArgument;
            var bundle = try loadModel(allocator, io, options.roots, root_index, relative);
            defer bundle.deinit();
            const tensor = bundle.get(name) orelse return error.TensorNotFound;
            const stats = tensor.stats();
            var out = std.ArrayList(u8).empty;
            try out.appendSlice(allocator, "{\"name\":");
            try quoted(allocator, &out, tensor.name);
            try out.appendSlice(allocator, ",\"shape\":[");
            for (tensor.shape, 0..) |dim, i| {
                if (i > 0) try out.append(allocator, ',');
                try appendNumber(allocator, &out, @floatFromInt(dim));
            }
            try out.appendSlice(allocator, "],\"dtype\":");
            try quoted(allocator, &out, tensor.dtype);
            try out.appendSlice(allocator, ",\"numel\":");
            try appendNumber(allocator, &out, @floatFromInt(tensor.numel()));
            try out.appendSlice(allocator, ",\"l2_norm\":");
            try appendNumber(allocator, &out, stats.l2_norm);
            try out.appendSlice(allocator, ",\"mean\":");
            try appendNumber(allocator, &out, stats.mean);
            try out.appendSlice(allocator, ",\"std\":");
            try appendNumber(allocator, &out, stats.std);
            try out.appendSlice(allocator, ",\"values\":");
            const cap = @min(tensor.values.len, 4096);
            try appendArray(allocator, &out, tensor.values[0..cap]);
            try out.append(allocator, '}');
            return respond(request, .{ .body = out.items });
        }
        if (std.mem.eql(u8, path, "/files")) {
            const relative = (try queryValue(allocator, target, "path")) orelse return error.MissingArgument;
            const joined = try std.fs.path.join(allocator, &.{ options.output_root, relative });
            _ = try safe_path.check(allocator, io, &.{options.output_root}, joined);
            const data = std.Io.Dir.cwd().readFileAlloc(io, joined, allocator, .limited(64 * 1024 * 1024)) catch {
                return respond(request, .{ .status = .not_found, .body = "{\"error\":\"not_found\"}" });
            };
            const content_type = if (std.mem.endsWith(u8, relative, ".html")) "text/html; charset=utf-8" else "application/octet-stream";
            return respond(request, .{ .body = data, .content_type = content_type });
        }
        if (std.mem.eql(u8, path, "/")) {
            const body =
                "<!doctype html><meta charset=utf-8><title>wspz serve</title>" ++
                "<h1>wspz serve</h1><p>Zig workbench API. See /api/health, /api/csrf, /api/models.</p>";
            return respond(request, .{ .body = body, .content_type = "text/html; charset=utf-8" });
        }
        return respond(request, .{ .status = .not_found, .body = "{\"error\":\"not_found\"}" });
    }

    if (request.head.method != .POST) {
        return respond(request, .{ .status = .method_not_allowed, .body = "{\"error\":\"method_not_allowed\"}" });
    }

    const token = headerValue(request, "x-csrf-token") orelse "";
    if (!std.mem.eql(u8, token, options.csrf_token)) {
        return respond(request, .{ .status = .forbidden, .body = "{\"error\":\"invalid_csrf_token\"}" });
    }

    var body_buffer: [8192]u8 = undefined;
    const body_reader = request.readerExpectNone(&body_buffer);
    const body = try body_reader.allocRemaining(allocator, .limited(MAX_BODY));
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch {
        return respond(request, .{ .status = .bad_request, .body = "{\"error\":\"invalid_json\"}" });
    };
    defer parsed.deinit();
    const object = switch (parsed.value) {
        .object => |o| o,
        else => return respond(request, .{ .status = .bad_request, .body = "{\"error\":\"invalid_json\"}" }),
    };

    if (std.mem.eql(u8, path, "/api/probe")) {
        const ref = try refPath(allocator, object);
        const input = try inputFromBody(allocator, object);
        const top_k = getInt(object.get("top_k"), 5);
        const max_passes: ?usize = if (object.get("max_passes")) |value| switch (value) {
            .integer => |i| @intCast(@max(0, i)),
            else => null,
        } else null;
        const result = probeJson(allocator, io, options.roots, ref, input, top_k, max_passes) catch |err| {
            const message = try std.fmt.allocPrint(allocator, "{{\"error\":\"{s}\"}}", .{@errorName(err)});
            return respond(request, .{ .status = .bad_request, .body = message });
        };
        return respond(request, .{ .body = result });
    }

    if (std.mem.eql(u8, path, "/api/microscope")) {
        const ref = try refPath(allocator, object);
        const compare_ref: ?ModelRef = if (getRef(object.get("compare"))) |compare_obj|
            try refPath(allocator, compare_obj)
        else
            null;
        const input = try inputFromBody(allocator, object);
        const top_k = getInt(object.get("top_k"), 5);
        const max_passes: ?usize = if (object.get("max_passes")) |value| switch (value) {
            .integer => |i| @intCast(@max(0, i)),
            else => null,
        } else null;
        const capture_text: []const u8 = if (object.get("capture")) |value| switch (value) {
            .string => |text| text,
            else => "behavior,logits",
        } else "behavior,logits";

        var bundle = try loadModel(allocator, io, options.roots, ref.root, ref.path);
        defer bundle.deinit();
        var edited: ?wsp.Bundle = null;
        if (compare_ref) |compare_target| {
            edited = try loadModel(allocator, io, options.roots, compare_target.root, compare_target.path);
        }
        defer if (edited) |*other| other.deinit();

        const page = try microscope_mod.buildHtml(
            allocator,
            io,
            &bundle,
            if (edited) |*other| other else null,
            .{
                .template_path = options.template_path,
                .title = if (object.get("title")) |value| switch (value) {
                    .string => |text| text,
                    else => "WSP Microscope (Zig serve)",
                } else "WSP Microscope (Zig serve)",
                .source = ref.path,
                .input = input,
                .top_k = top_k,
                .max_passes = max_passes,
                .captures = .{
                    .attention = std.mem.indexOf(u8, capture_text, "attention") != null,
                    .activations = std.mem.indexOf(u8, capture_text, "activations") != null,
                    .logit_lens = std.mem.indexOf(u8, capture_text, "logit_lens") != null,
                },
            },
        );

        var random_bytes: [8]u8 = undefined;
        io.random(&random_bytes);
        const hex = std.fmt.bytesToHex(random_bytes, .lower);
        const filename = try std.fmt.allocPrint(allocator, "microscope_{s}.html", .{&hex});
        const relative = try std.fs.path.join(allocator, &.{ "labs", filename });
        const full = try std.fs.path.join(allocator, &.{ options.output_root, relative });
        _ = try safe_path.check(allocator, io, &.{options.output_root}, full);
        const labs = try std.fs.path.join(allocator, &.{ options.output_root, "labs" });
        try std.Io.Dir.cwd().createDirPath(io, labs);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = full, .data = page });

        var out = std.ArrayList(u8).empty;
        try out.appendSlice(allocator, "{\"url\":");
        const url = try std.fmt.allocPrint(allocator, "/files?path={s}", .{relative});
        defer allocator.free(url);
        try quoted(allocator, &out, url);
        try out.appendSlice(allocator, ",\"path\":");
        try quoted(allocator, &out, full);
        try out.appendSlice(allocator, ",\"views\":");
        try appendNumber(allocator, &out, @floatFromInt(if (compare_ref != null) @as(usize, 2) else 1));
        try out.appendSlice(allocator, ",\"adapter\":\"zig\"}");
        return respond(request, .{ .body = out.items });
    }

    if (std.mem.eql(u8, path, "/api/compare/stream")) {
        const base_ref = try refPath(allocator, getRef(object.get("base")) orelse return error.MissingArgument);
        const edited_ref = try refPath(allocator, getRef(object.get("edited")) orelse return error.MissingArgument);
        const input = try inputFromBody(allocator, object);
        const top_k = getInt(object.get("top_k"), 5);
        const max_passes: ?usize = if (object.get("max_passes")) |value| switch (value) {
            .integer => |i| @intCast(@max(0, i)),
            else => null,
        } else null;

        var chunk_buffer: [4096]u8 = undefined;
        var stream = try request.respondStreaming(&chunk_buffer, .{
            .respond_options = .{
                .status = .ok,
                .extra_headers = &.{.{ .name = "content-type", .value = "text/event-stream" }},
                .keep_alive = false,
            },
        });
        defer stream.end() catch {};

        var base_entropy: f64 = 0;
        var edited_entropy: f64 = 0;
        var base_margin: f64 = 0;
        var edited_margin: f64 = 0;
        var base_pred: usize = 0;
        var edited_pred: usize = 0;

        var base_bundle = try loadModel(allocator, io, options.roots, base_ref.root, base_ref.path);
        defer base_bundle.deinit();
        const base_result = try transformer.run(allocator, &base_bundle, input, top_k, max_passes, .{});
        base_entropy = base_result.behavior.entropy;
        base_margin = base_result.behavior.margin;
        base_pred = base_result.behavior.predicted;
        try stream.writer.print("event: start\ndata: {{\"input\":{d},\"max_passes\":", .{input.len});
        if (max_passes) |limit| try stream.writer.print("{d}", .{limit}) else try stream.writer.writeAll("null");
        try stream.writer.writeAll("}\n\n");
        try stream.flush();

        try stream.writer.print("event: base\ndata: {{\"predicted\":{d},\"entropy\":", .{base_pred});
        try stream.writer.print("{d}", .{base_entropy});
        try stream.writer.print(",\"margin\":{d}}}\n\n", .{base_margin});
        try stream.flush();

        var edited_bundle = try loadModel(allocator, io, options.roots, edited_ref.root, edited_ref.path);
        defer edited_bundle.deinit();
        const edited_result = try transformer.run(allocator, &edited_bundle, input, top_k, max_passes, .{});
        edited_entropy = edited_result.behavior.entropy;
        edited_margin = edited_result.behavior.margin;
        edited_pred = edited_result.behavior.predicted;
        try stream.writer.print("event: edited\ndata: {{\"predicted\":{d},\"entropy\":", .{edited_pred});
        try stream.writer.print("{d}", .{edited_entropy});
        try stream.writer.print(",\"margin\":{d}}}\n\n", .{edited_margin});
        try stream.flush();

        try stream.writer.writeAll("event: delta\ndata: {\"entropy\":");
        try stream.writer.print("{d}", .{edited_entropy - base_entropy});
        try stream.writer.writeAll(",\"margin\":");
        try stream.writer.print("{d}", .{edited_margin - base_margin});
        try stream.writer.print(",\"prediction_changed\":{s}}}\n\n", .{if (edited_pred != base_pred) "true" else "false"});
        try stream.writer.writeAll("event: done\ndata: {\"status\":\"ok\"}\n\n");
        try stream.flush();
        return;
    }

    return respond(request, .{ .status = .not_found, .body = "{\"error\":\"not_found\"}" });
}

fn handleConnection(
    io: std.Io,
    allocator: std.mem.Allocator,
    options: Options,
    stream: std.Io.net.Stream,
) !void {
    var read_buffer: [16 * 1024]u8 = undefined;
    var write_buffer: [16 * 1024]u8 = undefined;
    var net_reader = stream.reader(io, &read_buffer);
    var net_writer = stream.writer(io, &write_buffer);
    var server = std.http.Server.init(&net_reader.interface, &net_writer.interface);

    while (server.reader.state == .ready) {
        var request = server.receiveHead() catch |err| switch (err) {
            error.HttpConnectionClosing => return,
            else => return err,
        };
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        handleRequest(arena.allocator(), io, options, &request) catch |err| {
            const message = try std.fmt.allocPrint(arena.allocator(), "{{\"error\":\"{s}\"}}", .{@errorName(err)});
            const status: std.http.Status = switch (err) {
                error.PathNotAllowed => .forbidden,
                error.MissingArgument, error.InvalidArgument, error.InvalidRoot => .bad_request,
                error.TensorNotFound => .not_found,
                else => .internal_server_error,
            };
            request.respond(message, .{
                .status = status,
                .extra_headers = &.{.{ .name = "content-type", .value = "application/json" }},
            }) catch {};
        };
    }
}

pub fn run(io: std.Io, allocator: std.mem.Allocator, options: Options) !void {
    const resolved_roots = try safe_path.resolveRoots(allocator, options.roots);
    const address = try std.Io.net.IpAddress.parse(options.host, options.port);
    var listener = try address.listen(io, .{});
    defer listener.deinit(io);

    const message = try std.fmt.allocPrint(
        allocator,
        "wspz serve on http://{s}:{d} (csrf token {s})\n",
        .{ options.host, options.port, options.csrf_token },
    );
    defer allocator.free(message);
    try std.Io.File.stdout().writeStreamingAll(io, message);

    while (true) {
        const stream = try listener.accept(io);
        handleConnection(io, allocator, .{
            .roots = resolved_roots,
            .host = options.host,
            .port = options.port,
            .output_root = options.output_root,
            .csrf_token = options.csrf_token,
            .template_path = options.template_path,
        }, stream) catch {};
        stream.close(io);
    }
}
