const std = @import("std");
const wsp = @import("wsp.zig");
const probe_mod = @import("probe.zig");
const gguf = @import("gguf.zig");

fn writeOut(io: std.Io, text: []const u8) !void {
    try std.Io.File.stdout().writeStreamingAll(io, text);
}

fn writeErr(io: std.Io, text: []const u8) !void {
    try std.Io.File.stderr().writeStreamingAll(io, text);
}

fn flagValue(args: []const []const u8, name: []const u8) ?[]const u8 {
    for (args, 0..) |a, i| {
        if (std.mem.eql(u8, a, name) and i + 1 < args.len) return args[i + 1];
    }
    return null;
}

fn hasFlag(args: []const []const u8, name: []const u8) bool {
    for (args) |a| if (std.mem.eql(u8, a, name)) return true;
    return false;
}

fn parseVector(allocator: std.mem.Allocator, text: []const u8) ![]f32 {
    const wide = try parseVectorF64(allocator, text);
    const out = try allocator.alloc(f32, wide.len);
    for (wide, 0..) |v, i| out[i] = @floatCast(v);
    return out;
}

fn parseVectorF64(allocator: std.mem.Allocator, text: []const u8) ![]f64 {
    var out = std.ArrayList(f64).empty;
    var it = std.mem.splitScalar(u8, text, ',');
    while (it.next()) |part| {
        const cleaned = std.mem.trim(u8, part, " \t[]\n");
        if (cleaned.len == 0) continue;
        try out.append(allocator, try std.fmt.parseFloat(f64, cleaned));
    }
    return out.toOwnedSlice(allocator);
}

fn appendFmt(allocator: std.mem.Allocator, list: *std.ArrayList(u8), comptime fmt: []const u8, args: anytype) !void {
    const part = try std.fmt.allocPrint(allocator, fmt, args);
    defer allocator.free(part);
    try list.appendSlice(allocator, part);
}

fn loadAny(io: std.Io, allocator: std.mem.Allocator, path: []const u8) !wsp.Bundle {
    if (std.mem.endsWith(u8, path, ".gguf")) return wsp.loadGGUF(io, allocator, path);
    return wsp.loadBundle(io, allocator, path);
}

fn require(args: []const []const u8, index: usize, io: std.Io, usage: []const u8) ![]const u8 {
    if (index >= args.len) {
        try writeErr(io, usage);
        std.process.exit(2);
    }
    return args[index];
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const allocator = init.arena.allocator();
    const args = try init.minimal.args.toSlice(allocator);
    if (args.len < 2) {
        try writeErr(io, "usage: wspz <command> [args]\n");
        std.process.exit(2);
    }
    const cmd = args[1];

    if (std.mem.eql(u8, cmd, "--help") or std.mem.eql(u8, cmd, "-h")) {
        try writeOut(
            io,
            "wspz commands:\n" ++
                "  info FILE.gguf | fingerprint FILE | manifest FILE | inspect FILE\n" ++
                "  diff A B | audit FILE --against MANIFEST\n" ++
                "  probe FILE INPUT [--top-k N] [--max-passes N]\n" ++
                "  jspace FILE INPUT\n" ++
                "  edit FILE --op scale|prune|rank1|project_out --tensor NAME --out OUT\n" ++
                "  microscope FILE INPUT --out page.html\n",
        );
        return;
    }

    if (std.mem.eql(u8, cmd, "info")) {
        const path = try require(args, 2, io, "usage: wspz info FILE.gguf\n");
        const data = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(2 * 1024 * 1024 * 1024));
        var info = try gguf.readInfo(allocator, data);
        defer gguf.freeInfo(allocator, &info);
        const head = try std.fmt.allocPrint(allocator, "GGUF version={d} metadata={d} tensors={d}\n", .{ info.version, info.metadata_count, info.tensors.items.len });
        try writeOut(io, head);
        for (info.tensors.items) |t| {
            var name = std.ArrayList(u8).empty;
            defer name.deinit(allocator);
            try name.appendSlice(allocator, t.name);
            try name.appendSlice(allocator, " shape=[");
            for (t.dims, 0..) |d, i| {
                if (i > 0) try name.appendSlice(allocator, ",");
                const part = try std.fmt.allocPrint(allocator, "{d}", .{d});
                defer allocator.free(part);
                try name.appendSlice(allocator, part);
            }
            const line = try std.fmt.allocPrint(allocator, "{s}] dtype={d}\n", .{ name.items, t.dtype });
            try writeOut(io, line);
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "fingerprint") or std.mem.eql(u8, cmd, "manifest")) {
        const path = try require(args, 2, io, "usage: wspz fingerprint FILE\n");
        var bundle = try loadAny(io, allocator, path);
        defer bundle.deinit();
        const fp = try bundle.fingerprintHex(allocator);
        if (std.mem.eql(u8, cmd, "fingerprint")) {
            const line = try std.fmt.allocPrint(allocator, "{s}\n", .{fp});
            try writeOut(io, line);
        } else {
            const line = try std.fmt.allocPrint(
                allocator,
                "{{\"source\":\"{s}\",\"tensor_count\":{d},\"total_parameters\":{d},\"fingerprint\":\"{s}\"}}\n",
                .{ path, bundle.tensors.items.len, bundle.totalParameters(), fp },
            );
            try writeOut(io, line);
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "inspect")) {
        const path = try require(args, 2, io, "usage: wspz inspect FILE\n");
        var bundle = try loadAny(io, allocator, path);
        defer bundle.deinit();
        for (bundle.tensors.items) |t| {
            const s = t.stats();
            const line = try std.fmt.allocPrint(
                allocator,
                "{s} shape=({d}) params={d} norm={d:.6} mean={d:.6} std={d:.6} sparsity={d:.6}\n",
                .{ t.name, t.shape[0], t.numel(), s.l2_norm, s.mean, s.std, s.sparsity },
            );
            try writeOut(io, line);
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "diff")) {
        const a_path = try require(args, 2, io, "usage: wspz diff A B\n");
        const b_path = try require(args, 3, io, "usage: wspz diff A B\n");
        var a = try loadAny(io, allocator, a_path);
        defer a.deinit();
        var b = try loadAny(io, allocator, b_path);
        defer b.deinit();
        const line = try std.fmt.allocPrint(allocator, "tool=wspz diff source={s} edited={s}\n", .{ a_path, b_path });
        try writeOut(io, line);
        for (a.tensors.items) |*ta| {
            const tb = b.get(ta.name) orelse continue;
            var changed: usize = 0;
            var sum_sq: f64 = 0;
            for (ta.values, tb.values) |x, y| {
                const d = @as(f64, x) - @as(f64, y);
                if (d != 0) changed += 1;
                sum_sq += d * d;
            }
            const row = try std.fmt.allocPrint(
                allocator,
                "{s} changed_params={d} delta_norm={d:.6}\n",
                .{ ta.name, changed, @sqrt(sum_sq) },
            );
            try writeOut(io, row);
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "audit")) {
        const path = try require(args, 2, io, "usage: wspz audit FILE --against MANIFEST\n");
        const against = flagValue(args, "--against") orelse {
            try writeErr(io, "--against is required\n");
            std.process.exit(2);
        };
        var bundle = try loadAny(io, allocator, path);
        defer bundle.deinit();
        const data = try std.Io.Dir.cwd().readFileAlloc(io, against, allocator, .limited(64 * 1024 * 1024));
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, data, .{});
        defer parsed.deinit();
        const obj = switch (parsed.value) {
            .object => |o| o,
            else => return error.InvalidManifest,
        };
        const list = switch (obj.get("tensors") orelse return error.InvalidManifest) {
            .array => |a| a,
            else => return error.InvalidManifest,
        };
        var modified: usize = 0;
        for (list.items) |item| {
            const io_obj = switch (item) {
                .object => |o| o,
                else => continue,
            };
            const name_v = io_obj.get("name") orelse continue;
            const name = switch (name_v) {
                .string => |s| s,
                else => continue,
            };
            const expected_v = io_obj.get("sha256_bytes") orelse io_obj.get("sha256") orelse continue;
            const expected = switch (expected_v) {
                .string => |s| s,
                else => continue,
            };
            const actual = (try bundle.tensorByteHashHex(allocator, name)) orelse {
                const row = try std.fmt.allocPrint(allocator, "removed {s}\n", .{name});
                try writeOut(io, row);
                modified += 1;
                continue;
            };
            if (!std.mem.eql(u8, actual, expected)) {
                const row = try std.fmt.allocPrint(allocator, "modified {s}\n", .{name});
                try writeOut(io, row);
                modified += 1;
            }
        }
        const summary = try std.fmt.allocPrint(allocator, "status={s} modified={d}\n", .{ if (modified == 0) "pass" else "fail", modified });
        try writeOut(io, summary);
        return;
    }

    if (std.mem.eql(u8, cmd, "probe")) {
        const path = try require(args, 2, io, "usage: wspz probe FILE INPUT\n");
        const input_text = try require(args, 3, io, "usage: wspz probe FILE INPUT\n");
        const input = try parseVector(allocator, input_text);
        const top_k = if (flagValue(args, "--top-k")) |v| try std.fmt.parseInt(usize, v, 10) else 5;
        const max_passes = if (flagValue(args, "--max-passes")) |v| try std.fmt.parseInt(usize, v, 10) else null;
        var bundle = try loadAny(io, allocator, path);
        defer bundle.deinit();
        const result = probe_mod.probe(allocator, &bundle, input, .relu, top_k, null, max_passes) catch |err| {
            const msg = try std.fmt.allocPrint(allocator, "probe failed: {s}\n", .{@errorName(err)});
            try writeErr(io, msg);
            std.process.exit(2);
        };
        const line = try std.fmt.allocPrint(
            allocator,
            "prediction={d} entropy={d:.6} margin={d:.6} passes={d} tokens={d} logits=[{d:.6},{d:.6}]\n",
            .{ result.behavior.predicted, result.behavior.entropy, result.behavior.margin, result.passes, result.tokens, result.logits[0], result.logits[1] },
        );
        try writeOut(io, line);
        return;
    }

    if (std.mem.eql(u8, cmd, "microscope")) {
        const path = try require(args, 2, io, "usage: wspz microscope FILE INPUT --out OUT\n");
        const input_text = try require(args, 3, io, "usage: wspz microscope FILE INPUT --out OUT\n");
        const out_path = flagValue(args, "--out") orelse {
            try writeErr(io, "--out required\n");
            std.process.exit(2);
        };
        const template_path = flagValue(args, "--template") orelse "tools/wsp/templates/microscope.html";
        const title = flagValue(args, "--title") orelse "WSP Microscope (Zig)";
        const top_k = if (flagValue(args, "--top-k")) |v| try std.fmt.parseInt(usize, v, 10) else 5;
        const max_passes = if (flagValue(args, "--max-passes")) |v| try std.fmt.parseInt(usize, v, 10) else null;

        const input = try parseVector(allocator, input_text);
        var bundle = try loadAny(io, allocator, path);
        defer bundle.deinit();
        const fp = try bundle.fingerprintHex(allocator);
        const result = try probe_mod.probe(allocator, &bundle, input, .relu, top_k, null, max_passes);

        var payload = std.ArrayList(u8).empty;
        defer payload.deinit(allocator);
        try appendFmt(allocator, &payload, "{{\"tool\":\"wsp-microscope\",\"version\":\"0.1.0\",\"meta\":{{\"title\":\"{s}\",\"view_count\":1,\"captures\":[\"behavior\",\"logits\"]}},\"model\":{{\"adapter\":\"numpy-mlp\",\"fingerprint\":\"{s}\",\"source\":\"{s}\",\"architecture\":{{\"type\":\"mlp\",\"layer_count\":2}}}},\"budget\":{{\"top_k\":{d},\"views\":1,\"captures\":[\"behavior\",\"logits\"]}},\"views\":[{{\"id\":\"view-0\",\"label\":\"input 1\",\"input\":{{\"kind\":\"vector\",\"values\":[", .{ title, fp, path, top_k });
        for (input, 0..) |v, i| {
            if (i > 0) try payload.append(allocator, ',');
            try appendFmt(allocator, &payload, "{d}", .{v});
        }
        try payload.appendSlice(allocator, "]},\"result\":{\"model_fingerprint\":\"");
        try payload.appendSlice(allocator, fp);
        try appendFmt(allocator, &payload, "\",\"architecture\":{{\"type\":\"mlp\"}},\"behavior\":{{\"predicted\":{d},\"predicted_label\":\"{d}\",\"entropy\":{d},\"margin\":{d},\"top_k\":[", .{ result.behavior.predicted, result.behavior.predicted, result.behavior.entropy, result.behavior.margin });
        for (result.behavior.top_k, 0..) |item, i| {
            if (i > 0) try payload.append(allocator, ',');
            try appendFmt(allocator, &payload, "{{\"index\":{d},\"label\":\"{s}\",\"logit\":{d},\"probability\":{d}}}", .{ item.index, item.label, item.logit, item.probability });
        }
        try appendFmt(allocator, &payload, "]}},\"logits\":[", .{});
        for (result.logits, 0..) |v, i| {
            if (i > 0) try payload.append(allocator, ',');
            try appendFmt(allocator, &payload, "{d}", .{v});
        }
        try payload.appendSlice(allocator, "],\"budget_used\":");
        try appendFmt(allocator, &payload, "{{\"passes\":{d},\"tokens\":{d}}}", .{ result.passes, result.tokens });
        try payload.appendSlice(allocator, "}}],\"verification\":{\"status\":\"not_run\"}}");

        var embedded = std.ArrayList(u8).empty;
        defer embedded.deinit(allocator);
        for (payload.items) |ch| {
            if (ch == '<') {
                try embedded.appendSlice(allocator, "\\u003c");
            } else {
                try embedded.append(allocator, ch);
            }
        }

        const template = try std.Io.Dir.cwd().readFileAlloc(io, template_path, allocator, .limited(8 * 1024 * 1024));
        var page = std.ArrayList(u8).empty;
        defer page.deinit(allocator);
        var pos: usize = 0;
        while (pos < template.len) {
            if (std.mem.startsWith(u8, template[pos..], "__WSP_TITLE__")) {
                try page.appendSlice(allocator, title);
                pos += "__WSP_TITLE__".len;
            } else if (std.mem.startsWith(u8, template[pos..], "__WSP_DATA__")) {
                try page.appendSlice(allocator, embedded.items);
                pos += "__WSP_DATA__".len;
            } else {
                try page.append(allocator, template[pos]);
                pos += 1;
            }
        }
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = out_path, .data = page.items });
        const line = try std.fmt.allocPrint(allocator, "wrote {s}\n", .{out_path});
        try writeOut(io, line);
        return;
    }

    if (std.mem.eql(u8, cmd, "jspace")) {
        const path = try require(args, 2, io, "usage: wspz jspace FILE INPUT\n");
        const input_text = try require(args, 3, io, "usage: wspz jspace FILE INPUT\n");
        const input = try parseVector(allocator, input_text);
        var bundle = try loadAny(io, allocator, path);
        defer bundle.deinit();
        const j = try probe_mod.jacobian(allocator, &bundle, input, .relu, null);
        const direction = try probe_mod.topSensitivityDirection(allocator, j.matrix, j.rows, j.cols, 64);
        const line = try std.fmt.allocPrint(
            allocator,
            "jspace shape=[{d},{d}] singular={d:.6} passes={d}\n",
            .{ j.rows, j.cols, direction.singular_value, j.passes },
        );
        try writeOut(io, line);
        return;
    }

    if (std.mem.eql(u8, cmd, "edit")) {
        const path = try require(args, 2, io, "usage: wspz edit FILE --op OP --tensor NAME --out OUT\n");
        const op = flagValue(args, "--op") orelse {
            try writeErr(io, "--op required\n");
            std.process.exit(2);
        };
        const tensor_name = flagValue(args, "--tensor") orelse {
            try writeErr(io, "--tensor required\n");
            std.process.exit(2);
        };
        const out_path = flagValue(args, "--out") orelse {
            try writeErr(io, "--out required\n");
            std.process.exit(2);
        };
        var bundle = try loadAny(io, allocator, path);
        defer bundle.deinit();
        const tensor = bundle.get(tensor_name) orelse {
            try writeErr(io, "tensor not found\n");
            std.process.exit(2);
        };
        if (std.mem.eql(u8, op, "scale")) {
            const factor = try std.fmt.parseFloat(f32, flagValue(args, "--factor") orelse "1");
            for (tensor.values) |*v| v.* *= factor;
        } else if (std.mem.eql(u8, op, "prune")) {
            const fraction = try std.fmt.parseFloat(f32, flagValue(args, "--fraction") orelse "0.1");
            const count: usize = @intFromFloat(@as(f32, @floatFromInt(tensor.numel())) * fraction);
            var order = try allocator.alloc(usize, tensor.numel());
            for (order, 0..) |*v, i| v.* = i;
            std.mem.sort(usize, order, tensor.values, struct {
                fn lt(ctx: []const f32, a: usize, b: usize) bool {
                    return @abs(ctx[a]) < @abs(ctx[b]);
                }
            }.lt);
            for (order[0..@min(count, order.len)]) |i| tensor.values[i] = 0;
        } else if (std.mem.eql(u8, op, "rank1")) {
            if (tensor.shape.len != 2) return error.NotAMatrix;
            const u = try parseVectorF64(allocator, flagValue(args, "--u") orelse return error.MissingU);
            const v = try parseVectorF64(allocator, flagValue(args, "--v") orelse return error.MissingV);
            const strength = try std.fmt.parseFloat(f64, flagValue(args, "--strength") orelse "1");
            if (u.len != tensor.shape[0] or v.len != tensor.shape[1]) return error.ShapeMismatch;
            for (0..tensor.shape[0]) |r| {
                for (0..tensor.shape[1]) |c| {
                    const idx = r * tensor.shape[1] + c;
                    const value: f64 = @floatCast(tensor.values[idx]);
                    tensor.values[idx] = @floatCast(value + strength * u[r] * v[c]);
                }
            }
        } else if (std.mem.eql(u8, op, "project_out")) {
            if (tensor.shape.len != 2) return error.NotAMatrix;
            const d = try parseVectorF64(allocator, flagValue(args, "--direction") orelse return error.MissingDirection);
            const axis = flagValue(args, "--axis") orelse "output";
            const rows = tensor.shape[0];
            const cols = tensor.shape[1];
            const original = try allocator.alloc(f64, tensor.values.len);
            for (tensor.values, 0..) |v, i| original[i] = v;
            if (std.mem.eql(u8, axis, "output")) {
                if (d.len != rows) return error.ShapeMismatch;
                var norm: f64 = 0;
                for (d) |x| norm += x * x;
                norm = @sqrt(norm);
                for (d) |*x| x.* /= norm;
                for (0..rows) |r| {
                    for (0..cols) |c| {
                        var dot: f64 = 0;
                        for (0..rows) |k| dot += d[k] * original[k * cols + c];
                        tensor.values[r * cols + c] = @floatCast(original[r * cols + c] - d[r] * dot);
                    }
                }
            } else {
                if (d.len != cols) return error.ShapeMismatch;
                var norm: f64 = 0;
                for (d) |x| norm += x * x;
                norm = @sqrt(norm);
                for (d) |*x| x.* /= norm;
                for (0..rows) |r| {
                    var dot: f64 = 0;
                    for (0..cols) |k| dot += original[r * cols + k] * d[k];
                    for (0..cols) |c| tensor.values[r * cols + c] = @floatCast(original[r * cols + c] - dot * d[c]);
                }
            }
        } else {
            try writeErr(io, "unsupported op\n");
            std.process.exit(2);
        }
        const fp_out = try bundle.fingerprintHex(allocator);
        if (std.mem.endsWith(u8, out_path, ".gguf")) {
            var tensors = try allocator.alloc(gguf.WriteTensor, bundle.tensors.items.len);
            for (bundle.tensors.items, 0..) |t, i| {
                tensors[i] = .{ .name = t.name, .shape = t.shape, .values = t.values };
            }
            try gguf.writeBundle(allocator, tensors, out_path, io);
            const manifest_path = try std.fmt.allocPrint(allocator, "{s}.manifest.json", .{out_path});
            const manifest = try std.fmt.allocPrint(
                allocator,
                "{{\"tool\":\"wspz\",\"operator\":\"{s}\",\"tensor\":\"{s}\",\"result\":{{\"fingerprint\":\"{s}\"}},\"verification\":{{\"status\":\"not_run\"}}}}\n",
                .{ op, tensor_name, fp_out },
            );
            try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = manifest_path, .data = manifest });
            const line = try std.fmt.allocPrint(allocator, "wrote {s} {s}\n", .{ out_path, manifest_path });
            try writeOut(io, line);
        } else {
            try wsp.writeBundle(io, allocator, &bundle, out_path);
            const line = try std.fmt.allocPrint(allocator, "wrote {s}\n", .{out_path});
            try writeOut(io, line);
        }
        return;
    }

    const msg = try std.fmt.allocPrint(allocator, "wspz: unknown command {s}\n", .{cmd});
    try writeErr(io, msg);
    std.process.exit(2);
}
