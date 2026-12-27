//! WSP-Bench scripted baseline runner in Zig.
//!
//! A task suite is a JSON document with `tasks` (diff / probe kinds). The
//! runner observes the model with the scripted baseline, checks declared
//! expectations and emits an artifact-complete record. Hidden checks do not
//! reveal their expected/actual values unless `reveal_hidden` is set.

const std = @import("std");
const wsp = @import("wsp.zig");
const transformer = @import("transformer.zig");
const search_mod = @import("search.zig");

pub const VERSION = "0.1.0";

pub const ObsValue = union(enum) {
    number: f64,
    string: []const u8,
    boolean: bool,
    null_value,
    list: []const []const u8,

    pub fn eql(a: ObsValue, b: ObsValue) bool {
        return switch (a) {
            .number => |x| switch (b) {
                .number => |y| x == y,
                else => false,
            },
            .string => |x| switch (b) {
                .string => |y| std.mem.eql(u8, x, y),
                else => false,
            },
            .boolean => |x| switch (b) {
                .boolean => |y| x == y,
                else => false,
            },
            .null_value => b == .null_value,
            .list => |x| switch (b) {
                .list => |y| blk: {
                    if (x.len != y.len) break :blk false;
                    for (x, y) |left, right| {
                        if (!std.mem.eql(u8, left, right)) break :blk false;
                    }
                    break :blk true;
                },
                else => false,
            },
        };
    }
};

pub const Check = struct {
    name: []const u8,
    expected: ObsValue,
    hidden: bool,
};

pub const Task = struct {
    id: []const u8,
    kind: []const u8,
    base: []const u8,
    twin: ?[]const u8 = null,
    input: []const f32 = &.{},
    checks: []Check = &.{},
    top_k: usize = 5,
    max_passes: ?usize = null,
    hidden: bool = false,
    description: []const u8 = "",
    // Search-task parameters (kind == "search").
    goal: []const u8 = "margin",
    tensor: []const u8 = "",
    axis: []const u8 = "input",
    candidates: usize = 3,
    dim: usize = 64,
};

pub const CheckResult = struct {
    name: []const u8,
    passed: bool,
    hidden: bool,
    expected: ?ObsValue,
    actual: ?ObsValue,
};

pub const Trial = struct {
    id: []const u8,
    kind: []const u8,
    status: []const u8,
    score: f64,
    checks: []CheckResult,
    observations: []Observation,
    error_message: ?[]const u8 = null,
};

pub const Observation = struct {
    name: []const u8,
    value: ObsValue,
};

pub const Report = struct {
    tasks: usize,
    passed: usize,
    failed: usize,
    errors: usize,
    checks: usize,
    checks_passed: usize,
    score: f64,
    trials: []Trial,
};

fn obsGet(entries: []const Observation, name: []const u8) ?ObsValue {
    for (entries) |entry| {
        if (std.mem.eql(u8, entry.name, name)) return entry.value;
    }
    return null;
}

fn parseObs(allocator: std.mem.Allocator, value: std.json.Value) !ObsValue {
    return switch (value) {
        .null => .null_value,
        .bool => |b| .{ .boolean = b },
        .integer => |i| .{ .number = @floatFromInt(i) },
        .float => |f| .{ .number = f },
        .number_string => |text| .{ .number = try std.fmt.parseFloat(f64, text) },
        .string => |text| .{ .string = try allocator.dupe(u8, text) },
        .array => |items| blk: {
            const out = try allocator.alloc([]const u8, items.items.len);
            for (items.items, 0..) |item, i| {
                out[i] = switch (item) {
                    .string => |text| try allocator.dupe(u8, text),
                    else => return error.InvalidCheck,
                };
            }
            break :blk .{ .list = out };
        },
        else => error.InvalidCheck,
    };
}

fn parseTask(allocator: std.mem.Allocator, io: std.Io, root: ?[]const u8, item: std.json.Value) !Task {
    const obj = switch (item) {
        .object => |o| o,
        else => return error.InvalidTask,
    };
    const id_value = obj.get("id") orelse return error.InvalidTask;
    const kind_value = obj.get("kind") orelse return error.InvalidTask;
    const base_value = obj.get("base") orelse return error.InvalidTask;

    const resolve = struct {
        fn go(alloc: std.mem.Allocator, runtime: std.Io, root_dir: ?[]const u8, text: []const u8) ![]const u8 {
            if (root_dir) |dir| {
                const joined = try std.fs.path.join(alloc, &.{ dir, text });
                std.Io.Dir.cwd().access(runtime, joined, .{}) catch return alloc.dupe(u8, text);
                return joined;
            }
            return alloc.dupe(u8, text);
        }
    }.go;

    var input = std.ArrayList(f32).empty;
    if (obj.get("input")) |input_value| {
        switch (input_value) {
            .array => |items| for (items.items) |element| {
                const number: f64 = switch (element) {
                    .integer => |i| @floatFromInt(i),
                    .float => |f| f,
                    else => return error.InvalidTask,
                };
                try input.append(allocator, @floatCast(number));
            },
            else => return error.InvalidTask,
        }
    }

    var checks = std.ArrayList(Check).empty;
    if (obj.get("checks")) |checks_value| {
        const items = switch (checks_value) {
            .array => |arr| arr,
            else => return error.InvalidTask,
        };
        for (items.items) |check| {
            const check_obj = switch (check) {
                .object => |o| o,
                else => return error.InvalidTask,
            };
            const name = switch (check_obj.get("name") orelse return error.InvalidTask) {
                .string => |text| try allocator.dupe(u8, text),
                else => return error.InvalidTask,
            };
            const expected = if (check_obj.get("expected")) |value| try parseObs(allocator, value) else ObsValue.null_value;
            const hidden = if (check_obj.get("hidden")) |value| switch (value) {
                .bool => |b| b,
                else => false,
            } else false;
            try checks.append(allocator, .{ .name = name, .expected = expected, .hidden = hidden });
        }
    }

    var top_k: usize = 5;
    var max_passes: ?usize = null;
    if (obj.get("budget")) |budget_value| {
        if (budget_value == .object) {
            if (budget_value.object.get("top_k")) |value| {
                if (value == .integer) top_k = @intCast(@max(1, value.integer));
            }
            if (budget_value.object.get("max_passes")) |value| {
                if (value == .integer) max_passes = @intCast(@max(0, value.integer));
            }
        }
    }

    var goal: []const u8 = "margin";
    var tensor_name: []const u8 = "";
    var axis: []const u8 = "input";
    var candidates: usize = 3;
    var dim: usize = 64;
    if (obj.get("parameters")) |params_value| {
        if (params_value == .object) {
            const params = params_value.object;
            if (params.get("goal")) |value| {
                if (value == .string) goal = try allocator.dupe(u8, value.string);
            }
            if (params.get("tensor")) |value| {
                if (value == .string) tensor_name = try allocator.dupe(u8, value.string);
            }
            if (params.get("axis")) |value| {
                if (value == .string) axis = try allocator.dupe(u8, value.string);
            }
            if (params.get("candidates")) |value| {
                if (value == .integer and value.integer > 0) candidates = @intCast(value.integer);
            }
            if (params.get("dim")) |value| {
                if (value == .integer and value.integer > 0) dim = @intCast(value.integer);
            }
        }
    }

    return .{
        .id = try allocator.dupe(u8, switch (id_value) {
            .string => |text| text,
            else => return error.InvalidTask,
        }),
        .kind = try allocator.dupe(u8, switch (kind_value) {
            .string => |text| text,
            else => return error.InvalidTask,
        }),
        .base = try resolve(allocator, io, root, switch (base_value) {
            .string => |text| text,
            else => return error.InvalidTask,
        }),
        .twin = if (obj.get("twin")) |twin_value| try resolve(allocator, io, root, switch (twin_value) {
            .string => |text| text,
            else => return error.InvalidTask,
        }) else null,
        .input = try input.toOwnedSlice(allocator),
        .checks = try checks.toOwnedSlice(allocator),
        .top_k = top_k,
        .max_passes = max_passes,
        .hidden = if (obj.get("hidden")) |value| (value == .bool and value.bool) else false,
        .description = if (obj.get("description")) |value| switch (value) {
            .string => |text| try allocator.dupe(u8, text),
            else => "",
        } else "",
        .goal = goal,
        .tensor = tensor_name,
        .axis = axis,
        .candidates = candidates,
        .dim = dim,
    };
}

pub fn parseTasks(
    allocator: std.mem.Allocator,
    io: std.Io,
    raw: std.json.Value,
    root: ?[]const u8,
) ![]Task {
    const items = switch (raw) {
        .object => |obj| blk: {
            const tasks = obj.get("tasks") orelse return error.InvalidSuite;
            break :blk switch (tasks) {
                .array => |arr| arr,
                else => return error.InvalidSuite,
            };
        },
        .array => |arr| arr,
        else => return error.InvalidSuite,
    };
    if (items.items.len == 0) return error.InvalidSuite;
    var tasks = std.ArrayList(Task).empty;
    for (items.items) |item| {
        try tasks.append(allocator, try parseTask(allocator, io, root, item));
    }
    return tasks.toOwnedSlice(allocator);
}

const ChangedTensor = struct { name: []const u8, changed: usize, delta: f64 };

fn lessChanged(_: void, a: ChangedTensor, b: ChangedTensor) bool {
    return a.delta > b.delta;
}

fn observe(
    allocator: std.mem.Allocator,
    io: std.Io,
    task: Task,
) ![]Observation {
    var observations = std.ArrayList(Observation).empty;
    var bundle = try wsp.loadAny(io, allocator, task.base);
    defer bundle.deinit();
    const base_fp = try bundle.fingerprintHex(allocator);
    try observations.append(allocator, .{ .name = "base_fingerprint", .value = .{ .string = base_fp } });
    try observations.append(allocator, .{ .name = "base_parameters", .value = .{ .number = @floatFromInt(bundle.totalParameters()) } });

    if (std.mem.eql(u8, task.kind, "diff")) {
        const twin_path = task.twin orelse return error.MissingTwin;
        var twin = try wsp.loadBundle(io, allocator, twin_path);
        defer twin.deinit();
        try observations.append(allocator, .{ .name = "twin_fingerprint", .value = .{ .string = try twin.fingerprintHex(allocator) } });

        var changed_list = std.ArrayList(ChangedTensor).empty;
        var total_changed: usize = 0;
        for (bundle.tensors.items) |*tensor| {
            const other = twin.get(tensor.name) orelse continue;
            if (other.numel() != tensor.numel()) continue;
            var changed: usize = 0;
            var delta_sq: f64 = 0;
            for (tensor.values, other.values) |a, b| {
                const diff = @as(f64, a) - @as(f64, b);
                if (diff != 0) changed += 1;
                delta_sq += diff * diff;
            }
            total_changed += changed;
            if (changed > 0) {
                try changed_list.append(allocator, .{ .name = tensor.name, .changed = changed, .delta = @sqrt(delta_sq) });
            }
        }
        std.mem.sort(ChangedTensor, changed_list.items, {}, lessChanged);
        const names = try allocator.alloc([]const u8, changed_list.items.len);
        for (changed_list.items, 0..) |entry, i| names[i] = try allocator.dupe(u8, entry.name);

        try observations.append(allocator, .{ .name = "changed_params", .value = .{ .number = @floatFromInt(total_changed) } });
        try observations.append(allocator, .{ .name = "changed_tensors", .value = .{ .list = names } });
        try observations.append(allocator, .{
            .name = "changed_tensor",
            .value = if (changed_list.items.len > 0)
                ObsValue{ .string = try allocator.dupe(u8, changed_list.items[0].name) }
            else
                ObsValue.null_value,
        });
    } else if (std.mem.eql(u8, task.kind, "probe")) {
        const result = try transformer.run(allocator, &bundle, task.input, task.top_k, task.max_passes, .{});
        try observations.append(allocator, .{ .name = "predicted", .value = .{ .number = @floatFromInt(result.behavior.predicted) } });
        try observations.append(allocator, .{ .name = "predicted_label", .value = .{ .string = result.behavior.predicted_label } });
        try observations.append(allocator, .{ .name = "entropy", .value = .{ .number = result.behavior.entropy } });
        try observations.append(allocator, .{ .name = "margin", .value = .{ .number = result.behavior.margin } });
        try observations.append(allocator, .{ .name = "output_dim", .value = .{ .number = @floatFromInt(result.logits.len) } });
        try observations.append(allocator, .{ .name = "passes_used", .value = .{ .number = @floatFromInt(result.passes) } });
        try observations.append(allocator, .{ .name = "tokens_used", .value = .{ .number = @floatFromInt(result.tokens) } });
    } else if (std.mem.eql(u8, task.kind, "search")) {
        if (task.input.len == 0) return error.MissingInput;
        const goal = search_mod.parseGoal(task.goal) catch return error.InvalidGoal;
        const axis = search_mod.parseAxis(task.axis) catch return error.InvalidAxis;
        const result = try search_mod.run(allocator, &bundle, .{
            .input = task.input,
            .tensor = task.tensor,
            .axis = axis,
            .candidates = task.candidates,
            .goal = goal,
            .top_k = task.top_k,
            .dim = task.dim,
            .max_passes = task.max_passes,
        });
        const best = result.candidates[result.best_index];
        try observations.append(allocator, .{ .name = "goal", .value = .{ .string = search_mod.goalName(goal) } });
        try observations.append(allocator, .{ .name = "candidates", .value = .{ .number = @floatFromInt(result.candidates.len) } });
        try observations.append(allocator, .{ .name = "passes_used", .value = .{ .number = @floatFromInt(result.passes_used) } });
        try observations.append(allocator, .{ .name = "base_margin", .value = .{ .number = result.base.margin } });
        try observations.append(allocator, .{ .name = "base_entropy", .value = .{ .number = result.base.entropy } });
        try observations.append(allocator, .{ .name = "base_predicted", .value = .{ .number = @floatFromInt(result.base.predicted) } });
        try observations.append(allocator, .{ .name = "best_rank", .value = .{ .number = @floatFromInt(best.rank) } });
        try observations.append(allocator, .{ .name = "best_singular_value", .value = .{ .number = best.singular_value } });
        try observations.append(allocator, .{ .name = "best_margin", .value = .{ .number = best.margin } });
        try observations.append(allocator, .{ .name = "best_entropy", .value = .{ .number = best.entropy } });
        try observations.append(allocator, .{ .name = "best_predicted", .value = .{ .number = @floatFromInt(best.predicted) } });
        try observations.append(allocator, .{ .name = "best_improvement", .value = .{ .number = best.improvement } });
        try observations.append(allocator, .{ .name = "best_changed_params", .value = .{ .number = @floatFromInt(best.changed_params) } });
        try observations.append(allocator, .{ .name = "best_fingerprint", .value = .{ .string = result.best_fingerprint } });
        try observations.append(allocator, .{ .name = "improved", .value = .{ .boolean = best.improvement > 0 } });
    } else {
        return error.UnsupportedTaskKind;
    }
    return observations.toOwnedSlice(allocator);
}

pub fn runTask(
    allocator: std.mem.Allocator,
    io: std.Io,
    task: Task,
    reveal_hidden: bool,
) !Trial {
    var checks = std.ArrayList(CheckResult).empty;
    var observations: []Observation = &.{};
    var status: []const u8 = "pass";
    var error_message: ?[]const u8 = null;
    observations = observe(allocator, io, task) catch |err| blk: {
        status = "error";
        error_message = @errorName(err);
        break :blk &.{};
    };

    var passed: usize = 0;
    for (task.checks) |check| {
        const actual = if (observations.len > 0) obsGet(observations, check.name) else null;
        const ok = if (actual) |value| value.eql(check.expected) else false;
        if (ok) passed += 1;
        const hidden = check.hidden or task.hidden;
        try checks.append(allocator, .{
            .name = check.name,
            .passed = ok,
            .hidden = hidden,
            .expected = if (!hidden or reveal_hidden) check.expected else null,
            .actual = if (!hidden or reveal_hidden) actual else null,
        });
    }
    if (!std.mem.eql(u8, status, "error") and passed != task.checks.len) status = "fail";
    const total = task.checks.len;
    return .{
        .id = task.id,
        .kind = task.kind,
        .status = status,
        .score = if (total > 0) @as(f64, @floatFromInt(passed)) / @as(f64, @floatFromInt(total)) else 0,
        .checks = try checks.toOwnedSlice(allocator),
        .observations = observations,
        .error_message = error_message,
    };
}

pub fn runSuite(
    allocator: std.mem.Allocator,
    io: std.Io,
    tasks: []const Task,
    reveal_hidden: bool,
) !Report {
    var trials = std.ArrayList(Trial).empty;
    var passed: usize = 0;
    var failed: usize = 0;
    var errors: usize = 0;
    var checks: usize = 0;
    var checks_passed: usize = 0;
    for (tasks) |task| {
        const trial = try runTask(allocator, io, task, reveal_hidden);
        if (std.mem.eql(u8, trial.status, "pass")) passed += 1 else if (std.mem.eql(u8, trial.status, "fail")) failed += 1 else errors += 1;
        checks += trial.checks.len;
        for (trial.checks) |check| {
            if (check.passed) checks_passed += 1;
        }
        try trials.append(allocator, trial);
    }
    return .{
        .tasks = tasks.len,
        .passed = passed,
        .failed = failed,
        .errors = errors,
        .checks = checks,
        .checks_passed = checks_passed,
        .score = if (checks > 0) @as(f64, @floatFromInt(checks_passed)) / @as(f64, @floatFromInt(checks)) else 0,
        .trials = try trials.toOwnedSlice(allocator),
    };
}

// ---------------------------------------------------------------------------
// Output
// ---------------------------------------------------------------------------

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

fn appendObs(allocator: std.mem.Allocator, out: *std.ArrayList(u8), value: ObsValue) !void {
    switch (value) {
        .number => |number| {
            if (number == @floor(number) and @abs(number) < 1e15) {
                const part = try std.fmt.allocPrint(allocator, "{d}", .{@as(i64, @intFromFloat(number))});
                defer allocator.free(part);
                try out.appendSlice(allocator, part);
            } else {
                const part = try std.fmt.allocPrint(allocator, "{d}", .{number});
                defer allocator.free(part);
                try out.appendSlice(allocator, part);
            }
        },
        .string => |text| {
            const escaped = try jsonEscape(allocator, text);
            defer allocator.free(escaped);
            try out.append(allocator, '"');
            try out.appendSlice(allocator, escaped);
            try out.append(allocator, '"');
        },
        .boolean => |flag| try out.appendSlice(allocator, if (flag) "true" else "false"),
        .null_value => try out.appendSlice(allocator, "null"),
        .list => |items| {
            try out.append(allocator, '[');
            for (items, 0..) |item, i| {
                if (i > 0) try out.append(allocator, ',');
                const escaped = try jsonEscape(allocator, item);
                defer allocator.free(escaped);
                try out.append(allocator, '"');
                try out.appendSlice(allocator, escaped);
                try out.append(allocator, '"');
            }
            try out.append(allocator, ']');
        },
    }
}

pub fn renderJson(allocator: std.mem.Allocator, report: Report) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "{\"tool\":\"wsp-bench\",\"engine\":\"zig\",\"version\":\"");
    try out.appendSlice(allocator, VERSION);
    try out.appendSlice(allocator, "\",\"summary\":{");
    const summary = try std.fmt.allocPrint(
        allocator,
        "\"tasks\":{d},\"passed\":{d},\"failed\":{d},\"errors\":{d},\"checks\":{d},\"checks_passed\":{d},\"score\":{d}",
        .{ report.tasks, report.passed, report.failed, report.errors, report.checks, report.checks_passed, report.score },
    );
    defer allocator.free(summary);
    try out.appendSlice(allocator, summary);
    try out.appendSlice(allocator, "},\"trials\":[");
    for (report.trials, 0..) |trial, t| {
        if (t > 0) try out.append(allocator, ',');
        const head = try std.fmt.allocPrint(
            allocator,
            "{{\"task_id\":\"{s}\",\"kind\":\"{s}\",\"status\":\"{s}\",\"score\":{d},\"checks\":[",
            .{ trial.id, trial.kind, trial.status, trial.score },
        );
        defer allocator.free(head);
        try out.appendSlice(allocator, head);
        for (trial.checks, 0..) |check, c| {
            if (c > 0) try out.append(allocator, ',');
            const name = try jsonEscape(allocator, check.name);
            defer allocator.free(name);
            const check_head = try std.fmt.allocPrint(
                allocator,
                "{{\"name\":\"{s}\",\"passed\":{s},\"hidden\":{s}",
                .{ name, if (check.passed) "true" else "false", if (check.hidden) "true" else "false" },
            );
            defer allocator.free(check_head);
            try out.appendSlice(allocator, check_head);
            if (check.expected) |expected| {
                try out.appendSlice(allocator, ",\"expected\":");
                try appendObs(allocator, &out, expected);
            }
            if (check.actual) |actual| {
                try out.appendSlice(allocator, ",\"actual\":");
                try appendObs(allocator, &out, actual);
            }
            try out.append(allocator, '}');
        }
        try out.appendSlice(allocator, "],\"observations\":{");
        for (trial.observations, 0..) |entry, k| {
            if (k > 0) try out.append(allocator, ',');
            const name = try jsonEscape(allocator, entry.name);
            defer allocator.free(name);
            try out.append(allocator, '"');
            try out.appendSlice(allocator, name);
            try out.appendSlice(allocator, "\":");
            try appendObs(allocator, &out, entry.value);
        }
        try out.append(allocator, '}');
        if (trial.error_message) |message| {
            const escaped = try jsonEscape(allocator, message);
            defer allocator.free(escaped);
            const part = try std.fmt.allocPrint(allocator, ",\"error\":\"{s}\"", .{escaped});
            defer allocator.free(part);
            try out.appendSlice(allocator, part);
        }
        try out.append(allocator, '}');
    }
    try out.appendSlice(allocator, "]}");
    return out.toOwnedSlice(allocator);
}

pub fn renderText(allocator: std.mem.Allocator, report: Report) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    const head = try std.fmt.allocPrint(
        allocator,
        "bench: {d}/{d} tasks passed\nscore {d:.0}% ({d}/{d} checks)\n",
        .{ report.passed, report.tasks, report.score * 100.0, report.checks_passed, report.checks },
    );
    defer allocator.free(head);
    try out.appendSlice(allocator, head);
    for (report.trials) |trial| {
        const mark = if (std.mem.eql(u8, trial.status, "pass")) "PASS" else if (std.mem.eql(u8, trial.status, "fail")) "FAIL" else "ERROR";
        const line = try std.fmt.allocPrint(allocator, "  [{s}] {s}\n", .{ mark, trial.id });
        defer allocator.free(line);
        try out.appendSlice(allocator, line);
        for (trial.checks) |check| {
            if (!check.passed) {
                const detail = try std.fmt.allocPrint(allocator, "      - {s}{s}\n", .{ check.name, if (check.hidden) " (hidden)" else "" });
                defer allocator.free(detail);
                try out.appendSlice(allocator, detail);
            }
        }
    }
    return out.toOwnedSlice(allocator);
}

// ---------------------------------------------------------------------------
// Built-in suite (mirrors tools/wsp/bench.py)
// ---------------------------------------------------------------------------

fn exists(io: std.Io, path: []const u8) bool {
    std.Io.Dir.cwd().access(io, path, .{}) catch return false;
    return true;
}

fn resolveExample(allocator: std.mem.Allocator, io: std.Io, relative: []const u8) ![]const u8 {
    const from_tools = try std.fmt.allocPrint(allocator, "examples/{s}", .{relative});
    if (exists(io, from_tools)) return from_tools;
    const from_root = try std.fmt.allocPrint(allocator, "tools/examples/{s}", .{relative});
    if (exists(io, from_root)) return from_root;
    return from_tools;
}

pub fn builtinTasks(allocator: std.mem.Allocator, io: std.Io) ![]Task {
    const base = try resolveExample(allocator, io, "tiny_mlp.json");
    const twin = try resolveExample(allocator, io, "tiny_mlp_edited.json");
    var tasks = std.ArrayList(Task).empty;
    try tasks.append(allocator, .{
        .id = "read-changed-tensor",
        .kind = "diff",
        .base = base,
        .twin = twin,
        .checks = try allocator.dupe(Check, &[_]Check{.{ .name = "changed_tensor", .expected = .{ .string = "layer1.weight" }, .hidden = false }}),
        .description = "Locate the tensor changed by the contrafactual twin.",
    });
    try tasks.append(allocator, .{
        .id = "read-changed-count",
        .kind = "diff",
        .base = base,
        .twin = twin,
        .checks = try allocator.dupe(Check, &[_]Check{.{ .name = "changed_params", .expected = .{ .number = 3 }, .hidden = false }}),
        .description = "Measure how many parameters changed.",
    });
    try tasks.append(allocator, .{
        .id = "probe-base-behavior",
        .kind = "probe",
        .base = base,
        .input = try allocator.dupe(f32, &[_]f32{ 1.0, 0.0, -1.0 }),
        .top_k = 2,
        .max_passes = 1,
        .checks = try allocator.dupe(Check, &[_]Check{
            .{ .name = "predicted_label", .expected = .{ .string = "0" }, .hidden = false },
            .{ .name = "output_dim", .expected = .{ .number = 2 }, .hidden = false },
            .{ .name = "passes_used", .expected = .{ .number = 1 }, .hidden = false },
        }),
        .description = "Run a bounded forward pass over the base model.",
    });
    try tasks.append(allocator, .{
        .id = "probe-twin-behavior",
        .kind = "probe",
        .base = twin,
        .input = try allocator.dupe(f32, &[_]f32{ 1.0, 0.0, -1.0 }),
        .top_k = 2,
        .max_passes = 1,
        .checks = try allocator.dupe(Check, &[_]Check{
            .{ .name = "output_dim", .expected = .{ .number = 2 }, .hidden = false },
            .{ .name = "passes_used", .expected = .{ .number = 1 }, .hidden = false },
        }),
        .description = "Run a bounded forward pass over the edited twin.",
    });
    return tasks.toOwnedSlice(allocator);
}

test "parse a task suite" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const raw =
        \\{"tasks":[{"id":"t1","kind":"probe","base":"model.json","input":[1,2],
        \\"budget":{"top_k":3,"max_passes":2},
        \\"checks":[{"name":"output_dim","expected":2},{"name":"hidden_one","expected":"x","hidden":true}]}]}
    ;
    var parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
    defer parsed.deinit();
    const tasks = try parseTasks(a, std.testing.io, parsed.value, null);
    try std.testing.expectEqual(@as(usize, 1), tasks.len);
    try std.testing.expectEqualStrings("t1", tasks[0].id);
    try std.testing.expectEqual(@as(usize, 3), tasks[0].top_k);
    try std.testing.expectEqual(@as(?usize, 2), tasks[0].max_passes);
    try std.testing.expectEqual(@as(usize, 2), tasks[0].checks.len);
    try std.testing.expect(tasks[0].checks[1].hidden);
}

test "parse a search task suite" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const raw =
        \\{"tasks":[{"id":"s1","kind":"search","base":"model.json","input":[1,0,-1],
        \\"budget":{"top_k":2,"max_passes":9},
        \\"parameters":{"goal":"entropy","tensor":"layer1.weight","axis":"input","candidates":2,"dim":4},
        \\"checks":[{"name":"improved","expected":true}]}]}
    ;
    var parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
    defer parsed.deinit();
    const tasks = try parseTasks(a, std.testing.io, parsed.value, null);
    try std.testing.expectEqual(@as(usize, 1), tasks.len);
    try std.testing.expectEqualStrings("search", tasks[0].kind);
    try std.testing.expectEqualStrings("entropy", tasks[0].goal);
    try std.testing.expectEqualStrings("layer1.weight", tasks[0].tensor);
    try std.testing.expectEqualStrings("input", tasks[0].axis);
    try std.testing.expectEqual(@as(usize, 2), tasks[0].candidates);
    try std.testing.expectEqual(@as(usize, 4), tasks[0].dim);
    try std.testing.expectEqual(@as(?usize, 9), tasks[0].max_passes);
    try std.testing.expectEqual(@as(usize, 2), tasks[0].top_k);
}
