//! Path allowlist shared by the MCP server and the HTTP server.
//!
//! Paths are lexically resolved against the current directory and must fall
//! inside one of the configured roots. Symlink resolution is intentionally not
//! performed: callers should pass real directories as roots.

const std = @import("std");

/// `std.fs.path.resolve` was renamed to `resolveAlloc` in Zig 0.17.
fn resolvePath(allocator: std.mem.Allocator, paths: []const []const u8) ![]u8 {
    if (@hasDecl(std.fs.path, "resolveAlloc")) {
        return std.fs.path.resolveAlloc(allocator, paths);
    } else {
        return std.fs.path.resolve(allocator, paths);
    }
}

pub fn check(
    allocator: std.mem.Allocator,
    io: std.Io,
    roots: []const []const u8,
    path: []const u8,
) ![]const u8 {
    const cwd = try std.process.currentPathAlloc(io, allocator);
    defer allocator.free(cwd);
    const resolved = try resolvePath(allocator, &.{ cwd, path });
    defer allocator.free(resolved);
    if (roots.len == 0) return path;
    for (roots) |root| {
        if (std.mem.eql(u8, resolved, root)) return path;
        if (std.mem.startsWith(u8, resolved, root) and
            resolved.len > root.len and resolved[root.len] == std.fs.path.sep)
        {
            return path;
        }
    }
    return error.PathNotAllowed;
}

pub fn resolveRoots(allocator: std.mem.Allocator, roots: []const []const u8) ![][]const u8 {
    const resolved = try allocator.alloc([]const u8, roots.len);
    for (roots, 0..) |root, i| resolved[i] = try resolvePath(allocator, &.{root});
    return resolved;
}
