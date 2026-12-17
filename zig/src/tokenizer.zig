//! GGUF tokenizer adapter: builds a byte-level BPE tokenizer from the
//! vocabulary and merges embedded in a GGUF bundle.
//!
//! The BPE engine and Unicode pre-tokenization are ported from zig-ai
//! (MIT). See zig/NOTICE.md.

const std = @import("std");
const wsp = @import("wsp.zig");
const bpe = @import("tokenizer/bpe.zig");

pub const Tokenizer = bpe.BPETokenizer;

/// Build a tokenizer from a loaded bundle. Requires GGUF tokenizer metadata.
pub fn fromBundle(allocator: std.mem.Allocator, bundle: *wsp.Bundle) !Tokenizer {
    const tokens = bundle.tokenizer_tokens orelse return error.NoTokenizerMetadata;
    const merges = bundle.tokenizer_merges orelse return error.NoTokenizerMetadata;

    var tokenizer = Tokenizer.init(allocator);
    errdefer tokenizer.deinit();
    // GPT-2 style byte-level BPE pre-tokenization.
    tokenizer.model = "gpt2";
    for (tokens, 0..) |token, id| {
        try tokenizer.addToken(token, @intCast(id));
    }
    for (merges, 0..) |merge, priority| {
        const space = std.mem.indexOfScalar(u8, merge, ' ') orelse continue;
        try tokenizer.addMerge(merge[0..space], merge[space + 1 ..], @intCast(priority));
    }
    return tokenizer;
}

pub fn encode(
    allocator: std.mem.Allocator,
    bundle: *wsp.Bundle,
    text: []const u8,
) ![]u32 {
    var tokenizer = try fromBundle(allocator, bundle);
    defer tokenizer.deinit();
    return tokenizer.encode(text, .{});
}

pub fn decode(
    allocator: std.mem.Allocator,
    bundle: *wsp.Bundle,
    ids: []const u32,
) ![]u8 {
    var tokenizer = try fromBundle(allocator, bundle);
    defer tokenizer.deinit();
    return tokenizer.decode(ids, allocator);
}

test "tokenizer requires GGUF metadata" {
    const allocator = std.testing.allocator;
    var bundle = wsp.Bundle.init(allocator, "empty");
    defer bundle.deinit();
    try std.testing.expectError(error.NoTokenizerMetadata, fromBundle(allocator, &bundle));
}
