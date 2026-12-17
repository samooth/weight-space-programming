//! Transformer forward pass for WSP-native tensor bundles.
//!
//! Internal tensor naming (a small IR that adapters can map GGUF/HF names to):
//!
//!   tok_emb.weight            (vocab, d)
//!   pos_emb.weight            (ctx, d)          optional, learned positions
//!   blocks.N.ln1.weight/bias  (d)
//!   blocks.N.attn.qkv.weight  (q_dim + 2*kv_dim, d)   bias optional
//!   blocks.N.attn.out.weight  (d, q_dim)              bias optional
//!   blocks.N.ln2.weight/bias  (d)
//!   blocks.N.mlp.fc.weight    (ff, d)                 bias optional
//!   blocks.N.mlp.proj.weight  (d, ff)                 bias optional
//!   ln_f.weight/bias          (d)
//!   head.weight               (vocab, d)
//!
//! LayerNorm + GELU (erf) + causal multi-head attention, with support for
//! grouped-query attention when qkv rows exceed q_dim + 2*kv_dim.

const std = @import("std");
const wsp = @import("wsp.zig");
const probe = @import("probe.zig");
const hooks_mod = @import("hooks.zig");

pub const Config = struct {
    n_layer: usize,
    n_head: usize,
    n_head_kv: usize,
    n_embd: usize,
    n_ctx: usize,
    vocab: usize,
    n_ff: usize,
    rope_theta: f32 = 10000.0,
    rms_eps: f32 = 1e-6,
};

pub fn isTransformer(bundle: *wsp.Bundle) bool {
    if (pick(bundle, "tok_emb.weight", "token_embd.weight") == null) return false;
    return pick(bundle, "blocks.0.attn.qkv.weight", "blk.0.attn_q.weight") != null;
}

/// Look up an IR tensor name, falling back to its GGUF (llama.cpp) name.
fn pick(bundle: *wsp.Bundle, ir: []const u8, gguf_name: []const u8) ?*wsp.Tensor {
    return bundle.get(ir) orelse bundle.get(gguf_name);
}

pub fn inferConfig(allocator: std.mem.Allocator, bundle: *wsp.Bundle) !Config {
    const tok = pick(bundle, "tok_emb.weight", "token_embd.weight") orelse return error.NotTransformer;
    if (tok.shape.len != 2) return error.NotTransformer;
    const vocab = tok.shape[0];
    const d = tok.shape[1];

    var n_layer: usize = 0;
    while (true) : (n_layer += 1) {
        const fused = try std.fmt.allocPrint(allocator, "blocks.{d}.attn.qkv.weight", .{n_layer});
        defer allocator.free(fused);
        const split = try std.fmt.allocPrint(allocator, "blk.{d}.attn_q.weight", .{n_layer});
        defer allocator.free(split);
        if (bundle.get(fused) == null and bundle.get(split) == null) break;
    }
    if (n_layer == 0) return error.NotTransformer;

    const heads = bundle.metaInt("n_head") orelse 1;
    if (heads == 0 or d % heads != 0) return error.InvalidHeadCount;
    const heads_kv = bundle.metaInt("n_head_kv") orelse heads;
    if (heads_kv == 0 or heads % heads_kv != 0) return error.InvalidHeadCount;
    const ctx = bundle.metaInt("n_ctx") orelse 1024;
    const ff = if (pick(bundle, "blocks.0.mlp.fc.weight", "blk.0.ffn_up.weight")) |fc|
        (if (fc.shape.len == 2) fc.shape[0] else 0)
    else if (pick(bundle, "blocks.0.mlp.gate.weight", "blk.0.ffn_gate.weight")) |gate|
        (if (gate.shape.len == 2) gate.shape[0] else 0)
    else
        0;
    const rope_theta: f32 = if (bundle.meta.get("rope_theta")) |value| @floatCast(value) else 10000.0;
    const rms_eps: f32 = if (bundle.meta.get("rms_eps")) |value| @floatCast(value) else 1e-6;
    return .{
        .n_layer = n_layer,
        .n_head = heads,
        .n_head_kv = heads_kv,
        .n_embd = d,
        .n_ctx = ctx,
        .vocab = vocab,
        .n_ff = ff,
        .rope_theta = rope_theta,
        .rms_eps = rms_eps,
    };
}

fn layerNorm(values: []f32, weight: []const f32, bias: ?[]const f32, out: []f32) void {
    const eps: f32 = 1e-5;
    var sum: f32 = 0;
    for (values) |v| sum += v;
    const mean = sum / @as(f32, @floatFromInt(values.len));
    var var_sum: f32 = 0;
    for (values) |v| var_sum += (v - mean) * (v - mean);
    const inv = 1.0 / @sqrt(var_sum / @as(f32, @floatFromInt(values.len)) + eps);
    for (values, 0..) |v, i| {
        var normalized = (v - mean) * inv * weight[i];
        if (bias) |b| normalized += b[i];
        out[i] = normalized;
    }
}

/// Abramowitz-Stegun 7.1.26 approximation of erf (|error| < 1.5e-7).
fn erf(x_in: f32) f32 {
    const x: f64 = x_in;
    const sign: f64 = if (x < 0) -1 else 1;
    const ax = @abs(x);
    const t = 1.0 / (1.0 + 0.3275911 * ax);
    const y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * @exp(-ax * ax);
    return @floatCast(sign * y);
}

fn rmsNorm(values: []f32, weight: []const f32, out: []f32, eps: f32) void {
    var sum_sq: f32 = 0;
    for (values) |v| sum_sq += v * v;
    const inv = 1.0 / @sqrt(sum_sq / @as(f32, @floatFromInt(values.len)) + eps);
    for (values, 0..) |v, i| out[i] = v * inv * weight[i];
}

fn norm(values: []f32, weight: []const f32, bias: ?[]const f32, out: []f32, rms_eps: f32) void {
    if (bias) |b| layerNorm(values, weight, b, out) else rmsNorm(values, weight, out, rms_eps);
}

fn silu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

fn applyRope(vector: []f32, position: usize, head_dim: usize, n_heads: usize, theta: f32) void {
    const half = head_dim / 2;
    for (0..n_heads) |h| {
        const base = h * head_dim;
        for (0..half) |i| {
            const exponent: f64 = @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(head_dim));
            const freq = 1.0 / std.math.pow(f64, @as(f64, theta), exponent);
            const angle = @as(f64, @floatFromInt(position)) * freq;
            const cos: f32 = @floatCast(@cos(angle));
            const sin: f32 = @floatCast(@sin(angle));
            const x0 = vector[base + i];
            const x1 = vector[base + i + half];
            vector[base + i] = x0 * cos - x1 * sin;
            vector[base + i + half] = x0 * sin + x1 * cos;
        }
    }
}

fn gelu(x: f32) f32 {
    return 0.5 * x * (1.0 + erf(x / @sqrt(@as(f32, 2.0))));
}

fn linear(input: []const f32, weight: *wsp.Tensor, bias: ?*wsp.Tensor, out: []f32) void {
    const out_dim = weight.shape[0];
    const in_dim = weight.shape[1];
    for (0..out_dim) |o| {
        var sum: f32 = 0;
        const base = o * in_dim;
        for (0..in_dim) |i| sum += weight.values[base + i] * input[i];
        if (bias) |b| sum += b.values[o];
        out[o] = sum;
    }
}

fn require2D(bundle: *wsp.Bundle, name: []const u8) !*wsp.Tensor {
    const tensor = bundle.get(name) orelse {
        std.debug.print("missing tensor: {s}\n", .{name});
        return error.MissingTensor;
    };
    if (tensor.shape.len != 2) return error.InvalidTensorShape;
    return tensor;
}

fn requireAlias(
    bundle: *wsp.Bundle,
    ir: []const u8,
    comptime pattern: []const u8,
    layer: usize,
    allocator: std.mem.Allocator,
) !*wsp.Tensor {
    const alias = try std.fmt.allocPrint(allocator, pattern, .{layer});
    defer allocator.free(alias);
    const tensor = pick(bundle, ir, alias) orelse {
        std.debug.print("missing tensor: {s} / {s}\n", .{ ir, alias });
        return error.MissingTensor;
    };
    if (tensor.shape.len != 2) return error.InvalidTensorShape;
    return tensor;
}

/// Run the transformer and return the logits of the last token.
pub fn forwardLogits(
    allocator: std.mem.Allocator,
    bundle: *wsp.Bundle,
    tokens: []const usize,
    config: Config,
    hooks: hooks_mod.WspHooks,
) ![]f32 {
    if (tokens.len == 0) return error.EmptyInput;
    if (tokens.len > config.n_ctx) return error.ContextLengthExceeded;
    const d = config.n_embd;
    const seq = tokens.len;

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const tok_emb = pick(bundle, "tok_emb.weight", "token_embd.weight") orelse {
        std.debug.print("missing tensor: tok_emb.weight / token_embd.weight\n", .{});
        return error.MissingTensor;
    };
    if (tok_emb.shape[0] < config.vocab or tok_emb.shape[1] != d) return error.InvalidTensorShape;
    const head = pick(bundle, "head.weight", "output.weight") orelse tok_emb;
    if (head.shape.len != 2 or head.shape[1] != d) return error.InvalidTensorShape;

    // (seq, d) hidden states.
    const hidden = try a.alloc(f32, seq * d);
    for (tokens, 0..) |token, pos| {
        if (token >= config.vocab) return error.TokenOutOfRange;
        for (0..d) |i| hidden[pos * d + i] = tok_emb.values[token * d + i];
    }
    const has_pos = pick(bundle, "pos_emb.weight", "position_embd.weight") != null;
    if (pick(bundle, "pos_emb.weight", "position_embd.weight")) |pos_emb| {
        if (pos_emb.shape.len != 2 or pos_emb.shape[1] != d or pos_emb.shape[0] < seq) return error.InvalidTensorShape;
        for (0..seq) |pos| {
            for (0..d) |i| hidden[pos * d + i] += pos_emb.values[pos * d + i];
        }
    }

    const hd = d / config.n_head;
    const q_dim = config.n_head * hd;
    const kv_dim = config.n_head_kv * hd;
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const qkv = try a.alloc(f32, q_dim + 2 * kv_dim);
    const attn_out = try a.alloc(f32, q_dim);
    const concat = try a.alloc(f32, q_dim);
    const normed = try a.alloc(f32, d);
    const mlp_hidden = try a.alloc(f32, config.n_ff);
    const residual = try a.alloc(f32, d);
    const scores = try a.alloc(f32, seq);
    const keys = try a.alloc(f32, seq * kv_dim);
    const values = try a.alloc(f32, seq * kv_dim);
    const attn_map = try a.alloc(f32, config.n_head * seq * seq);

    var layer: usize = 0;
    while (layer < config.n_layer) : (layer += 1) {
        const qkv_name = try std.fmt.allocPrint(a, "blocks.{d}.attn.qkv.weight", .{layer});
        const out_name = try std.fmt.allocPrint(a, "blocks.{d}.attn.out.weight", .{layer});
        const ln1_w_name = try std.fmt.allocPrint(a, "blocks.{d}.ln1.weight", .{layer});
        const ln1_b_name = try std.fmt.allocPrint(a, "blocks.{d}.ln1.bias", .{layer});
        const ln2_w_name = try std.fmt.allocPrint(a, "blocks.{d}.ln2.weight", .{layer});
        const ln2_b_name = try std.fmt.allocPrint(a, "blocks.{d}.ln2.bias", .{layer});
        const fc_name = try std.fmt.allocPrint(a, "blocks.{d}.mlp.fc.weight", .{layer});
        const proj_name = try std.fmt.allocPrint(a, "blocks.{d}.mlp.proj.weight", .{layer});
        const qkv_b_name = try std.fmt.allocPrint(a, "blocks.{d}.attn.qkv.bias", .{layer});
        const out_b_name = try std.fmt.allocPrint(a, "blocks.{d}.attn.out.bias", .{layer});
        const fc_b_name = try std.fmt.allocPrint(a, "blocks.{d}.mlp.fc.bias", .{layer});
        const proj_b_name = try std.fmt.allocPrint(a, "blocks.{d}.mlp.proj.bias", .{layer});

        const q_name = try std.fmt.allocPrint(a, "blk.{d}.attn_q.weight", .{layer});
        const k_name = try std.fmt.allocPrint(a, "blk.{d}.attn_k.weight", .{layer});
        const v_name = try std.fmt.allocPrint(a, "blk.{d}.attn_v.weight", .{layer});
        const qkv_w: ?*wsp.Tensor = bundle.get(qkv_name);
        const q_w: ?*wsp.Tensor = pick(bundle, "", q_name);
        const k_w: ?*wsp.Tensor = pick(bundle, "", k_name);
        const v_w: ?*wsp.Tensor = pick(bundle, "", v_name);
        if (qkv_w == null and (q_w == null or k_w == null or v_w == null)) return error.MissingTensor;

        const out_w = try requireAlias(bundle, out_name, "blk.{d}.attn_output.weight", layer, a);
        const ln1_w = pick(bundle, ln1_w_name, try std.fmt.allocPrint(a, "blk.{d}.attn_norm.weight", .{layer})) orelse return error.MissingTensor;
        const ln2_w = pick(bundle, ln2_w_name, try std.fmt.allocPrint(a, "blk.{d}.ffn_norm.weight", .{layer})) orelse return error.MissingTensor;
        const fc_w = try requireAlias(bundle, fc_name, "blk.{d}.ffn_up.weight", layer, a);
        const gate_name = try std.fmt.allocPrint(a, "blocks.{d}.mlp.gate.weight", .{layer});
        const gate_b_name = try std.fmt.allocPrint(a, "blocks.{d}.mlp.gate.bias", .{layer});
        const gate_w: ?*wsp.Tensor = pick(bundle, gate_name, try std.fmt.allocPrint(a, "blk.{d}.ffn_gate.weight", .{layer}));
        const proj_w = try requireAlias(bundle, proj_name, "blk.{d}.ffn_down.weight", layer, a);
        if (out_w.shape[1] != q_dim or fc_w.shape[1] != d or proj_w.shape[0] != d) return error.InvalidTensorShape;
        if (qkv_w) |w| {
            if (w.shape[1] != d or w.shape[0] < q_dim + 2 * kv_dim) return error.InvalidTensorShape;
        }
        if (q_w) |w| if (w.shape[1] != d or w.shape[0] != q_dim) return error.InvalidTensorShape;
        if (k_w) |w| if (w.shape[1] != d or w.shape[0] != kv_dim) return error.InvalidTensorShape;
        if (v_w) |w| if (w.shape[1] != d or w.shape[0] != kv_dim) return error.InvalidTensorShape;

        @memset(attn_map, 0);
        for (0..seq) |pos| {
            const x = hidden[pos * d ..][0..d];
            norm(x, ln1_w.values, if (bundle.get(ln1_b_name)) |b| b.values else null, normed, config.rms_eps);
            if (qkv_w) |w| {
                linear(normed, w, if (bundle.get(qkv_b_name)) |b| b else null, qkv);
            } else {
                linear(normed, q_w.?, null, qkv[0..q_dim]);
                linear(normed, k_w.?, null, qkv[q_dim .. q_dim + kv_dim]);
                linear(normed, v_w.?, null, qkv[q_dim + kv_dim .. q_dim + 2 * kv_dim]);
            }
            const q = qkv[0..q_dim];
            const k = qkv[q_dim .. q_dim + kv_dim];
            const v = qkv[q_dim + kv_dim .. q_dim + 2 * kv_dim];
            if (!has_pos) {
                applyRope(q, pos, hd, config.n_head, config.rope_theta);
                applyRope(k, pos, hd, config.n_head_kv, config.rope_theta);
            }
            @memcpy(keys[pos * kv_dim ..][0..kv_dim], k);
            @memcpy(values[pos * kv_dim ..][0..kv_dim], v);

            for (0..config.n_head) |h| {
                const qh = q[h * hd ..][0..hd];
                const head_kv = if (config.n_head_kv == config.n_head) h else h / (config.n_head / config.n_head_kv);
                for (0..pos + 1) |key_pos| {
                    const kh = keys[key_pos * kv_dim + head_kv * hd ..][0..hd];
                    var dot: f32 = 0;
                    for (0..hd) |i| dot += qh[i] * kh[i];
                    scores[key_pos] = dot * scale;
                }
                // Softmax over keys 0..pos.
                var max: f32 = -std.math.floatMax(f32);
                for (scores[0 .. pos + 1]) |s| max = @max(max, s);
                var sum: f32 = 0;
                for (scores[0 .. pos + 1]) |*s| {
                    s.* = @exp(s.* - max);
                    sum += s.*;
                }
                for (scores[0 .. pos + 1]) |*s| s.* /= sum;
                for (0..hd) |i| {
                    var acc: f32 = 0;
                    for (0..pos + 1) |key_pos| acc += scores[key_pos] * values[key_pos * kv_dim + head_kv * hd + i];
                    concat[h * hd + i] = acc;
                }
                for (0..pos + 1) |key_pos| attn_map[h * seq * seq + pos * seq + key_pos] = scores[key_pos];
            }
            linear(concat, out_w, if (bundle.get(out_b_name)) |b| b else null, attn_out);
            for (0..d) |i| hidden[pos * d + i] = x[i] + attn_out[i];
        }
        for (0..config.n_head) |h| {
            hooks.attention(.{
                .layer_index = layer,
                .head = h,
                .rows = seq,
                .cols = seq,
                .values = attn_map[h * seq * seq ..][0 .. seq * seq],
            });
        }

        for (0..seq) |pos| {
            const x = hidden[pos * d ..][0..d];
            norm(x, ln2_w.values, if (bundle.get(ln2_b_name)) |b| b.values else null, normed, config.rms_eps);
            if (gate_w) |gate| {
                // SwiGLU: down(silu(gate(x)) * up(x)).
                const gate_buf = try a.alloc(f32, config.n_ff);
                linear(normed, gate, if (bundle.get(gate_b_name)) |b| b else null, gate_buf);
                linear(normed, fc_w, if (bundle.get(fc_b_name)) |b| b else null, mlp_hidden);
                for (mlp_hidden, gate_buf) |*up, g| up.* = silu(g) * up.*;
            } else {
                linear(normed, fc_w, if (bundle.get(fc_b_name)) |b| b else null, mlp_hidden);
                for (mlp_hidden) |*value| value.* = gelu(value.*);
            }
            linear(mlp_hidden, proj_w, if (bundle.get(proj_b_name)) |b| b else null, residual);
            for (0..d) |i| hidden[pos * d + i] = x[i] + residual[i];
        }
        hooks.hidden(.{ .layer_index = layer, .values = hidden[(seq - 1) * d ..][0..d] });
        hooks.layer(.{ .layer_index = layer, .input_dim = d, .output_dim = d }, hidden[(seq - 1) * d ..][0..d]);
    }

    const ln_f_w = pick(bundle, "ln_f.weight", "output_norm.weight") orelse return error.MissingTensor;
    const last = hidden[(seq - 1) * d ..][0..d];
    norm(last, ln_f_w.values, if (bundle.get("ln_f.bias")) |b| b.values else null, normed, config.rms_eps);

    const vocab_out = head.shape[0];
    const logits = try allocator.alloc(f32, vocab_out);
    for (0..vocab_out) |o| {
        var sum: f32 = 0;
        for (0..d) |i| sum += head.values[o * d + i] * normed[i];
        logits[o] = sum;
    }
    return logits;
}

pub fn probeTransformer(
    allocator: std.mem.Allocator,
    bundle: *wsp.Bundle,
    input: []const f32,
    top_k: usize,
    max_passes: ?usize,
    hooks: hooks_mod.WspHooks,
) !probe.ProbeResult {
    if (max_passes) |limit| {
        if (limit < 1) return error.BudgetExceeded;
    }
    const config = try inferConfig(allocator, bundle);
    const tokens = try allocator.alloc(usize, input.len);
    defer allocator.free(tokens);
    for (input, 0..) |value, i| {
        if (value < 0 or value != @floor(value)) return error.InvalidTokenId;
        tokens[i] = @intFromFloat(value);
    }
    const logits = try forwardLogits(allocator, bundle, tokens, config, hooks);
    return .{
        .logits = logits,
        .behavior = try probe.behavior(allocator, logits, top_k, null),
        .passes = 1,
        .tokens = input.len,
    };
}
