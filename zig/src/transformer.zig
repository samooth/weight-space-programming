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
const matmul = @import("matmul.zig");

pub const Config = struct {
    n_layer: usize,
    n_head: usize,
    n_head_kv: usize,
    n_embd: usize,
    n_ctx: usize,
    vocab: usize,
    n_ff: usize,
    head_dim: usize,
    rope_theta: f32 = 10000.0,
    rms_eps: f32 = 1e-6,
    n_expert: usize = 0,
    n_expert_used: usize = 0,
    expert_ff: usize = 0,
    // Qwen3.5 hybrid / DeltaNet
    ssm_d_inner: usize = 0,
    ssm_d_state: usize = 0,
    ssm_dt_rank: usize = 0,
    ssm_n_group: usize = 0,
    ssm_d_conv: usize = 0,
    rope_dim_count: usize = 0,
};

pub fn isTransformer(bundle: *wsp.Bundle) bool {
    if (pick(bundle, "tok_emb.weight", "token_embd.weight") == null) return false;
    if (pick(bundle, "blocks.0.attn.qkv.weight", "blk.0.attn_qkv.weight") != null) return true;
    if (pick(bundle, "blocks.0.attn.q.weight", "blk.0.attn_q.weight") != null) return true;
    return false;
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
        const fused_gguf = try std.fmt.allocPrint(allocator, "blk.{d}.attn_qkv.weight", .{n_layer});
        defer allocator.free(fused_gguf);
        const split = try std.fmt.allocPrint(allocator, "blk.{d}.attn_q.weight", .{n_layer});
        defer allocator.free(split);
        if (bundle.get(fused) == null and bundle.get(fused_gguf) == null and bundle.get(split) == null) break;
    }
    if (n_layer == 0) return error.NotTransformer;

    const heads = bundle.metaInt("n_head") orelse 1;
    if (heads == 0) return error.InvalidHeadCount;
    const heads_kv = bundle.metaInt("n_head_kv") orelse heads;
    if (heads_kv == 0 or heads % heads_kv != 0) return error.InvalidHeadCount;
    // Models like Gemma have head_dim != hidden / n_head.
    const head_dim = bundle.metaInt("head_dim") orelse (d / heads);
    if (head_dim == 0) return error.InvalidHeadCount;
    const ctx = bundle.metaInt("n_ctx") orelse 1024;
    const ff = if (pick(bundle, "blocks.0.mlp.fc.weight", "blk.0.ffn_up.weight")) |fc|
        (if (fc.shape.len == 2) fc.shape[0] else 0)
    else if (pick(bundle, "blocks.0.mlp.gate.weight", "blk.0.ffn_gate.weight")) |gate|
        (if (gate.shape.len == 2) gate.shape[0] else 0)
    else
        0;
    const n_expert: usize = if (bundle.meta.get("expert_count")) |value|
        @intFromFloat(@max(0, value))
    else if (bundle.get("blk.0.ffn_gate_inp.weight")) |router|
        (if (router.shape.len == 2) router.shape[0] else 0)
    else
        0;
    const n_expert_used: usize = if (bundle.meta.get("expert_used_count")) |value|
        @intFromFloat(@max(0, value))
    else if (n_expert > 0) @min(2, n_expert) else 0;
    const expert_ff: usize = if (n_expert > 0)
        (if (pick(bundle, "blk.0.ffn_up_exps.weight", "blocks.0.mlp.experts.up.weight")) |ex|
            (if (ex.shape.len == 3) ex.shape[1] else ff)
        else
            ff)
    else
        0;
    const rope_theta: f32 = if (bundle.meta.get("rope_theta")) |value| @floatCast(value) else 10000.0;
    const rms_eps: f32 = if (bundle.meta.get("rms_eps")) |value| @floatCast(value) else 1e-6;
    const ssm_d_inner: usize = if (bundle.meta.get("ssm_inner_size")) |v| @intFromFloat(@max(0, v)) else 0;
    const ssm_d_state: usize = if (bundle.meta.get("ssm_state_size")) |v| @intFromFloat(@max(0, v)) else 0;
    const ssm_dt_rank: usize = if (bundle.meta.get("ssm_time_step_rank")) |v| @intFromFloat(@max(0, v)) else 0;
    const ssm_n_group: usize = if (bundle.meta.get("ssm_group_count")) |v| @intFromFloat(@max(0, v)) else 0;
    const ssm_d_conv: usize = if (bundle.meta.get("ssm_d_conv")) |v| @intFromFloat(@max(0, v)) else 0;
    const rope_dim_count: usize = if (bundle.meta.get("rope_dimension_count")) |v| @intFromFloat(@max(0, v)) else head_dim;
    return .{
        .n_layer = n_layer,
        .n_head = heads,
        .n_head_kv = heads_kv,
        .n_embd = d,
        .n_ctx = ctx,
        .vocab = vocab,
        .n_ff = ff,
        .head_dim = head_dim,
        .rope_theta = rope_theta,
        .rms_eps = rms_eps,
        .n_expert = n_expert,
        .n_expert_used = n_expert_used,
        .expert_ff = expert_ff,
        .ssm_d_inner = ssm_d_inner,
        .ssm_d_state = ssm_d_state,
        .ssm_dt_rank = ssm_dt_rank,
        .ssm_n_group = ssm_n_group,
        .ssm_d_conv = ssm_d_conv,
        .rope_dim_count = rope_dim_count,
    };
}

fn layerNorm(values: []const f32, weight: []const f32, bias: ?[]const f32, out: []f32) void {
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

fn rmsNorm(values: []const f32, weight: []const f32, out: []f32, eps: f32) void {
    var sum_sq: f32 = 0;
    for (values) |v| sum_sq += v * v;
    const inv = 1.0 / @sqrt(sum_sq / @as(f32, @floatFromInt(values.len)) + eps);
    for (values, 0..) |v, i| out[i] = v * inv * weight[i];
}

fn norm(values: []const f32, weight: []const f32, bias: ?[]const f32, out: []f32, rms_eps: f32) void {
    if (bias) |b| layerNorm(values, weight, b, out) else rmsNorm(values, weight, out, rms_eps);
}

fn silu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

fn applyRope(vector: []f32, position: usize, head_dim: usize, n_heads: usize, theta: f32, rope_dim_count: usize) void {
    const rot = if (rope_dim_count == 0 or rope_dim_count > head_dim) head_dim else rope_dim_count;
    const half = rot / 2;
    for (0..n_heads) |h| {
        const base = h * head_dim;
        for (0..half) |i| {
            const exponent: f64 = @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(rot));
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
    matmul.matvec(
        out[0..weight.shape[0]],
        weight.values,
        input,
        if (bias) |b| b.values else null,
    );
}

fn applyQKNorm(vector: []f32, weight: []const f32, n_heads: usize, head_dim: usize, eps: f32) void {
    for (0..n_heads) |h| {
        const head = vector[h * head_dim ..][0..head_dim];
        rmsNorm(head, weight, head, eps);
    }
}

pub const RouterChoice = struct {
    layer: usize,
    experts: [8]usize = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
    weights: [8]f32 = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
    n: usize = 0,
};

pub const RouterCapture = struct {
    items: std.ArrayList(RouterChoice) = .empty,
    allocator: std.mem.Allocator,
    pub fn init(allocator: std.mem.Allocator) RouterCapture {
        return .{ .allocator = allocator };
    }
    pub fn deinit(self: *RouterCapture) void {
        self.items.deinit(self.allocator);
    }
};

pub var active_router_capture: ?*RouterCapture = null;

fn moeFfn(
    allocator: std.mem.Allocator,
    input: []const f32,
    router: *wsp.Tensor,
    gate_exps: *wsp.Tensor,
    up_exps: *wsp.Tensor,
    down_exps: *wsp.Tensor,
    config: Config,
    out: []f32,
    layer_index: usize,
    router_capture: ?*RouterCapture,
) !void {
    const n_expert = config.n_expert;
    const used = @min(@max(@as(usize, 1), config.n_expert_used), n_expert);
    const ff = config.expert_ff;
    const d = config.n_embd;
    if (router.shape.len != 2 or router.shape[0] != n_expert or router.shape[1] != d) return error.InvalidTensorShape;
    if (gate_exps.shape.len != 3 or gate_exps.shape[0] != n_expert or gate_exps.shape[1] != ff or gate_exps.shape[2] != d) return error.InvalidTensorShape;
    if (up_exps.shape.len != 3 or up_exps.shape[0] != n_expert or up_exps.shape[1] != ff or up_exps.shape[2] != d) return error.InvalidTensorShape;
    if (down_exps.shape.len != 3 or down_exps.shape[0] != n_expert or down_exps.shape[1] != d or down_exps.shape[2] != ff) return error.InvalidTensorShape;

    const scores = try allocator.alloc(f32, n_expert);
    defer allocator.free(scores);
    // Router: [n_expert, d] x [d] -> [n_expert]
    matmul.matvec(scores, router.values, input, null);

    const idx = try allocator.alloc(usize, used);
    defer allocator.free(idx);
    const wts = try allocator.alloc(f32, used);
    defer allocator.free(wts);
    // Top-k selection (small n_expert).
    for (0..used) |k| {
        var best_i: usize = 0;
        var best_v: f32 = -std.math.inf(f32);
        for (scores, 0..) |s, i| {
            var seen = false;
            for (idx[0..k]) |prev| {
                if (prev == i) {
                    seen = true;
                    break;
                }
            }
            if (!seen and s > best_v) {
                best_v = s;
                best_i = i;
            }
        }
        idx[k] = best_i;
        wts[k] = best_v;
    }
    // Softmax over selected logits.
    var max_v: f32 = -std.math.inf(f32);
    for (wts) |v| max_v = @max(max_v, v);
    var sum: f32 = 0;
    for (wts) |*v| {
        v.* = @exp(v.* - max_v);
        sum += v.*;
    }
    for (wts) |*v| v.* /= sum;

    const cap_ptr = router_capture orelse active_router_capture;
    if (cap_ptr) |cap| {
        var choice = RouterChoice{ .layer = layer_index, .n = @min(used, 8) };
        for (0..choice.n) |i| {
            choice.experts[i] = idx[i];
            choice.weights[i] = wts[i];
        }
        try cap.items.append(cap.allocator, choice);
    }

    const gate_buf = try allocator.alloc(f32, ff);
    defer allocator.free(gate_buf);
    const up_buf = try allocator.alloc(f32, ff);
    defer allocator.free(up_buf);
    const expert_out = try allocator.alloc(f32, d);
    defer allocator.free(expert_out);
    @memset(out, 0);

    for (idx, wts) |expert, wt| {
        const gate_off = expert * ff * d;
        const up_off = expert * ff * d;
        const down_off = expert * d * ff;
        matmul.matvec(gate_buf, gate_exps.values[gate_off .. gate_off + ff * d], input, null);
        matmul.matvec(up_buf, up_exps.values[up_off .. up_off + ff * d], input, null);
        for (gate_buf, up_buf) |g, u| {
            // silu(g) * u, but we need index; do in loop below
            _ = g;
            _ = u;
        }
        for (0..ff) |i| gate_buf[i] = silu(gate_buf[i]) * up_buf[i];
        matmul.matvec(expert_out, down_exps.values[down_off .. down_off + d * ff], gate_buf, null);
        for (out, expert_out) |*o, v| o.* += wt * v;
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

fn l2NormHead(vec: []f32) void {
    var sum_sq: f32 = 0;
    for (vec) |v| sum_sq += v * v;
    const scale = 1.0 / @sqrt(sum_sq + 1e-6);
    for (vec) |*v| v.* *= scale;
}

fn softplus(x: f32) f32 {
    // stable softplus
    if (x > 20) return x;
    return @log(1.0 + @exp(x));
}

const SsmState = struct {
    conv: []f32, // [d_conv-1, qkv_dim]
    s: []f32, // [n_v_heads, head_v_dim, head_v_dim]
    n_v_heads: usize,
    head_v_dim: usize,
    qkv_dim: usize,
    d_conv: usize,

    fn init(allocator: std.mem.Allocator, n_v_heads: usize, head_v_dim: usize, qkv_dim: usize, d_conv: usize) !SsmState {
        const conv = try allocator.alloc(f32, (d_conv - 1) * qkv_dim);
        @memset(conv, 0);
        const s = try allocator.alloc(f32, n_v_heads * head_v_dim * head_v_dim);
        @memset(s, 0);
        return .{ .conv = conv, .s = s, .n_v_heads = n_v_heads, .head_v_dim = head_v_dim, .qkv_dim = qkv_dim, .d_conv = d_conv };
    }
    fn deinit(self: *SsmState, allocator: std.mem.Allocator) void {
        allocator.free(self.conv);
        allocator.free(self.s);
    }
    fn reset(self: *SsmState) void {
        @memset(self.conv, 0);
        @memset(self.s, 0);
    }
};

/// CPU Gated DeltaNet step for one token (or prefill sequence).
/// qkv_conv_out: [N, qkv_dim] after conv+silu, gate:[N,dt_rank], beta:[N,dt_rank], z:[N,d_inner]
/// writes attn_out [N,d_inner] (before norm*gate).
fn deltaNetStep(
    state: []f32, // [n_v_heads, head_v_dim, head_v_dim]
    conv_out: []const f32,
    gate: []const f32,
    beta: []const f32,
    attn_out: []f32,
    n_tokens: usize,
    qkv_dim: usize,
    key_dim: usize,
    d_inner: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    head_v_dim: usize,
) void {
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_v_dim)));
    for (0..n_tokens) |t| {
        for (0..n_v_heads) |hv| {
            const hk = hv % n_k_heads; // matches zig-ai 7.1b
            const g = @exp(gate[t * n_v_heads + hv]);
            const b = beta[t * n_v_heads + hv];
            const q_base = t * qkv_dim + hk * head_v_dim;
            const k_base = t * qkv_dim + key_dim + hk * head_v_dim;
            const v_base = t * qkv_dim + 2 * key_dim + hv * head_v_dim;
            const s_base = hv * head_v_dim * head_v_dim;
            // S *= exp(g)
            for (0..head_v_dim * head_v_dim) |i| state[s_base + i] *= g;
            // d = b * (v - S^T * k)
            var d_buf: [256]f32 = undefined;
            for (0..head_v_dim) |j| {
                var sk: f32 = 0;
                for (0..head_v_dim) |i| sk += state[s_base + i * head_v_dim + j] * conv_out[k_base + i];
                d_buf[j] = b * (conv_out[v_base + j] - sk);
            }
            // S += k * d^T
            for (0..head_v_dim) |i| {
                const kv = conv_out[k_base + i];
                for (0..head_v_dim) |j| state[s_base + i * head_v_dim + j] += kv * d_buf[j];
            }
            // o = S^T * q * scale
            for (0..head_v_dim) |j| {
                var o: f32 = 0;
                for (0..head_v_dim) |i| o += state[s_base + i * head_v_dim + j] * conv_out[q_base + i];
                attn_out[t * d_inner + hv * head_v_dim + j] = o * scale;
            }
        }
    }
}

/// Run the transformer and return the logits of the last token.
pub fn forwardLogits(
    allocator: std.mem.Allocator,
    bundle: *wsp.Bundle,
    tokens: []const usize,
    config: Config,
    hooks: hooks_mod.WspHooks,
) ![]f32 {
    return forwardLogitsPerturbed(allocator, bundle, tokens, config, hooks, null);
}

/// Like forwardLogits, adding `delta` to the last token's embedding.
pub fn forwardLogitsPerturbed(
    allocator: std.mem.Allocator,
    bundle: *wsp.Bundle,
    tokens: []const usize,
    config: Config,
    hooks: hooks_mod.WspHooks,
    delta: ?[]const f32,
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
    if (delta) |values| {
        if (values.len != d) return error.InvalidTensorShape;
        const last = (seq - 1) * d;
        for (0..d) |i| hidden[last + i] += values[i];
    }
    const has_pos = pick(bundle, "pos_emb.weight", "position_embd.weight") != null;
    if (pick(bundle, "pos_emb.weight", "position_embd.weight")) |pos_emb| {
        if (pos_emb.shape.len != 2 or pos_emb.shape[1] != d or pos_emb.shape[0] < seq) return error.InvalidTensorShape;
        for (0..seq) |pos| {
            for (0..d) |i| hidden[pos * d + i] += pos_emb.values[pos * d + i];
        }
    }

    const hd = config.head_dim;
    const q_dim = config.n_head * hd;
    const kv_dim = config.n_head_kv * hd;
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const qkv = try a.alloc(f32, @max(q_dim * 2 + 2 * kv_dim, q_dim + 2 * kv_dim));
    const attn_out = try a.alloc(f32, d);
    const concat = try a.alloc(f32, q_dim);
    const normed = try a.alloc(f32, d);
    const ff_buf: usize = @max(config.n_ff, config.expert_ff);
    const mlp_hidden = try a.alloc(f32, ff_buf);
    const gate_buf = try a.alloc(f32, ff_buf);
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
        const qkv_gguf_name = try std.fmt.allocPrint(a, "blk.{d}.attn_qkv.weight", .{layer});
        const qkv_w: ?*wsp.Tensor = pick(bundle, qkv_name, qkv_gguf_name);
        const q_w: ?*wsp.Tensor = pick(bundle, "", q_name);
        const k_w: ?*wsp.Tensor = pick(bundle, "", k_name);
        const v_w: ?*wsp.Tensor = pick(bundle, "", v_name);
        if (qkv_w == null and (q_w == null or k_w == null or v_w == null)) return error.MissingTensor;

        const ln1_w = pick(bundle, ln1_w_name, try std.fmt.allocPrint(a, "blk.{d}.attn_norm.weight", .{layer})) orelse {
            std.debug.print("missing ln1 layer {d}\n", .{layer});
            return error.MissingTensor;
        };
        const ln2_w = pick(bundle, ln2_w_name, try std.fmt.allocPrint(a, "blk.{d}.ffn_norm.weight", .{layer})) orelse
            pick(bundle, "", try std.fmt.allocPrint(a, "blk.{d}.post_attention_norm.weight", .{layer})) orelse {
            std.debug.print("missing ln2 layer {d}\n", .{layer});
            return error.MissingTensor;
        };
        const ssm_out_w = lookup(bundle, "blk.{d}.ssm_out.weight", .{layer});
        if (ssm_out_w) |sow| {
            // Qwen3.5 Gated DeltaNet block (full-sequence prefill path).
            const qkv_w_ssm = lookup2(bundle, "blk.{d}.attn_qkv.weight", "blocks.{d}.attn.qkv.weight", .{layer}) orelse {
                std.debug.print("missing ssm qkv {d}\n", .{layer});
                return error.MissingTensor;
            };
            const z_w = lookup(bundle, "blk.{d}.attn_gate.weight", .{layer}) orelse {
                std.debug.print("missing ssm z {d}\n", .{layer});
                return error.MissingTensor;
            };
            const beta_w = lookup(bundle, "blk.{d}.ssm_beta.weight", .{layer}) orelse {
                std.debug.print("missing ssm beta {d}\n", .{layer});
                return error.MissingTensor;
            };
            const alpha_w = lookup(bundle, "blk.{d}.ssm_alpha.weight", .{layer}) orelse {
                std.debug.print("missing ssm alpha {d}\n", .{layer});
                return error.MissingTensor;
            };
            const dt_bias = lookup(bundle, "blk.{d}.ssm_dt.bias", .{layer}) orelse {
                std.debug.print("missing ssm dt_bias {d}\n", .{layer});
                return error.MissingTensor;
            };
            const a_w = lookup(bundle, "blk.{d}.ssm_a", .{layer}) orelse {
                std.debug.print("missing ssm a {d}\n", .{layer});
                return error.MissingTensor;
            };
            const conv1d_w = lookup(bundle, "blk.{d}.ssm_conv1d.weight", .{layer}) orelse {
                std.debug.print("missing ssm conv1d {d}\n", .{layer});
                return error.MissingTensor;
            };
            const ssm_norm_w = lookup(bundle, "blk.{d}.ssm_norm.weight", .{layer}) orelse {
                std.debug.print("missing ssm norm {d}\n", .{layer});
                return error.MissingTensor;
            };
            const d_inner = config.ssm_d_inner;
            const d_state = config.ssm_d_state;
            const n_k_heads = config.ssm_n_group;
            const n_v_heads = config.ssm_dt_rank;
            const d_conv = config.ssm_d_conv;
            const key_dim = d_state * n_k_heads;
            const qkv_dim_s = key_dim * 2 + d_inner;
            const head_v_dim = d_state;

            const ssm_state = try a.alloc(f32, n_v_heads * head_v_dim * head_v_dim);
            @memset(ssm_state, 0);
            const conv_state = try a.alloc(f32, (d_conv - 1) * qkv_dim_s);
            @memset(conv_state, 0);
            const qkv_buf = try a.alloc(f32, seq * qkv_dim_s);
            const z_buf = try a.alloc(f32, seq * d_inner);
            const beta_buf = try a.alloc(f32, seq * n_v_heads);
            const gate_buf_s = try a.alloc(f32, seq * n_v_heads);
            const conv_out = try a.alloc(f32, seq * qkv_dim_s);
            const ssm_attn_out = try a.alloc(f32, seq * d_inner);

            for (0..seq) |pos| {
                const x = hidden[pos * d ..][0..d];
                norm(x, ln1_w.values, null, normed, config.rms_eps);
                linear(normed, qkv_w_ssm, null, qkv_buf[pos * qkv_dim_s ..][0..qkv_dim_s]);
                linear(normed, z_w, null, z_buf[pos * d_inner ..][0..d_inner]);
                // beta = sigmoid(ssm_beta @ x)
                linear(normed, beta_w, null, beta_buf[pos * n_v_heads ..][0..n_v_heads]);
                for (0..n_v_heads) |h| {
                    const bv = &beta_buf[pos * n_v_heads + h];
                    bv.* = 1.0 / (1.0 + @exp(-bv.*));
                }
                // gate = ssm_a * softplus(alpha @ x + dt_bias)
                linear(normed, alpha_w, null, gate_buf_s[pos * n_v_heads ..][0..n_v_heads]);
                for (0..n_v_heads) |h| {
                    const v = gate_buf_s[pos * n_v_heads + h] + dt_bias.values[h];
                    gate_buf_s[pos * n_v_heads + h] = a_w.values[h] * softplus(v);
                }
            }
            // conv1d causal + silu
            for (0..qkv_dim_s) |c| {
                for (0..seq) |t| {
                    var sumv: f32 = 0;
                    for (0..d_conv) |k| {
                        const src_pos_signed: isize = @as(isize, @intCast(t)) + @as(isize, @intCast(k)) - @as(isize, @intCast(d_conv - 1));
                        const val: f32 = if (src_pos_signed < 0)
                            conv_state[@as(usize, @intCast(src_pos_signed + @as(isize, @intCast(d_conv - 1)))) * qkv_dim_s + c]
                        else
                            qkv_buf[@as(usize, @intCast(src_pos_signed)) * qkv_dim_s + c];
                        sumv += val * conv1d_w.values[c * d_conv + k]; // channel-major [qkv_dim, d_conv]
                    }
                    conv_out[t * qkv_dim_s + c] = silu(sumv);
                }
            }
            // L2 norm Q and K per head
            for (0..seq) |t| {
                for (0..n_k_heads) |h| {
                    l2NormHead(conv_out[t * qkv_dim_s + h * head_v_dim ..][0..head_v_dim]);
                    l2NormHead(conv_out[t * qkv_dim_s + key_dim + h * head_v_dim ..][0..head_v_dim]);
                }
            }
            // DeltaNet recurrence
            deltaNetStep(ssm_state, conv_out, gate_buf_s, beta_buf, ssm_attn_out, seq, qkv_dim_s, key_dim, d_inner, n_k_heads, n_v_heads, head_v_dim);
            // gated rmsnorm + output projection, then residual
            for (0..seq) |pos| {
                const x = hidden[pos * d ..][0..d];
                // norm attn_out per v-head then * silu(z)
                const out_vec = ssm_attn_out[pos * d_inner ..][0..d_inner];
                const z_vec = z_buf[pos * d_inner ..][0..d_inner];
                for (0..n_v_heads) |hv| {
                    const base = hv * head_v_dim;
                    // rmsnorm in place
                    var ss: f32 = 0;
                    for (0..head_v_dim) |i| ss += out_vec[base + i] * out_vec[base + i];
                    const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(head_v_dim)) + config.rms_eps);
                    for (0..head_v_dim) |i| {
                        out_vec[base + i] = out_vec[base + i] * inv * ssm_norm_w.values[i] * silu(z_vec[base + i]);
                    }
                }
                linear(out_vec, sow, null, attn_out[0..d]); // reuse attn_out buffer (d sized)
                for (0..d) |i| hidden[pos * d + i] = x[i] + attn_out[i];
            }

            // FFN (same as other layers)
            for (0..seq) |pos| {
                const x = hidden[pos * d ..][0..d];
                norm(x, ln2_w.values, null, normed, config.rms_eps);
                const router_w2 = lookup(bundle, "blk.{d}.ffn_gate_inp.weight", .{layer});
                if (router_w2) |router| {
                    const gate_exps = lookup(bundle, "blk.{d}.ffn_gate_exps.weight", .{layer}) orelse return error.MissingTensor;
                    const up_exps = lookup(bundle, "blk.{d}.ffn_up_exps.weight", .{layer}) orelse return error.MissingTensor;
                    const down_exps = lookup(bundle, "blk.{d}.ffn_down_exps.weight", .{layer}) orelse return error.MissingTensor;
                    try moeFfn(a, normed, router, gate_exps, up_exps, down_exps, config, residual, layer, null);
                } else {
                    const fc_w2 = try requireAlias(bundle, fc_name, "blk.{d}.ffn_up.weight", layer, a);
                    const proj_w2 = try requireAlias(bundle, proj_name, "blk.{d}.ffn_down.weight", layer, a);
                    const gate_name2 = try std.fmt.allocPrint(a, "blocks.{d}.mlp.gate.weight", .{layer});
                    const gate_w2: ?*wsp.Tensor = pick(bundle, gate_name2, try std.fmt.allocPrint(a, "blk.{d}.ffn_gate.weight", .{layer}));
                    if (gate_w2) |gate_wm| {
                        linear(normed, gate_wm, null, gate_buf);
                        linear(normed, fc_w2, null, mlp_hidden);
                        for (mlp_hidden[0..config.n_ff], gate_buf[0..config.n_ff]) |*up, g| up.* = silu(g) * up.*;
                        linear(mlp_hidden[0..config.n_ff], proj_w2, null, residual);
                    } else {
                        linear(normed, fc_w2, null, mlp_hidden);
                        for (mlp_hidden[0..config.n_ff]) |*value| value.* = gelu(value.*);
                        linear(mlp_hidden[0..config.n_ff], proj_w2, null, residual);
                    }
                }
                for (0..d) |i| hidden[pos * d + i] = x[i] + residual[i];
            }
            hooks.hidden(.{ .layer_index = layer, .values = hidden[(seq - 1) * d ..][0..d] });
            hooks.layer(.{ .layer_index = layer, .input_dim = d, .output_dim = d }, hidden[(seq - 1) * d ..][0..d]);
            continue;
        }

        const out_w = try requireAlias(bundle, out_name, "blk.{d}.attn_output.weight", layer, a);
        const router_w = lookup(bundle, "blk.{d}.ffn_gate_inp.weight", .{layer});
        const fc_w = if (router_w == null) try requireAlias(bundle, fc_name, "blk.{d}.ffn_up.weight", layer, a) else null;
        const gate_name = try std.fmt.allocPrint(a, "blocks.{d}.mlp.gate.weight", .{layer});
        const gate_b_name = try std.fmt.allocPrint(a, "blocks.{d}.mlp.gate.bias", .{layer});
        const gate_w: ?*wsp.Tensor = if (router_w == null) pick(bundle, gate_name, try std.fmt.allocPrint(a, "blk.{d}.ffn_gate.weight", .{layer})) else null;
        const proj_w = if (router_w == null) try requireAlias(bundle, proj_name, "blk.{d}.ffn_down.weight", layer, a) else null;
        if (out_w.shape[1] != q_dim) return error.InvalidTensorShape;
        if (fc_w) |w| if (w.shape[1] != d) return error.InvalidTensorShape;
        if (proj_w) |w| if (w.shape[0] != d) return error.InvalidTensorShape;
        if (qkv_w) |w| {
            if (w.shape[1] != d or w.shape[0] < q_dim + 2 * kv_dim) return error.InvalidTensorShape;
        }
        if (q_w) |w| if (w.shape[1] != d or (w.shape[0] != q_dim and w.shape[0] != q_dim * 2)) return error.InvalidTensorShape;
        if (k_w) |w| if (w.shape[1] != d or w.shape[0] != kv_dim) return error.InvalidTensorShape;
        if (v_w) |w| if (w.shape[1] != d or w.shape[0] != kv_dim) return error.InvalidTensorShape;

        @memset(attn_map, 0);
        const q_gate_buf = try a.alloc(f32, q_dim);
        const fused_q_gate = q_w != null and q_w.?.shape[0] == q_dim * 2;
        const q_raw_buf = if (fused_q_gate) try a.alloc(f32, q_dim * 2) else try a.alloc(f32, 0);
        for (0..seq) |pos| {
            const x = hidden[pos * d ..][0..d];
            norm(x, ln1_w.values, if (bundle.get(ln1_b_name)) |b| b.values else null, normed, config.rms_eps);
            if (qkv_w) |w| {
                linear(normed, w, if (bundle.get(qkv_b_name)) |b| b else null, qkv);
            } else if (fused_q_gate) {
                // Qwen3.5 GQA: q_proj outputs [q, gate] per head (2*head_dim each)
                linear(normed, q_w.?, null, q_raw_buf);
                for (0..config.n_head) |h| {
                    const src = q_raw_buf[h * hd * 2 ..][0 .. hd * 2];
                    @memcpy(qkv[h * hd ..][0..hd], src[0..hd]);
                    @memcpy(q_gate_buf[h * hd ..][0..hd], src[hd .. hd * 2]);
                }
                linear(normed, k_w.?, null, qkv[q_dim .. q_dim + kv_dim]);
                linear(normed, v_w.?, null, qkv[q_dim + kv_dim .. q_dim + 2 * kv_dim]);
            } else {
                linear(normed, q_w.?, null, qkv[0..q_dim]);
                linear(normed, k_w.?, null, qkv[q_dim .. q_dim + kv_dim]);
                linear(normed, v_w.?, null, qkv[q_dim + kv_dim .. q_dim + 2 * kv_dim]);
            }
            const q = qkv[0..q_dim];
            const k = qkv[q_dim .. q_dim + kv_dim];
            const v = qkv[q_dim + kv_dim .. q_dim + 2 * kv_dim];
            if (lookup2(bundle, "blocks.{d}.attn.q_norm.weight", "blk.{d}.attn_q_norm.weight", .{layer})) |qn|
                applyQKNorm(q, qn.values, config.n_head, hd, config.rms_eps);
            if (lookup2(bundle, "blocks.{d}.attn.k_norm.weight", "blk.{d}.attn_k_norm.weight", .{layer})) |kn|
                applyQKNorm(k, kn.values, config.n_head_kv, hd, config.rms_eps);
            if (!has_pos) {
                applyRope(q, pos, hd, config.n_head, config.rope_theta, config.rope_dim_count);
                applyRope(k, pos, hd, config.n_head_kv, config.rope_theta, config.rope_dim_count);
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
            if (fused_q_gate) {
                for (0..q_dim) |i| concat[i] = concat[i] * silu(q_gate_buf[i]);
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
            if (router_w) |router| {
                const gate_exps = lookup(bundle, "blk.{d}.ffn_gate_exps.weight", .{layer}) orelse return error.MissingTensor;
                const up_exps = lookup(bundle, "blk.{d}.ffn_up_exps.weight", .{layer}) orelse return error.MissingTensor;
                const down_exps = lookup(bundle, "blk.{d}.ffn_down_exps.weight", .{layer}) orelse return error.MissingTensor;
                try moeFfn(a, normed, router, gate_exps, up_exps, down_exps, config, residual, layer, null);
            } else if (gate_w) |gate| {
                // SwiGLU: down(silu(gate(x)) * up(x)).
                linear(normed, gate, if (bundle.get(gate_b_name)) |b| b else null, gate_buf);
                linear(normed, fc_w.?, if (bundle.get(fc_b_name)) |b| b else null, mlp_hidden);
                for (mlp_hidden[0..config.n_ff], gate_buf[0..config.n_ff]) |*up, g| up.* = silu(g) * up.*;
                linear(mlp_hidden[0..config.n_ff], proj_w.?, if (bundle.get(proj_b_name)) |b| b else null, residual);
            } else {
                linear(normed, fc_w.?, if (bundle.get(fc_b_name)) |b| b else null, mlp_hidden);
                for (mlp_hidden[0..config.n_ff]) |*value| value.* = gelu(value.*);
                linear(mlp_hidden[0..config.n_ff], proj_w.?, if (bundle.get(proj_b_name)) |b| b else null, residual);
            }
            for (0..d) |i| hidden[pos * d + i] = x[i] + residual[i];
        }
        hooks.hidden(.{ .layer_index = layer, .values = hidden[(seq - 1) * d ..][0..d] });
        hooks.layer(.{ .layer_index = layer, .input_dim = d, .output_dim = d }, hidden[(seq - 1) * d ..][0..d]);
    }

    const ln_f_w = pick(bundle, "ln_f.weight", "output_norm.weight") orelse {
        std.debug.print("missing ln_f\n", .{});
        return error.MissingTensor;
    };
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

/// Dispatch a probe to the transformer or MLP adapter.
pub fn run(
    allocator: std.mem.Allocator,
    bundle: *wsp.Bundle,
    input: []const f32,
    top_k: usize,
    max_passes: ?usize,
    hooks: hooks_mod.WspHooks,
) !probe.ProbeResult {
    if (isTransformer(bundle)) return probeTransformer(allocator, bundle, input, top_k, max_passes, hooks);
    return probe.probeWithHooks(allocator, bundle, input, .relu, top_k, null, max_passes, hooks);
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

// ---------------------------------------------------------------------------
// Incremental decoding: KV cache + greedy generation
// ---------------------------------------------------------------------------

/// Per-layer key/value cache for GQA, layout [layer][position][kv_dim].
/// Paged KV cache: fixed-size blocks are allocated on demand per layer, so a
/// long-context run only pays for the positions it actually uses.
pub const KvDtype = enum { f32, q8_0 };

pub const KvCache = struct {
    allocator: std.mem.Allocator,
    n_layer: usize,
    kv_dim: usize,
    block_size: usize,
    max_positions: usize,
    dtype: KvDtype,
    groups: usize,
    layers: []std.ArrayList(Block),
    scratch_k: []f32,
    scratch_v: []f32,
    len: usize = 0,

    pub const Block = struct {
        k: []f32 = &.{},
        v: []f32 = &.{},
        kq: []i8 = &.{},
        vq: []i8 = &.{},
        ks: []f32 = &.{},
        vs: []f32 = &.{},
    };

    pub fn init(allocator: std.mem.Allocator, config: Config, max_seq: usize) !KvCache {
        return initWithDtype(allocator, config, max_seq, .f32);
    }

    pub fn initWithDtype(allocator: std.mem.Allocator, config: Config, max_seq: usize, dtype: KvDtype) !KvCache {
        const kv_dim = config.n_head_kv * (config.n_embd / config.n_head);
        const layers = try allocator.alloc(std.ArrayList(Block), config.n_layer);
        for (layers) |*layer| layer.* = .empty;
        const scratch_k = try allocator.alloc(f32, kv_dim);
        errdefer allocator.free(scratch_k);
        const scratch_v = try allocator.alloc(f32, kv_dim);
        return .{
            .allocator = allocator,
            .n_layer = config.n_layer,
            .kv_dim = kv_dim,
            .block_size = 16,
            .max_positions = max_seq,
            .dtype = dtype,
            .groups = (kv_dim + 31) / 32,
            .layers = layers,
            .scratch_k = scratch_k,
            .scratch_v = scratch_v,
        };
    }

    fn freeBlock(self: *KvCache, block: Block) void {
        if (block.k.len > 0) self.allocator.free(block.k);
        if (block.v.len > 0) self.allocator.free(block.v);
        if (block.kq.len > 0) self.allocator.free(block.kq);
        if (block.vq.len > 0) self.allocator.free(block.vq);
        if (block.ks.len > 0) self.allocator.free(block.ks);
        if (block.vs.len > 0) self.allocator.free(block.vs);
    }

    pub fn deinit(self: *KvCache) void {
        for (self.layers) |*layer| {
            for (layer.items) |block| self.freeBlock(block);
            layer.deinit(self.allocator);
        }
        self.allocator.free(self.layers);
        self.allocator.free(self.scratch_k);
        self.allocator.free(self.scratch_v);
    }

    fn ensureLayerBlocks(self: *KvCache, layer: *std.ArrayList(Block), count: usize) !void {
        const elements = self.block_size * self.kv_dim;
        while (layer.items.len < count) {
            var block = Block{};
            switch (self.dtype) {
                .f32 => {
                    block.k = try self.allocator.alloc(f32, elements);
                    errdefer self.allocator.free(block.k);
                    block.v = try self.allocator.alloc(f32, elements);
                },
                .q8_0 => {
                    block.kq = try self.allocator.alloc(i8, elements);
                    errdefer self.allocator.free(block.kq);
                    block.vq = try self.allocator.alloc(i8, elements);
                    block.ks = try self.allocator.alloc(f32, self.block_size * self.groups);
                    block.vs = try self.allocator.alloc(f32, self.block_size * self.groups);
                },
            }
            try layer.append(self.allocator, block);
        }
    }

    /// Allocate enough blocks for `positions` tokens on every layer.
    pub fn ensure(self: *KvCache, positions: usize) !void {
        if (positions > self.max_positions) return error.ContextLengthExceeded;
        const blocks = (positions + self.block_size - 1) / self.block_size;
        for (self.layers) |*layer| try self.ensureLayerBlocks(layer, blocks);
    }

    /// Drop everything beyond `n` positions, freeing whole unused blocks.
    pub fn truncate(self: *KvCache, n: usize) void {
        if (n >= self.len) return;
        self.len = n;
        const keep = (n + self.block_size - 1) / self.block_size;
        for (self.layers) |*layer| {
            while (layer.items.len > keep) {
                self.freeBlock(layer.pop().?);
            }
        }
    }

    pub fn release(self: *KvCache) void {
        self.len = 0;
        for (self.layers) |*layer| {
            for (layer.items) |block| self.freeBlock(block);
            layer.clearRetainingCapacity();
        }
    }

    /// Bytes actually allocated (not the theoretical maximum).
    pub fn allocatedBytes(self: KvCache) usize {
        var blocks: usize = 0;
        for (self.layers) |layer| blocks += layer.items.len;
        const per_block = switch (self.dtype) {
            .f32 => self.block_size * self.kv_dim * @sizeOf(f32) * 2,
            .q8_0 => self.block_size * self.kv_dim * @sizeOf(i8) * 2 +
                self.block_size * self.groups * @sizeOf(f32) * 2,
        };
        return blocks * per_block;
    }

    fn storeQ8(dst: []i8, scales: []f32, src: []const f32) void {
        var group: usize = 0;
        while (group * 32 < src.len) : (group += 1) {
            const chunk = src[group * 32 ..][0..@min(32, src.len - group * 32)];
            var amax: f32 = 0;
            for (chunk) |v| amax = @max(amax, @abs(v));
            const d = amax / 127.0;
            scales[group] = d;
            const inv: f32 = if (d > 0) 1.0 / d else 0;
            for (chunk, 0..) |v, i| {
                dst[group * 32 + i] = @intCast(@max(-127, @min(127, @as(i32, @intFromFloat(@round(v * inv))))));
            }
        }
    }

    fn loadQ8(dst: []f32, src: []const i8, scales: []const f32) void {
        var group: usize = 0;
        while (group * 32 < src.len) : (group += 1) {
            const d = scales[group];
            const n = @min(32, src.len - group * 32);
            for (0..n) |i| dst[group * 32 + i] = @as(f32, @floatFromInt(src[group * 32 + i])) * d;
        }
    }

    /// Store one position's K/V (quantizing in q8_0 mode).
    pub fn store(self: *KvCache, layer: usize, pos: usize, k: []const f32, v: []const f32) void {
        const block = &self.layers[layer].items[pos / self.block_size];
        const slot = pos % self.block_size;
        switch (self.dtype) {
            .f32 => {
                @memcpy(block.k[slot * self.kv_dim ..][0..self.kv_dim], k);
                @memcpy(block.v[slot * self.kv_dim ..][0..self.kv_dim], v);
            },
            .q8_0 => {
                storeQ8(block.kq[slot * self.kv_dim ..][0..self.kv_dim], block.ks[slot * self.groups ..][0..self.groups], k);
                storeQ8(block.vq[slot * self.kv_dim ..][0..self.kv_dim], block.vs[slot * self.groups ..][0..self.groups], v);
            },
        }
    }

    /// K for one position. In q8_0 mode the result lives in a scratch buffer
    /// valid until the next call.
    pub fn kAt(self: *KvCache, layer: usize, pos: usize) []f32 {
        const block = &self.layers[layer].items[pos / self.block_size];
        const slot = pos % self.block_size;
        if (self.dtype == .f32) return block.k[slot * self.kv_dim ..][0..self.kv_dim];
        loadQ8(self.scratch_k, block.kq[slot * self.kv_dim ..][0..self.kv_dim], block.ks[slot * self.groups ..][0..self.groups]);
        return self.scratch_k;
    }

    /// V for one position. In q8_0 mode the result lives in a scratch buffer
    /// valid until the next call.
    pub fn vAt(self: *KvCache, layer: usize, pos: usize) []f32 {
        const block = &self.layers[layer].items[pos / self.block_size];
        const slot = pos % self.block_size;
        if (self.dtype == .f32) return block.v[slot * self.kv_dim ..][0..self.kv_dim];
        loadQ8(self.scratch_v, block.vq[slot * self.kv_dim ..][0..self.kv_dim], block.vs[slot * self.groups ..][0..self.groups]);
        return self.scratch_v;
    }
};

fn lookup(bundle: *wsp.Bundle, comptime pattern: []const u8, args: anytype) ?*wsp.Tensor {
    var buf: [96]u8 = undefined;
    const name = std.fmt.bufPrint(&buf, pattern, args) catch return null;
    return bundle.get(name);
}

fn lookup2(bundle: *wsp.Bundle, comptime first: []const u8, comptime second: []const u8, args: anytype) ?*wsp.Tensor {
    return lookup(bundle, first, args) orelse lookup(bundle, second, args);
}

/// Process `tokens` starting at `cache.len`, appending K/V, and return the
/// logits of the last processed token.
pub fn forwardIncremental(
    allocator: std.mem.Allocator,
    bundle: *wsp.Bundle,
    config: Config,
    cache: *KvCache,
    tokens: []const usize,
    hooks: hooks_mod.WspHooks,
) ![]f32 {
    if (tokens.len == 0) return error.EmptyInput;
    if (cache.len + tokens.len > cache.max_positions) return error.ContextLengthExceeded;
    try cache.ensure(cache.len + tokens.len);
    const d = config.n_embd;
    const hd = config.head_dim;
    const q_dim = config.n_head * hd;
    const kv_dim = config.n_head_kv * hd;
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const tok_emb = lookup2(bundle, "tok_emb.weight", "token_embd.weight", .{}) orelse return error.MissingTensor;
    const pos_emb = lookup2(bundle, "pos_emb.weight", "position_embd.weight", .{});
    const head = lookup2(bundle, "head.weight", "output.weight", .{}) orelse tok_emb;

    const x = try a.alloc(f32, d);
    const normed = try a.alloc(f32, d);
    const qkv = try a.alloc(f32, @max(q_dim * 2 + 2 * kv_dim, q_dim + 2 * kv_dim));
    const concat = try a.alloc(f32, q_dim);
    const attn_out = try a.alloc(f32, d);
    const residual = try a.alloc(f32, d);
    const ff_buf: usize = @max(config.n_ff, config.expert_ff);
    const mlp_hidden = try a.alloc(f32, ff_buf);
    const gate_buf = try a.alloc(f32, ff_buf);
    const scores = try a.alloc(f32, cache.max_positions);

    var pos = cache.len;
    while (pos < cache.len + tokens.len) : (pos += 1) {
        const token = tokens[pos - cache.len];
        if (token >= config.vocab) return error.TokenOutOfRange;
        for (0..d) |i| x[i] = tok_emb.values[token * d + i];
        if (pos_emb) |pe| {
            if (pe.shape.len == 2 and pe.shape[0] > pos) {
                for (0..d) |i| x[i] += pe.values[pos * d + i];
            }
        }

        var layer: usize = 0;
        while (layer < config.n_layer) : (layer += 1) {
            const ln1_w = lookup2(bundle, "blocks.{d}.ln1.weight", "blk.{d}.attn_norm.weight", .{layer}) orelse return error.MissingTensor;
            const ln1_b = lookup2(bundle, "blocks.{d}.ln1.bias", "blk.{d}.attn_norm.bias", .{layer});
            const ln2_w = lookup2(bundle, "blocks.{d}.ln2.weight", "blk.{d}.ffn_norm.weight", .{layer}) orelse return error.MissingTensor;
            const ln2_b = lookup2(bundle, "blocks.{d}.ln2.bias", "blk.{d}.ffn_norm.bias", .{layer});
            const out_w = lookup2(bundle, "blocks.{d}.attn.out.weight", "blk.{d}.attn_output.weight", .{layer}) orelse return error.MissingTensor;

            norm(x, ln1_w.values, if (ln1_b) |b| b.values else null, normed, config.rms_eps);

            if (lookup2(bundle, "blocks.{d}.attn.qkv.weight", "blk.{d}.attn_qkv.weight", .{layer})) |qkv_w| {
                const qkv_b = lookup2(bundle, "blocks.{d}.attn.qkv.bias", "blk.{d}.attn_qkv.bias", .{layer});
                linear(normed, qkv_w, qkv_b, qkv);
            } else {
                const q_w = lookup(bundle, "blk.{d}.attn_q.weight", .{layer}) orelse return error.MissingTensor;
                const k_w = lookup(bundle, "blk.{d}.attn_k.weight", .{layer}) orelse return error.MissingTensor;
                const v_w = lookup(bundle, "blk.{d}.attn_v.weight", .{layer}) orelse return error.MissingTensor;
                linear(normed, q_w, lookup(bundle, "blk.{d}.attn_q.bias", .{layer}), qkv[0..q_dim]);
                linear(normed, k_w, lookup(bundle, "blk.{d}.attn_k.bias", .{layer}), qkv[q_dim .. q_dim + kv_dim]);
                linear(normed, v_w, lookup(bundle, "blk.{d}.attn_v.bias", .{layer}), qkv[q_dim + kv_dim .. q_dim + 2 * kv_dim]);
            }

            const q = qkv[0..q_dim];
            const k = qkv[q_dim .. q_dim + kv_dim];
            const v = qkv[q_dim + kv_dim .. q_dim + 2 * kv_dim];
            if (lookup2(bundle, "blocks.{d}.attn.q_norm.weight", "blk.{d}.attn_q_norm.weight", .{layer})) |qn|
                applyQKNorm(q, qn.values, config.n_head, hd, config.rms_eps);
            if (lookup2(bundle, "blocks.{d}.attn.k_norm.weight", "blk.{d}.attn_k_norm.weight", .{layer})) |kn|
                applyQKNorm(k, kn.values, config.n_head_kv, hd, config.rms_eps);
            if (pos_emb == null) {
                applyRope(q, pos, hd, config.n_head, config.rope_theta, config.rope_dim_count);
                applyRope(k, pos, hd, config.n_head_kv, config.rope_theta, config.rope_dim_count);
            }
            cache.store(layer, pos, k, v);

            for (0..config.n_head) |h| {
                const qh = q[h * hd ..][0..hd];
                const kv_head = if (config.n_head_kv == config.n_head) h else h / (config.n_head / config.n_head_kv);
                for (0..pos + 1) |key_pos| {
                    const kh = cache.kAt(layer, key_pos)[kv_head * hd ..][0..hd];
                    var dot: f32 = 0;
                    for (0..hd) |i| dot += qh[i] * kh[i];
                    scores[key_pos] = dot * scale;
                }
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
                    for (0..pos + 1) |key_pos| acc += scores[key_pos] * cache.vAt(layer, key_pos)[kv_head * hd + i];
                    concat[h * hd + i] = acc;
                }
            }
            linear(concat, out_w, lookup2(bundle, "blocks.{d}.attn.out.bias", "blk.{d}.attn_output.bias", .{layer}), attn_out[0..d]);
            for (0..d) |i| x[i] += attn_out[i];

            norm(x, ln2_w.values, if (ln2_b) |b| b.values else null, normed, config.rms_eps);
            if (lookup(bundle, "blk.{d}.ffn_gate_inp.weight", .{layer})) |router| {
                const gate_exps = lookup(bundle, "blk.{d}.ffn_gate_exps.weight", .{layer}) orelse return error.MissingTensor;
                const up_exps = lookup(bundle, "blk.{d}.ffn_up_exps.weight", .{layer}) orelse return error.MissingTensor;
                const down_exps = lookup(bundle, "blk.{d}.ffn_down_exps.weight", .{layer}) orelse return error.MissingTensor;
                try moeFfn(a, normed, router, gate_exps, up_exps, down_exps, config, residual, layer, null);
            } else {
                const fc_w = lookup2(bundle, "blocks.{d}.mlp.fc.weight", "blk.{d}.ffn_up.weight", .{layer}) orelse return error.MissingTensor;
                const proj_w = lookup2(bundle, "blocks.{d}.mlp.proj.weight", "blk.{d}.ffn_down.weight", .{layer}) orelse return error.MissingTensor;
                if (lookup2(bundle, "blocks.{d}.mlp.gate.weight", "blk.{d}.ffn_gate.weight", .{layer})) |gate_w| {
                    linear(normed, gate_w, lookup2(bundle, "blocks.{d}.mlp.gate.bias", "blk.{d}.ffn_gate.bias", .{layer}), gate_buf);
                    linear(normed, fc_w, lookup2(bundle, "blocks.{d}.mlp.fc.bias", "blk.{d}.ffn_up.bias", .{layer}), mlp_hidden);
                    for (mlp_hidden, gate_buf) |*up, g| up.* = silu(g) * up.*;
                } else {
                    linear(normed, fc_w, lookup2(bundle, "blocks.{d}.mlp.fc.bias", "blk.{d}.ffn_up.bias", .{layer}), mlp_hidden);
                    for (mlp_hidden) |*value| value.* = gelu(value.*);
                }
                linear(mlp_hidden, proj_w, lookup2(bundle, "blocks.{d}.mlp.proj.bias", "blk.{d}.ffn_down.bias", .{layer}), residual);
            }
            for (0..d) |i| x[i] += residual[i];

            hooks.hidden(.{ .layer_index = layer, .values = x });
            hooks.layer(.{ .layer_index = layer, .input_dim = d, .output_dim = d }, x);
        }
    }
    cache.len += tokens.len;

    const ln_f = lookup2(bundle, "ln_f.weight", "output_norm.weight", .{}) orelse return error.MissingTensor;
    const ln_f_bias = lookup2(bundle, "ln_f.bias", "output_norm.bias", .{});
    norm(x, ln_f.values, if (ln_f_bias) |b| b.values else null, normed, config.rms_eps);
    const vocab_out = head.shape[0];
    const logits = try allocator.alloc(f32, vocab_out);
    for (0..vocab_out) |o| {
        var sum: f32 = 0;
        for (0..d) |i| sum += head.values[o * d + i] * normed[i];
        logits[o] = sum;
    }
    hooks.logits(logits);
    return logits;
}

pub fn argmax(values: []const f32) usize {
    var best: usize = 0;
    for (values, 0..) |v, i| {
        if (v > values[best]) best = i;
    }
    return best;
}

pub const GenerateResult = struct {
    tokens: []usize,
    passes: usize,
    cached_tokens: usize,
};

pub const Sampling = struct {
    temperature: f32 = 0, // 0 = greedy
    top_k: usize = 0, // 0 = all
    top_p: f32 = 1.0, // nucleus: keep the smallest prefix with mass >= top_p
    min_p: f32 = 0.0, // drop tokens below min_p * max probability
    repetition_penalty: f32 = 1.0, // 1 = off; >1 discourages repeated tokens
    kv_dtype: KvDtype = .f32,
    seed: u64 = 0,

    fn next(state: *u64) f32 {
        state.* +%= 0x9E3779B97F4A7C15;
        var z = state.*;
        z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
        z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
        z ^= z >> 31;
        return @as(f32, @floatFromInt(z >> 40)) / @as(f32, @floatFromInt(@as(u64, 1) << 24));
    }
};

fn lessLogitIndex(ctx: []const f32, a: usize, b: usize) bool {
    return ctx[a] > ctx[b];
}

/// Apply the repetition penalty in place (llama.cpp convention: divide
/// positive logits and multiply negative ones for every seen token).
fn applyRepetitionPenalty(logits: []f32, history: []const usize, penalty: f32) void {
    if (penalty == 1.0) return;
    for (history) |token| {
        if (token >= logits.len) continue;
        const value = logits[token];
        logits[token] = if (value > 0) value / penalty else value * penalty;
    }
}

/// Sample one token: top-k -> min-p -> top-p -> temperature softmax.
fn sampleToken(
    allocator: std.mem.Allocator,
    logits: []const f32,
    sampling: Sampling,
    rng: *u64,
) !usize {
    if (sampling.temperature <= 0) return argmax(logits);

    const order = try allocator.alloc(usize, logits.len);
    defer allocator.free(order);
    for (order, 0..) |*v, i| v.* = i;
    std.mem.sort(usize, order, logits, lessLogitIndex);

    const k = if (sampling.top_k == 0) logits.len else @min(sampling.top_k, logits.len);
    const inv_t = 1.0 / sampling.temperature;
    var max: f32 = -std.math.floatMax(f32);
    for (order[0..k]) |i| max = @max(max, logits[i] * inv_t);

    const weights = try allocator.alloc(f32, k);
    defer allocator.free(weights);
    var sum: f32 = 0;
    for (order[0..k], 0..) |i, j| {
        weights[j] = @exp(logits[i] * inv_t - max);
        sum += weights[j];
    }
    for (weights) |*w| w.* /= sum;

    // min-p: relative to the most likely token.
    var count: usize = k;
    if (sampling.min_p > 0 and k > 0) {
        const threshold = sampling.min_p * weights[0];
        count = 1;
        while (count < k and weights[count] >= threshold) : (count += 1) {}
    }

    // top-p over the (already sorted) prefix.
    if (sampling.top_p < 1.0) {
        var cumulative: f32 = 0;
        var nucleus: usize = 0;
        while (nucleus < count) : (nucleus += 1) {
            cumulative += weights[nucleus];
            if (cumulative >= sampling.top_p) {
                nucleus += 1;
                break;
            }
        }
        count = @max(1, nucleus);
    }

    var kept_sum: f32 = 0;
    for (weights[0..count]) |w| kept_sum += w;
    const draw = Sampling.next(rng) * kept_sum;
    var acc: f32 = 0;
    for (weights[0..count], 0..) |w, j| {
        acc += w;
        if (draw <= acc) return order[j];
    }
    return order[count - 1];
}

/// Greedy generation with a KV cache: the prompt is prefilled once and each
/// new token reuses all previous keys/values.
pub fn generate(
    allocator: std.mem.Allocator,
    bundle: *wsp.Bundle,
    prompt: []const usize,
    n_new: usize,
    max_passes: ?usize,
    sampling: Sampling,
) !GenerateResult {
    if (prompt.len == 0) return error.EmptyInput;
    if (max_passes) |limit| {
        if (1 + n_new > limit) return error.BudgetExceeded;
    }
    const config = try inferConfig(allocator, bundle);
    var cache = try KvCache.initWithDtype(allocator, config, prompt.len + n_new, sampling.kv_dtype);
    defer cache.deinit();

    var generated = std.ArrayList(usize).empty;
    errdefer generated.deinit(allocator);
    var history = std.ArrayList(usize).empty;
    defer history.deinit(allocator);
    try history.appendSlice(allocator, prompt);

    const has_ssm = config.ssm_d_inner > 0;
    var logits = if (has_ssm)
        try forwardLogits(allocator, bundle, prompt, config, .{})
    else
        try forwardIncremental(allocator, bundle, config, &cache, prompt, .{});
    defer allocator.free(logits);
    var rng: u64 = sampling.seed;
    var step: usize = 0;
    while (step < n_new) : (step += 1) {
        const penalized = try allocator.dupe(f32, logits);
        defer allocator.free(penalized);
        applyRepetitionPenalty(penalized, history.items, sampling.repetition_penalty);
        const next = try sampleToken(allocator, penalized, sampling, &rng);
        try generated.append(allocator, next);
        try history.append(allocator, next);
        if (step + 1 < n_new) {
            allocator.free(logits);
            if (has_ssm) {
                logits = try forwardLogits(allocator, bundle, history.items, config, .{});
            } else {
                const one = [_]usize{next};
                logits = try forwardIncremental(allocator, bundle, config, &cache, &one, .{});
            }
        }
    }
    return .{
        .tokens = try generated.toOwnedSlice(allocator),
        .passes = 1 + n_new,
        .cached_tokens = prompt.len,
    };
}

test "sampling filters: greedy, top-p and min-p" {
    const allocator = std.testing.allocator;
    const logits = [_]f32{ 0.1, 3.0, 1.5, -1.0 };
    var rng: u64 = 42;
    try std.testing.expectEqual(@as(usize, 1), try sampleToken(allocator, &logits, .{ .temperature = 0 }, &rng));
    try std.testing.expectEqual(@as(usize, 1), try sampleToken(allocator, &logits, .{ .temperature = 1, .top_p = 0.5 }, &rng));
    try std.testing.expectEqual(@as(usize, 1), try sampleToken(allocator, &logits, .{ .temperature = 1, .min_p = 1.0 }, &rng));
    try std.testing.expectEqual(@as(usize, 1), try sampleToken(allocator, &logits, .{ .temperature = 1, .top_k = 1 }, &rng));
}

test "repetition penalty pushes seen tokens down" {
    var logits = [_]f32{ 1.0, 1.2 };
    applyRepetitionPenalty(&logits, &[_]usize{1}, 10.0);
    try std.testing.expect(logits[1] < logits[0]);
}

test "sampling is deterministic per seed" {
    const allocator = std.testing.allocator;
    const logits = [_]f32{ 0.2, 0.1, 0.0, 0.05 };
    var a: u64 = 7;
    var b: u64 = 7;
    for (0..20) |_| {
        const x = try sampleToken(allocator, &logits, .{ .temperature = 1.0 }, &a);
        const y = try sampleToken(allocator, &logits, .{ .temperature = 1.0 }, &b);
        try std.testing.expectEqual(x, y);
    }
}

test "sampling is roughly uniform on equal logits" {
    const allocator = std.testing.allocator;
    const logits = [_]f32{ 0, 0 };
    var rng: u64 = 123;
    var counts = [_]usize{ 0, 0 };
    for (0..2000) |_| counts[try sampleToken(allocator, &logits, .{ .temperature = 1.0 }, &rng)] += 1;
    try std.testing.expect(counts[0] > 800 and counts[0] < 1200);
}

test "paged KV cache allocates on demand, truncates and releases" {
    const allocator = std.testing.allocator;
    const config = Config{
        .n_layer = 2,
        .n_head = 2,
        .n_head_kv = 2,
        .n_embd = 8,
        .n_ctx = 1024,
        .vocab = 16,
        .n_ff = 16,
        .head_dim = 4,
    };
    var cache = try KvCache.init(allocator, config, 1024);
    defer cache.deinit();

    try std.testing.expectEqual(@as(usize, 0), cache.allocatedBytes());
    try cache.ensure(20);
    // 20 positions -> 2 blocks of 16 per layer.
    try std.testing.expectEqual(@as(usize, 2 * 2 * 16 * 8 * 4 * 2), cache.allocatedBytes());
    try std.testing.expect(cache.allocatedBytes() < 1024 * 2 * 8 * 4 * 2);

    cache.len = 20;
    for (cache.kAt(0, 19), 0..) |*value, i| value.* = @floatFromInt(i);
    try std.testing.expectEqual(@as(f32, 3), cache.kAt(0, 19)[3]);

    cache.truncate(5);
    try std.testing.expectEqual(@as(usize, 1 * 2 * 16 * 8 * 4 * 2), cache.allocatedBytes());
    cache.release();
    try std.testing.expectEqual(@as(usize, 0), cache.allocatedBytes());
    try std.testing.expectEqual(@as(usize, 0), cache.len);
}

test "q8_0 KV cache halves memory and roundtrips values" {
    const allocator = std.testing.allocator;
    const config = Config{
        .n_layer = 2,
        .n_head = 2,
        .n_head_kv = 2,
        .n_embd = 8,
        .n_ctx = 256,
        .vocab = 16,
        .n_ff = 16,
        .head_dim = 4,
    };
    var f32_cache = try KvCache.init(allocator, config, 256);
    defer f32_cache.deinit();
    var q8_cache = try KvCache.initWithDtype(allocator, config, 256, .q8_0);
    defer q8_cache.deinit();

    try f32_cache.ensure(32);
    try q8_cache.ensure(32);
    try std.testing.expect(q8_cache.allocatedBytes() <= f32_cache.allocatedBytes() / 2);

    var k: [8]f32 = undefined;
    var v: [8]f32 = undefined;
    for (&k, 0..) |*x, i| x.* = @as(f32, @floatFromInt(i)) * 0.3 - 0.5;
    for (&v, 0..) |*x, i| x.* = @as(f32, @floatFromInt(i)) * -0.2 + 0.7;
    q8_cache.store(0, 5, &k, &v);
    for (k, q8_cache.kAt(0, 5)) |original, restored| {
        try std.testing.expectApproxEqAbs(original, restored, 0.01);
    }
    for (v, q8_cache.vAt(0, 5)) |original, restored| {
        try std.testing.expectApproxEqAbs(original, restored, 0.01);
    }
}

/// One entry of a logit-lens readout.
pub const LensTop = struct { index: usize, logit: f32 };

/// Project a hidden state through the final norm and the output head.
/// Returns the top-k token indices by logit.
pub fn logitLens(
    allocator: std.mem.Allocator,
    bundle: *wsp.Bundle,
    config: Config,
    hidden: []const f32,
    top_k: usize,
) ![]LensTop {
    const d = config.n_embd;
    if (hidden.len != d) return error.InvalidTensorShape;
    const norm_w = lookup2(bundle, "ln_f.weight", "output_norm.weight", .{}) orelse return error.MissingTensor;
    const norm_b = lookup2(bundle, "ln_f.bias", "output_norm.bias", .{});
    const head = lookup2(bundle, "head.weight", "output.weight", .{}) orelse
        lookup2(bundle, "tok_emb.weight", "token_embd.weight", .{}) orelse return error.MissingTensor;

    const normed = try allocator.alloc(f32, d);
    defer allocator.free(normed);
    norm(hidden, norm_w.values, if (norm_b) |b| b.values else null, normed, config.rms_eps);

    const vocab = head.shape[0];
    const logits = try allocator.alloc(f32, vocab);
    defer allocator.free(logits);
    for (0..vocab) |o| {
        var sum: f32 = 0;
        for (0..d) |i| sum += head.values[o * d + i] * normed[i];
        logits[o] = sum;
    }

    const order = try allocator.alloc(usize, vocab);
    defer allocator.free(order);
    for (order, 0..) |*v, i| v.* = i;
    std.mem.sort(usize, order, logits, lessLogitIndex);

    const k = @min(top_k, vocab);
    const out = try allocator.alloc(LensTop, k);
    for (0..k) |i| out[i] = .{ .index = order[i], .logit = logits[order[i]] };
    return out;
}

test "logit lens projects a hidden state through the head" {
    const allocator = std.testing.allocator;
    var bundle = wsp.Bundle.init(allocator, "lens");
    defer bundle.deinit();
    try bundle.tensors.append(allocator, .{
        .name = try allocator.dupe(u8, "tok_emb.weight"),
        .shape = try allocator.dupe(usize, &[_]usize{ 4, 2 }),
        .dtype = try allocator.dupe(u8, "float32"),
        .values = try allocator.dupe(f32, &[_]f32{ 1, 0, 0, 1, 1, 1, 0.5, 0.5 }),
    });
    try bundle.tensors.append(allocator, .{
        .name = try allocator.dupe(u8, "ln_f.weight"),
        .shape = try allocator.dupe(usize, &[_]usize{2}),
        .dtype = try allocator.dupe(u8, "float32"),
        .values = try allocator.dupe(f32, &[_]f32{ 1, 1 }),
    });
    const config = Config{
        .n_layer = 1,
        .n_head = 1,
        .n_head_kv = 1,
        .n_embd = 2,
        .n_ctx = 8,
        .vocab = 4,
        .n_ff = 4,
        .head_dim = 2,
    };
    const top = try logitLens(allocator, &bundle, config, &[_]f32{ 2, 1 }, 2);
    defer allocator.free(top);
    try std.testing.expectEqual(@as(usize, 2), top[0].index); // [2,1,3,1.5]
    try std.testing.expectEqual(@as(usize, 0), top[1].index);
}

pub const EmbeddingJacobian = struct {
    matrix: []f32,
    outputs: []usize,
    rows: usize,
    cols: usize,
    passes: usize,
};

/// Jacobian of the top-k output logits with respect to the last token's
/// embedding, computed by central finite differences.
pub fn jacobianLastEmbedding(
    allocator: std.mem.Allocator,
    bundle: *wsp.Bundle,
    tokens: []const usize,
    config: Config,
    top_outputs: usize,
    max_passes: ?usize,
    dim: usize,
) !EmbeddingJacobian {
    const eps: f32 = 1e-3;
    const cols = @min(@max(1, dim), config.n_embd);
    const passes = 1 + 2 * cols;
    if (max_passes) |limit| {
        if (passes > limit) return error.BudgetExceeded;
    }

    const base = try forwardLogitsPerturbed(allocator, bundle, tokens, config, .{}, null);
    defer allocator.free(base);

    const order = try allocator.alloc(usize, base.len);
    defer allocator.free(order);
    for (order, 0..) |*v, i| v.* = i;
    std.mem.sort(usize, order, base, lessLogitIndex);
    const rows = @min(top_outputs, base.len);
    const outputs = try allocator.dupe(usize, order[0..rows]);

    const matrix = try allocator.alloc(f32, rows * cols);
    // The perturbation vector always spans the full embedding; only the
    // first `cols` coordinates are explored.
    const delta = try allocator.alloc(f32, config.n_embd);
    defer allocator.free(delta);
    @memset(delta, 0);
    for (0..cols) |c| {
        delta[c] = eps;
        const plus = try forwardLogitsPerturbed(allocator, bundle, tokens, config, .{}, delta);
        defer allocator.free(plus);
        delta[c] = -eps;
        const minus = try forwardLogitsPerturbed(allocator, bundle, tokens, config, .{}, delta);
        defer allocator.free(minus);
        delta[c] = 0;
        for (0..rows) |r| {
            matrix[r * cols + c] = (plus[outputs[r]] - minus[outputs[r]]) / (2 * eps);
        }
    }
    return .{ .matrix = matrix, .outputs = outputs, .rows = rows, .cols = cols, .passes = passes };
}

// ---------------------------------------------------------------------------
// Unit tests for transformer building blocks (RoPE, RMSNorm, SwiGLU, GQA)
// ---------------------------------------------------------------------------

fn addTestTensor(bundle: *wsp.Bundle, name: []const u8, shape: []const usize, values: []const f32) !void {
    const allocator = bundle.allocator;
    try bundle.tensors.append(allocator, .{
        .name = try allocator.dupe(u8, name),
        .shape = try allocator.dupe(usize, shape),
        .dtype = try allocator.dupe(u8, "float32"),
        .values = try allocator.dupe(f32, values),
    });
}

test "rope is identity at position 0 and preserves norms" {
    const original = [_]f32{ 0.3, -0.7, 1.1, 0.2, -0.4, 0.9, 0.5, -0.1 };
    var at_zero = original;
    applyRope(&at_zero, 0, 4, 2, 10000.0, 0);
    for (original, at_zero) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-6);

    var rotated = original;
    applyRope(&rotated, 7, 4, 2, 10000.0, 0);
    var before: f64 = 0;
    var after: f64 = 0;
    for (original) |x| before += @as(f64, x) * x;
    for (rotated) |x| after += @as(f64, x) * x;
    try std.testing.expectApproxEqAbs(@sqrt(before), @sqrt(after), 1e-5);
}

test "rope rotates each pair by theta^(-2i/d)" {
    var v = [_]f32{ 1, 0, 0, 0 };
    applyRope(&v, 1, 4, 1, 10000.0, 0);
    // i=0: freq = 1, angle = 1; pair (0,2) rotates by (cos 1, sin 1).
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(@cos(1.0))), v[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(@sin(1.0))), v[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0), v[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0), v[3], 1e-6);

    // Second head is rotated independently, same formula.
    var two = [_]f32{ 0, 0, 0, 0, 1, 0, 0, 0 };
    applyRope(&two, 1, 4, 2, 10000.0, 0);
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(@cos(1.0))), two[4], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(@sin(1.0))), two[6], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0), two[5], 1e-6);
}

test "rope dot product depends only on relative position" {
    const q0 = [_]f32{ 0.4, -0.2, 1.0, 0.3 };
    const k0 = [_]f32{ 0.9, 0.1, -0.5, 0.6 };

    var qa = q0;
    var ka = k0;
    applyRope(&qa, 3, 4, 1, 10000.0, 0);
    applyRope(&ka, 7, 4, 1, 10000.0, 0);
    var dot_a: f32 = 0;
    for (qa, ka) |a, b| dot_a += a * b;

    // Shift both positions by the same offset: dot product is unchanged.
    var qb = q0;
    var kb = k0;
    applyRope(&qb, 11, 4, 1, 10000.0, 0);
    applyRope(&kb, 15, 4, 1, 10000.0, 0);
    var dot_b: f32 = 0;
    for (qb, kb) |a, b| dot_b += a * b;
    try std.testing.expectApproxEqAbs(dot_a, dot_b, 1e-5);

    // A different relative distance changes the dot product.
    var kc = k0;
    applyRope(&kc, 8, 4, 1, 10000.0, 0);
    var dot_c: f32 = 0;
    for (qa, kc) |a, b| dot_c += a * b;
    try std.testing.expect(@abs(dot_a - dot_c) > 1e-3);
}

test "rms norm matches the formula, is scale invariant and normalizes rms" {
    const x = [_]f32{ 1, 2, -1, 0.5 };
    const weight = [_]f32{ 1, 1.5, 0.5, 2 };
    const eps: f32 = 1e-6;
    var out: [4]f32 = undefined;
    rmsNorm(&x, &weight, &out, eps);

    var sum_sq: f64 = 0;
    for (x) |v| sum_sq += @as(f64, v) * v;
    const inv = 1.0 / @sqrt(sum_sq / 4.0 + eps);
    for (x, weight, out) |a, w, got| {
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(@as(f64, a) * inv * w)), got, 1e-5);
    }

    // Scaling the input does not change the normalized output.
    const scaled = [_]f32{ 4, 8, -4, 2 };
    var out_scaled: [4]f32 = undefined;
    rmsNorm(&scaled, &weight, &out_scaled, eps);
    for (out, out_scaled) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-5);

    // With unit weights the output RMS is ~1.
    const ones = [_]f32{ 1, 1, 1, 1 };
    var normalized: [4]f32 = undefined;
    rmsNorm(&x, &ones, &normalized, eps);
    var norm_sq: f64 = 0;
    for (normalized) |v| norm_sq += @as(f64, v) * v;
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(@sqrt(norm_sq / 4.0))), 1.0, 1e-4);
}

test "silu and gelu match reference values" {
    try std.testing.expectApproxEqAbs(@as(f32, 0), silu(0), 1e-7);
    try std.testing.expectApproxEqAbs(@as(f32, 0.7310586), silu(1), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -0.2689414), silu(-1), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0), gelu(0), 1e-7);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8413447), gelu(1), 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, -0.1586553), gelu(-1), 1e-5);
}

test "swiglu mlp applies silu(gate(x)) * up(x) before down projection" {
    const allocator = std.testing.allocator;
    const d = 2;
    const ff = 2;
    const config = Config{
        .n_layer = 1,
        .n_head = 1,
        .n_head_kv = 1,
        .n_embd = d,
        .n_ctx = 8,
        .vocab = 2,
        .n_ff = ff,
        .head_dim = 2,
        .rms_eps = 1e-6,
    };
    const identity = [_]f32{ 1, 0, 0, 1 };
    const zeros_qkv: [12]f32 = @splat(0);
    const zeros_out: [4]f32 = @splat(0);
    const unit = [_]f32{ 1, 1 };
    const emb = [_]f32{ 1, 0.5, 0, 1 };

    var bundle = wsp.Bundle.init(allocator, "swiglu");
    defer bundle.deinit();
    try addTestTensor(&bundle, "tok_emb.weight", &.{ 2, 2 }, &emb);
    try addTestTensor(&bundle, "blocks.0.ln1.weight", &.{2}, &unit);
    try addTestTensor(&bundle, "blocks.0.attn.qkv.weight", &.{ 6, 2 }, &zeros_qkv);
    try addTestTensor(&bundle, "blocks.0.attn.out.weight", &.{ 2, 2 }, &zeros_out);
    try addTestTensor(&bundle, "blocks.0.ln2.weight", &.{2}, &unit);
    try addTestTensor(&bundle, "blocks.0.mlp.gate.weight", &.{ ff, d }, &identity);
    try addTestTensor(&bundle, "blocks.0.mlp.fc.weight", &.{ ff, d }, &identity);
    try addTestTensor(&bundle, "blocks.0.mlp.proj.weight", &.{ d, ff }, &identity);
    try addTestTensor(&bundle, "ln_f.weight", &.{2}, &unit);
    try addTestTensor(&bundle, "head.weight", &.{ 2, 2 }, &identity);

    const logits = try forwardLogits(allocator, &bundle, &[_]usize{0}, config, .{});
    defer allocator.free(logits);

    // Attention is all zeros, so hidden stays at the token embedding until the MLP.
    const eps: f64 = config.rms_eps;
    const inv1 = 1.0 / @sqrt((1.0 * 1.0 + 0.5 * 0.5) / 2.0 + eps);
    const normed = [2]f64{ 1.0 * inv1, 0.5 * inv1 };
    var hidden: [2]f64 = undefined;
    for (0..2) |i| {
        const s = normed[i] / (1.0 + @exp(-normed[i]));
        // gate = up = normed; SwiGLU: silu(gate) * up, then identity down projection.
        hidden[i] = @as(f64, if (i == 0) @as(f32, 1) else @as(f32, 0.5)) + s * normed[i];
    }
    const inv_final = 1.0 / @sqrt((hidden[0] * hidden[0] + hidden[1] * hidden[1]) / 2.0 + eps);
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(hidden[0] * inv_final)), logits[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(hidden[1] * inv_final)), logits[1], 1e-4);

    // silu(0)=0: a zero gate removes the MLP update entirely.
    var bundle_off = wsp.Bundle.init(allocator, "swiglu-off");
    defer bundle_off.deinit();
    try addTestTensor(&bundle_off, "tok_emb.weight", &.{ 2, 2 }, &emb);
    try addTestTensor(&bundle_off, "blocks.0.ln1.weight", &.{2}, &unit);
    try addTestTensor(&bundle_off, "blocks.0.attn.qkv.weight", &.{ 6, 2 }, &zeros_qkv);
    try addTestTensor(&bundle_off, "blocks.0.attn.out.weight", &.{ 2, 2 }, &zeros_out);
    try addTestTensor(&bundle_off, "blocks.0.ln2.weight", &.{2}, &unit);
    try addTestTensor(&bundle_off, "blocks.0.mlp.gate.weight", &.{ ff, d }, &zeros_out);
    try addTestTensor(&bundle_off, "blocks.0.mlp.fc.weight", &.{ ff, d }, &identity);
    try addTestTensor(&bundle_off, "blocks.0.mlp.proj.weight", &.{ d, ff }, &identity);
    try addTestTensor(&bundle_off, "ln_f.weight", &.{2}, &unit);
    try addTestTensor(&bundle_off, "head.weight", &.{ 2, 2 }, &identity);
    const logits_off = try forwardLogits(allocator, &bundle_off, &[_]usize{0}, config, .{});
    defer allocator.free(logits_off);
    // Hidden [1, 0.5] passed through the final RMSNorm unchanged (unit weights).
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(1.0 * inv1)), logits_off[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(0.5 * inv1)), logits_off[1], 1e-4);
    try std.testing.expect(@abs(logits_off[0] - logits[0]) > 1e-3);
    try std.testing.expect(@abs(logits_off[1] - logits[1]) > 1e-4);
}

fn fillDeterministic(values: []f32, seed: u32) void {
    var state: u32 = seed;
    for (values) |*v| {
        state = state *% 1664525 +% 1013904223;
        const unit = @as(f32, @floatFromInt(state >> 8)) / 16777216.0;
        v.* = unit - 0.5;
    }
}

test "gqa matches mha when kv heads are duplicated" {
    const allocator = std.testing.allocator;
    const d = 4;
    const heads = 2;
    const head_dim = 2;
    const ff = 4;
    const vocab = 3;
    const q_dim = heads * head_dim;
    const kv_dim = head_dim;

    var values: [72]f32 = undefined;
    fillDeterministic(values[0..72], 7);
    const tok_emb = values[0..24]; // 3 x 4
    const qkv_gqa = values[24..56]; // 8 x 4
    const out_w = values[56..72]; // 4 x 4
    var more: [48]f32 = undefined;
    fillDeterministic(&more, 11);
    const ln1 = more[0..4];
    const ln2 = more[4..8];
    const ln_f = more[8..12];
    const gate = more[12..28]; // 4 x 4
    const fc = more[28..44]; // 4 x 4
    var proj_buf: [16]f32 = undefined;
    fillDeterministic(&proj_buf, 19);
    const proj = proj_buf[0..16];
    var head_buf: [12]f32 = undefined;
    fillDeterministic(&head_buf, 23);
    const head = head_buf[0..12]; // 3 x 4

    const config_gqa = Config{
        .n_layer = 1,
        .n_head = heads,
        .n_head_kv = 1,
        .n_embd = d,
        .n_ctx = 8,
        .vocab = vocab,
        .n_ff = ff,
        .head_dim = head_dim,
    };

    // GQA bundle: fused qkv layout [q(4) | k(2) | v(2)].
    var gqa = wsp.Bundle.init(allocator, "gqa");
    defer gqa.deinit();
    try addTestTensor(&gqa, "tok_emb.weight", &.{ vocab, d }, tok_emb);
    try addTestTensor(&gqa, "blocks.0.ln1.weight", &.{d}, ln1[0..4]);
    try addTestTensor(&gqa, "blocks.0.attn.qkv.weight", &.{ q_dim + 2 * kv_dim, d }, qkv_gqa);
    try addTestTensor(&gqa, "blocks.0.attn.out.weight", &.{ d, q_dim }, out_w[0..16]);
    try addTestTensor(&gqa, "blocks.0.ln2.weight", &.{d}, ln2[0..4]);
    try addTestTensor(&gqa, "blocks.0.mlp.gate.weight", &.{ ff, d }, gate[0..16]);
    try addTestTensor(&gqa, "blocks.0.mlp.fc.weight", &.{ ff, d }, fc[0..16]);
    try addTestTensor(&gqa, "blocks.0.mlp.proj.weight", &.{ d, ff }, proj[0..16]);
    try addTestTensor(&gqa, "ln_f.weight", &.{d}, ln_f[0..4]);
    try addTestTensor(&gqa, "head.weight", &.{ vocab, d }, head[0..12]);

    // MHA bundle: same weights, K/V heads duplicated for each query head.
    var mha_qkv: [12 * 4]f32 = undefined;
    @memcpy(mha_qkv[0..16], qkv_gqa[0..16]); // q
    @memcpy(mha_qkv[16..24], qkv_gqa[16..24]); // k head 0
    @memcpy(mha_qkv[24..32], qkv_gqa[16..24]); // k head 1 = copy of head 0
    @memcpy(mha_qkv[32..40], qkv_gqa[24..32]); // v head 0
    @memcpy(mha_qkv[40..48], qkv_gqa[24..32]); // v head 1 = copy of head 0

    var mha = wsp.Bundle.init(allocator, "mha");
    defer mha.deinit();
    try addTestTensor(&mha, "tok_emb.weight", &.{ vocab, d }, tok_emb);
    try addTestTensor(&mha, "blocks.0.ln1.weight", &.{d}, ln1[0..4]);
    try addTestTensor(&mha, "blocks.0.attn.qkv.weight", &.{ q_dim + 2 * heads * head_dim, d }, &mha_qkv);
    try addTestTensor(&mha, "blocks.0.attn.out.weight", &.{ d, q_dim }, out_w[0..16]);
    try addTestTensor(&mha, "blocks.0.ln2.weight", &.{d}, ln2[0..4]);
    try addTestTensor(&mha, "blocks.0.mlp.gate.weight", &.{ ff, d }, gate[0..16]);
    try addTestTensor(&mha, "blocks.0.mlp.fc.weight", &.{ ff, d }, fc[0..16]);
    try addTestTensor(&mha, "blocks.0.mlp.proj.weight", &.{ d, ff }, proj[0..16]);
    try addTestTensor(&mha, "ln_f.weight", &.{d}, ln_f[0..4]);
    try addTestTensor(&mha, "head.weight", &.{ vocab, d }, head[0..12]);

    const config_mha = Config{
        .n_layer = 1,
        .n_head = heads,
        .n_head_kv = heads,
        .n_embd = d,
        .n_ctx = 8,
        .vocab = vocab,
        .n_ff = ff,
        .head_dim = head_dim,
    };
    const tokens = [_]usize{ 0, 2, 1 };
    const logits_gqa = try forwardLogits(allocator, &gqa, &tokens, config_gqa, .{});
    defer allocator.free(logits_gqa);
    const logits_mha = try forwardLogits(allocator, &mha, &tokens, config_mha, .{});
    defer allocator.free(logits_mha);
    for (logits_gqa, logits_mha) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-5);

    // And the logits are not trivially constant across tokens.
    try std.testing.expect(@abs(logits_gqa[0] - logits_gqa[1]) > 1e-4);
}

test "inferConfig reads GQA metadata and rejects incompatible head counts" {
    const allocator = std.testing.allocator;
    var bundle = wsp.Bundle.init(allocator, "cfg");
    defer bundle.deinit();
    const zeros_qkv: [16]f32 = @splat(0);
    try addTestTensor(&bundle, "tok_emb.weight", &.{ 2, 4 }, &.{ 1, 0, 0, 0, 0, 1, 0, 0 });
    try addTestTensor(&bundle, "blocks.0.attn.qkv.weight", &.{ 8, 4 }, &zeros_qkv);
    try bundle.meta.put("n_head", 4);
    try bundle.meta.put("n_head_kv", 2);
    const cfg = try inferConfig(allocator, &bundle);
    try std.testing.expectEqual(@as(usize, 4), cfg.n_head);
    try std.testing.expectEqual(@as(usize, 2), cfg.n_head_kv);
    try std.testing.expectEqual(@as(usize, 1), cfg.head_dim);

    try bundle.meta.put("n_head", 3);
    try bundle.meta.put("n_head_kv", 2);
    try std.testing.expectError(error.InvalidHeadCount, inferConfig(allocator, &bundle));
}
