const std = @import("std");
const unicode = @import("unicode.zig");

/// Ids de los tokens estructurales de Whisper.
///
/// Salen de LEER `tokenizer.json` de whisper-large-v3-turbo, no de la
/// documentacion de Whisper, que describe otro checkpoint y por tanto otro
/// reparto. Lo medido en este modelo:
/// - `eos` = 50257 es `<|endoftext|>`, como en Whisper original.
/// - `sot` = 50258, `notimestamps` = 50364, `translate` = 50359,
///   `transcribe` = 50360.
/// - Los tokens de idioma van de 50259 a 50358; los de tiempo de 50364 a 51865.
pub const whisper = struct {
    pub const eos: u32 = 50257;
    pub const sot: u32 = 50258;
    pub const lang_first: u32 = 50259;
    pub const lang_last: u32 = 50358;
    pub const translate: u32 = 50359;
    pub const transcribe: u32 = 50360;
    pub const no_timestamps: u32 = 50364;
    pub const time_first: u32 = 50364;
    pub const time_last: u32 = 51865;
};

/// BPE Tokenizer — Implementación limpia del algoritmo Byte-Pair Encoding
/// Compatible con formatos tipo GPT-2 / Llama tokenizer.json simplificado
///
/// No depende de librerías externas. Soporta:
/// - Vocabulario con merges BPE
/// - Pre-tokenización por regex (GPT-2 style)
/// - Post-procesado: añadir BOS/EOS tokens
/// - Encoding/decoding con manejo de unk
pub const BPETokenizer = struct {
    allocator: std.mem.Allocator,
    /// "gpt2", "llama", "qwen2", ... (para pre-tokenización específica)
    model: []const u8,
    /// true si `model` fue allocado por `load` (y hay que liberarlo).
    model_owned: bool = false,
    vocab: std.StringHashMap(u32), // token_str -> id
    vocab_inv: std.AutoHashMap(u32, []const u8), // id -> token_str
    merges: std.ArrayList(MergePair),
    unk_token: u32,
    bos_token: ?u32,
    eos_token: ?u32,
    pad_token: ?u32,
    add_bos: bool,
    add_eos: bool,
    /// Tokens especiales (added_tokens cuyo contenido empieza por '<') que NO
    /// deben partirse por BPE: se emiten como un único id. Mapa content->id.
    special_tokens: std.StringHashMap(u32),
    /// Tipos por id del GGUF (tokenizer.ggml.token_type): 1=NORMAL, 3=CONTROL,
    /// 4=USER_DEFINED… Es lo que distingue un especial real (' thinking') de un
    /// token normal con texto parecido. null = sin metadatos (heurística).
    token_types: ?[]i32 = null,

    const Self = @This();

    pub const MergePair = struct {
        left: []const u8,
        right: []const u8,
        priority: u32, // índice en el archivo de merges (menor = prioridad alta)
    };

    pub const EncodeOptions = struct {
        /// null (default) = usar la política del tokenizer (self.add_bos,
        /// espejo de llama-vocab.cpp: pre llama3-like ⇒ true). true/false
        /// explícitos la sobreescriben.
        add_bos: ?bool = null,
        add_eos: bool = false,
    };

    /// Inicializar tokenizer vacío
    pub fn init(allocator: std.mem.Allocator) Self {
        return .{
            .allocator = allocator,
            .model = "gpt2",
            .vocab = std.StringHashMap(u32).init(allocator),
            .vocab_inv = std.AutoHashMap(u32, []const u8).init(allocator),
            .merges = .empty,
            .unk_token = 0,
            .bos_token = null,
            .eos_token = null,
            .pad_token = null,
            .add_bos = false,
            .add_eos = false,
            .special_tokens = std.StringHashMap(u32).init(allocator),
        };
    }

    /// Construir un tokenizer a partir de un tokenizer GGUF embebido (D2).
    /// Los tokens/merges se duplican (ownership propio).
    pub fn deinit(self: *Self) void {
        if (self.model_owned) self.allocator.free(self.model);
        var vocab_iter = self.vocab.iterator();
        while (vocab_iter.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
        }
        var sp_iter = self.special_tokens.iterator();
        while (sp_iter.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
        }
        self.special_tokens.deinit();
        if (self.token_types) |tt| self.allocator.free(tt);
        self.vocab.deinit();

        var inv_iter = self.vocab_inv.iterator();
        while (inv_iter.next()) |entry| {
            self.allocator.free(entry.value_ptr.*);
        }
        self.vocab_inv.deinit();

        for (self.merges.items) |merge| {
            self.allocator.free(merge.left);
            self.allocator.free(merge.right);
        }
        self.merges.deinit(self.allocator);
    }

    /// Guarda el tokenizer en un fichero binario (cache) para evitar reconstruirlo.
    pub fn save(self: *const Self, io: std.Io, path: []const u8) !void {
        const dir = std.Io.Dir.cwd();
        const f = try dir.createFile(io, path, .{ .truncate = true });
        defer f.close(io);
        var buf: [4096]u8 = undefined;
        var w = f.writer(io, &buf);
        const writer = &w.interface;
        try writer.writeAll("BPECACHE\x01");
        // model
        try writer.writeInt(u64, self.model.len, .little);
        try writer.writeAll(self.model);
        // scalars
        try writer.writeInt(u32, self.unk_token, .little);
        try writer.writeByte(if (self.bos_token != null) 1 else 0);
        if (self.bos_token) |v| try writer.writeInt(u32, v, .little);
        try writer.writeByte(if (self.eos_token != null) 1 else 0);
        if (self.eos_token) |v| try writer.writeInt(u32, v, .little);
        try writer.writeByte(if (self.pad_token != null) 1 else 0);
        if (self.pad_token) |v| try writer.writeInt(u32, v, .little);
        try writer.writeByte(if (self.add_bos) 1 else 0);
        try writer.writeByte(if (self.add_eos) 1 else 0);
        // vocab
        try writer.writeInt(u64, self.vocab.count(), .little);
        var vit = self.vocab.iterator();
        while (vit.next()) |entry| {
            try writer.writeInt(u64, entry.key_ptr.*.len, .little);
            try writer.writeAll(entry.key_ptr.*);
            try writer.writeInt(u32, entry.value_ptr.*, .little);
        }
        // merges
        try writer.writeInt(u64, self.merges.items.len, .little);
        for (self.merges.items) |m| {
            try writer.writeInt(u64, m.left.len, .little);
            try writer.writeAll(m.left);
            try writer.writeInt(u64, m.right.len, .little);
            try writer.writeAll(m.right);
            try writer.writeInt(u32, m.priority, .little);
        }
        try writer.flush();
    }

    /// Carga un tokenizer desde un fichero de cache.
    pub fn load(io: std.Io, allocator: std.mem.Allocator, path: []const u8) !Self {
        const dir = std.Io.Dir.cwd();
        const f = try dir.openFile(io, path, .{ .mode = .read_only });
        defer f.close(io);
        var buf: [4096]u8 = undefined;
        var r = f.reader(io, &buf);
        const reader = &r.interface;
        var magic: [9]u8 = undefined;
        try reader.readSliceAll(&magic);
        if (!std.mem.eql(u8, &magic, "BPECACHE\x01")) return error.InvalidCache;
        var tok = Self.init(allocator);
        errdefer tok.deinit();
        // model
        const mlen = try reader.takeInt(u64, .little);
        const model_buf = try allocator.alloc(u8, mlen);
        try reader.readSliceAll(model_buf);
        tok.model = model_buf;
        tok.model_owned = true;
        // scalars
        tok.unk_token = try reader.takeInt(u32, .little);
        if (try reader.takeByte() == 1) tok.bos_token = try reader.takeInt(u32, .little);
        if (try reader.takeByte() == 1) tok.eos_token = try reader.takeInt(u32, .little);
        if (try reader.takeByte() == 1) tok.pad_token = try reader.takeInt(u32, .little);
        tok.add_bos = (try reader.takeByte()) == 1;
        tok.add_eos = (try reader.takeByte()) == 1;
        // vocab
        const vcount = try reader.takeInt(u64, .little);
        var i: usize = 0;
        while (i < vcount) : (i += 1) {
            const klen = try reader.takeInt(u64, .little);
            const kbuf = try allocator.alloc(u8, klen);
            try reader.readSliceAll(kbuf);
            const id = try reader.takeInt(u32, .little);
            try tok.vocab.put(kbuf, id);
            const inv = try allocator.dupe(u8, kbuf);
            try tok.vocab_inv.put(id, inv);
        }
        // merges
        const mcount = try reader.takeInt(u64, .little);
        var j: usize = 0;
        while (j < mcount) : (j += 1) {
            const llen = try reader.takeInt(u64, .little);
            const lbuf = try allocator.alloc(u8, llen);
            try reader.readSliceAll(lbuf);
            const rlen = try reader.takeInt(u64, .little);
            const rbuf = try allocator.alloc(u8, rlen);
            try reader.readSliceAll(rbuf);
            const prio = try reader.takeInt(u32, .little);
            try tok.merges.append(allocator, .{ .left = lbuf, .right = rbuf, .priority = prio });
        }
        return tok;
    }

    /// Añadir token al vocabulario
    pub fn addToken(self: *Self, token_str: []const u8, id: u32) !void {
        const owned_str = try self.allocator.dupe(u8, token_str);
        try self.vocab.put(owned_str, id);

        const owned_inv = try self.allocator.dupe(u8, token_str);
        try self.vocab_inv.put(id, owned_inv);
    }

    /// Añadir merge al ranking
    pub fn addMerge(self: *Self, left: []const u8, right: []const u8, priority: u32) !void {
        const owned_left = try self.allocator.dupe(u8, left);
        const owned_right = try self.allocator.dupe(u8, right);
        try self.merges.append(self.allocator, .{
            .left = owned_left,
            .right = owned_right,
            .priority = priority,
        });
    }

    /// Cargar vocabulario desde un archivo de texto (formato: token
    /// )
    pub fn loadVocabFromText(self: *Self, text: []const u8) !void {
        var lines = std.mem.splitScalar(u8, text, '\n');
        var id: u32 = 0;
        while (lines.next()) |line| {
            const trimmed = std.mem.trim(u8, line, " \r\t");
            if (trimmed.len == 0) continue;
            try self.addToken(trimmed, id);
            id += 1;
        }
    }

    /// Cargar merges desde archivo de texto (formato: left right
    /// )
    pub fn loadMergesFromText(self: *Self, text: []const u8) !void {
        var lines = std.mem.splitScalar(u8, text, '\n');
        var priority: u32 = 0;
        while (lines.next()) |line| {
            const trimmed = std.mem.trim(u8, line, " \r\t");
            if (trimmed.len == 0 or trimmed[0] == '#') continue;

            var parts = std.mem.splitScalar(u8, trimmed, ' ');
            const left = parts.next() orelse continue;
            const right = parts.next() orelse continue;
            try self.addMerge(left, right, priority);
            priority += 1;
        }
    }

    /// Carga un `tokenizer.json` de HuggingFace (formato BPE). Es el formato que
    /// trae Whisper junto al modelo: `model.vocab` (50257 entradas),
    /// `model.merges` (50000 pares como `"Ġ t"`) y `added_tokens` (los 1609
    /// especiales, ids 50257..51865).
    ///
    /// Los `added_tokens` van al MISMO vocab que la base: Whisper numera de forma
    /// continua y el `vocab_size` del modelo (51866) es exactamente
    /// 50257 + 1609, asi que buscarlos en dos tablas separadas haria que un token
    /// especial no estuviera y `encode` lo tirase a `unk`.
    pub fn loadHFJson(self: *Self, json_bytes: []const u8) !void {
        self.model = "whisper";

        const parsed = try std.json.parseFromSlice(std.json.Value, self.allocator, json_bytes, .{});
        defer parsed.deinit();
        const root = parsed.value;

        const model = switch (root) {
            .object => |o| o,
            else => return error.InvalidJson,
        };

        const model_obj = switch (model.get("model") orelse return error.InvalidJson) {
            .object => |o| o,
            else => return error.InvalidJson,
        };

        // vocab: { "token": id, ... }
        const vocab_obj = switch (model_obj.get("vocab") orelse return error.InvalidJson) {
            .object => |o| o,
            else => return error.InvalidJson,
        };
        var it = vocab_obj.iterator();
        while (it.next()) |entry| {
            const id: u32 = switch (entry.value_ptr.*) {
                .integer => |i| if (i < 0) continue else @intCast(i),
                else => continue,
            };
            try self.addToken(entry.key_ptr.*, id);
        }

        // added_tokens: [{ "id": N, "content": "..." }, ...]
        if (model.get("added_tokens")) |added| {
            if (added == .array) {
                for (added.array.items) |tok| {
                    if (tok != .object) continue;
                    const content = tok.object.get("content") orelse continue;
                    if (content != .string) continue;
                    const id_val = tok.object.get("id") orelse continue;
                    if (id_val != .integer) continue;
                    if (id_val.integer < 0) continue;
                    try self.addToken(content.string, @intCast(id_val.integer));
                    // Tokens especiales (marcadores ChatML/tool/think): se
                    // guardan aparte para que `encode` los emita como un único
                    // id en vez de partirlos por BPE.
                    if (content.string.len > 0 and content.string[0] == '<') {
                        const key = try self.allocator.dupe(u8, content.string);
                        try self.special_tokens.put(key, @intCast(id_val.integer));
                    }
                }
            }
        }

        // merges: ["Ġ t", ...] — el orden ES la prioridad.
        const merges_arr = switch (model_obj.get("merges") orelse return error.InvalidJson) {
            .array => |a| a,
            else => return error.InvalidJson,
        };
        var priority: u32 = 0;
        for (merges_arr.items) |m| {
            if (m != .string) continue;
            // "Ġ t" -> left="Ġ", right="t". Se parte por el ULTIMO espacio: los
            // tokens pueden contener espacios en byte-level ('Ġ' es un byte, no
            // un espacio real, pero "Ġ " aparece como token en el vocab).
            const s = m.string;
            const sp = std.mem.lastIndexOfScalar(u8, s, ' ') orelse continue;
            try self.addMerge(s[0..sp], s[sp + 1 ..], priority);
            priority += 1;
        }

        // Tokens estructurales de Whisper en ESTE checkpoint, leidos de
        // `tokenizer.json` (no de la documentacion de Whisper, que es de otro
        // modelo): el fin de secuencia es el token VACIO, porque el
        // `post_processor` termina con el.
        self.bos_token = whisper.sot;
        self.eos_token = whisper.eos;
        self.add_bos = false; // el SOT lo pone quien decodifica, no `encode`
    }

    /// Carga un `tokenizer.json` de HuggingFace en formato Qwen (BPE).
    /// Análogo a `loadHFJson` pero con tokens estructurales de Qwen:
    /// - bos_token = null (Qwen no usa BOS)
    /// - eos_token = el token `Nh` (added_token, id ~248046)
    /// - pad_token = el token `TabControl` (added_token, id ~248044)
    /// - add_bos = false
    pub fn loadQwenJson(self: *Self, json_bytes: []const u8) !void {
        self.model = "qwen2";

        const parsed = try std.json.parseFromSlice(std.json.Value, self.allocator, json_bytes, .{});
        defer parsed.deinit();
        const root = parsed.value;

        const model = switch (root) {
            .object => |o| o,
            else => return error.InvalidJson,
        };

        const model_obj = switch (model.get("model") orelse return error.InvalidJson) {
            .object => |o| o,
            else => return error.InvalidJson,
        };

        // vocab: { "token": id, ... }
        const vocab_obj = switch (model_obj.get("vocab") orelse return error.InvalidJson) {
            .object => |o| o,
            else => return error.InvalidJson,
        };
        var it = vocab_obj.iterator();
        while (it.next()) |entry| {
            const id: u32 = switch (entry.value_ptr.*) {
                .integer => |i| if (i < 0) continue else @intCast(i),
                else => continue,
            };
            try self.addToken(entry.key_ptr.*, id);
        }

        // added_tokens: [{ "id": N, "content": "..." }, ...]
        // Qwen tiene ~230k added_tokens (tokens especiales del circuito).
        if (model.get("added_tokens")) |added| {
            if (added == .array) {
                for (added.array.items) |tok| {
                    if (tok != .object) continue;
                    const content = tok.object.get("content") orelse continue;
                    if (content != .string) continue;
                    const id_val = tok.object.get("id") orelse continue;
                    if (id_val != .integer) continue;
                    if (id_val.integer < 0) continue;
                    try self.addToken(content.string, @intCast(id_val.integer));
                    // Tokens especiales (marcadores ChatML/tool/think): se
                    // guardan aparte para que `encode` los emita como un único
                    // id en vez de partirlos por BPE.
                    if (content.string.len > 0 and content.string[0] == '<') {
                        const key = try self.allocator.dupe(u8, content.string);
                        try self.special_tokens.put(key, @intCast(id_val.integer));
                    }
                }
            }
        }

        // merges: ["Ġ t", ...] o [["Ġ","t"], ...] — el orden ES la prioridad.
        // Hay dos formatos en circulación: el clásico con un solo string y el
        // de tokenizers >= 0.20, que serializa cada merge como par. Aceptar solo
        // el primero deja la lista vacía en silencio y el tokenizador degrada a
        // byte a byte sin dar error.
        const merges_arr = switch (model_obj.get("merges") orelse return error.InvalidJson) {
            .array => |a| a,
            else => return error.InvalidJson,
        };
        var priority: u32 = 0;
        for (merges_arr.items) |m| {
            switch (m) {
                .string => |s| {
                    const sp = std.mem.lastIndexOfScalar(u8, s, ' ') orelse continue;
                    try self.addMerge(s[0..sp], s[sp + 1 ..], priority);
                },
                .array => |pair| {
                    if (pair.items.len != 2) continue;
                    if (pair.items[0] != .string or pair.items[1] != .string) continue;
                    try self.addMerge(pair.items[0].string, pair.items[1].string, priority);
                },
                else => continue,
            }
            priority += 1;
        }

        // Tokens estructurales de Qwen (sin BOS, EOS = token especial final).
        // Buscar eos_token y pad_token en added_tokens por contenido.
        self.bos_token = null;
        self.add_bos = false;
        self.eos_token = null;
        self.pad_token = null;
        if (model.get("added_tokens")) |added| {
            if (added == .array) {
                for (added.array.items) |tok| {
                    if (tok != .object) continue;
                    const content = tok.object.get("content") orelse continue;
                    if (content != .string) continue;
                    const id_val = tok.object.get("id") orelse continue;
                    if (id_val != .integer) continue;
                    if (id_val.integer < 0) continue;
                    // Qwen eos: token con content "Nh" o similar
                    // Qwen pad: token con content "TabControl" o similar
                    // Heurística: el eos es el último added_token con id alto
                    // y el pad es el penúltimo.
                    // Para Qwen3.5, eos=248046, pad=248044.
                    if (id_val.integer == 248046) self.eos_token = @intCast(id_val.integer);
                    if (id_val.integer == 248044) self.pad_token = @intCast(id_val.integer);
                }
            }
        }
        self.unk_token = 0;
    }

    /// Encode: texto -> tokens (byte-level BPE estilo GPT-2/Qwen3.5).
    /// Replica la pre-tokenización Unicode y el byte-encoding de llama.cpp.
    pub fn encode(self: *Self, text: []const u8, options: EncodeOptions) ![]u32 {
        var tokens: std.ArrayList(u32) = .empty;
        errdefer tokens.deinit(self.allocator);

        // 8.3 BOS-parity: default = política del tokenizer (llama3-like ⇒
        // true; llama.cpp inserta BOS en tokenize() vía vocab.add_bos).
        if (options.add_bos orelse self.add_bos) {
            if (self.bos_token) |bos| try tokens.append(self.allocator, bos);
        }

        // Pre-scan de tokens especiales (added_tokens cuyo contenido empieza
        // por '<'): se emiten como un único id en vez de partirse por BPE.
        // El resto se acumula y se codifica con BPE normal.
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(self.allocator);
        var i: usize = 0;
        while (i < text.len) {
            var best_len: usize = 0;
            var best_id: u32 = 0;
            var best_found = false;
            var sp_it = self.special_tokens.iterator();
            while (sp_it.next()) |entry| {
                const key = entry.key_ptr.*;
                if (key.len > best_len and i + key.len <= text.len and
                    std.mem.eql(u8, text[i .. i + key.len], key))
                {
                    best_len = key.len;
                    best_id = entry.value_ptr.*;
                    best_found = true;
                }
            }
            if (best_found) {
                if (buf.items.len > 0) {
                    try self.encodeRegular(buf.items, &tokens);
                    buf.clearRetainingCapacity();
                }
                try tokens.append(self.allocator, best_id);
                i += best_len;
            } else {
                try buf.append(self.allocator, text[i]);
                i += 1;
            }
        }
        if (buf.items.len > 0) {
            try self.encodeRegular(buf.items, &tokens);
        }

        if (options.add_eos) {
            if (self.eos_token) |eos| try tokens.append(self.allocator, eos);
        }

        return tokens.toOwnedSlice(self.allocator);
    }

    pub fn encodeRegular(self: *Self, text: []const u8, tokens: *std.ArrayList(u32)) !void {
        const cpts = try unicode.cptsFromUtf8(text, self.allocator);
        defer self.allocator.free(cpts);
        // Whisper usa el pre-tokenizador GPT-2 (`ByteLevel` con `use_regex`),
        // no el de Qwen3.5: producen segmentaciones distintas y por tanto ids
        // distintos para el mismo texto.
        const words = if (std.mem.eql(u8, self.model, "whisper") or std.mem.eql(u8, self.model, "gpt2"))
            try unicode.splitGpt2(cpts, self.allocator)
        else
            try unicode.splitQwen35(cpts, self.allocator);
        defer self.allocator.free(words);

        for (words) |word| {
            try self.encodeWord(word, tokens);
        }
    }

    fn encodeWord(self: *Self, word: []const u32, tokens: *std.ArrayList(u32)) !void {
        // 1) Byte-encoding GPT-2: el texto (codepoints) → bytes → unicode
        //    de cada byte (bytes_to_unicode), formando la palabra codificada.
        var encoded: std.ArrayList(u8) = .empty;
        defer encoded.deinit(self.allocator);
        var raw_buf: [4]u8 = undefined;
        var enc_buf: [4]u8 = undefined;
        for (word) |cpt| {
            const raw = unicode.cptToUtf8(cpt, &raw_buf);
            for (raw) |byte| {
                const enc = unicode.byteEncodedToken(byte, &enc_buf);
                try encoded.appendSlice(self.allocator, enc);
            }
        }

        // 2) Símbolos iniciales: cada char UTF-8 de la palabra codificada.
        var symbols: std.ArrayList([]const u8) = .empty;
        defer {
            for (symbols.items) |s| self.allocator.free(s);
            symbols.deinit(self.allocator);
        }

        var i: usize = 0;
        while (i < encoded.items.len) {
            const n = try std.unicode.utf8ByteSequenceLength(encoded.items[i]);
            const sym = try self.allocator.dupe(u8, encoded.items[i .. i + n]);
            try symbols.append(self.allocator, sym);
            i += n;
        }

        if (symbols.items.len == 0) return;

        // Aplicar merges BPE
        while (true) {
            var best_merge: ?usize = null;
            var best_priority: u32 = std.math.maxInt(u32);

            for (0..symbols.items.len - 1) |idx| {
                const left = symbols.items[idx];
                const right = symbols.items[idx + 1];

                for (self.merges.items, 0..) |merge, mi| {
                    if (std.mem.eql(u8, merge.left, left) and std.mem.eql(u8, merge.right, right)) {
                        if (merge.priority < best_priority) {
                            best_priority = merge.priority;
                            best_merge = mi;
                        }
                        break;
                    }
                }
            }

            if (best_merge == null) break;

            // Aplicar el mejor merge
            const merge = self.merges.items[best_merge.?];
            var new_symbols: std.ArrayList([]const u8) = .empty;
            errdefer {
                for (new_symbols.items) |s| self.allocator.free(s);
                new_symbols.deinit(self.allocator);
            }

            var ii: usize = 0;
            while (ii < symbols.items.len) {
                if (ii < symbols.items.len - 1 and
                    std.mem.eql(u8, symbols.items[ii], merge.left) and
                    std.mem.eql(u8, symbols.items[ii + 1], merge.right))
                {
                    const merged = try std.fmt.allocPrint(self.allocator, "{s}{s}", .{ symbols.items[ii], symbols.items[ii + 1] });
                    try new_symbols.append(self.allocator, merged);
                    ii += 2;
                } else {
                    const copied = try self.allocator.dupe(u8, symbols.items[ii]);
                    try new_symbols.append(self.allocator, copied);
                    ii += 1;
                }
            }

            // Liberar symbols antiguos
            for (symbols.items) |s| self.allocator.free(s);
            symbols.deinit(self.allocator);
            symbols = new_symbols;
        }

        // Mapear símbolos finales a IDs (con fallback por byte, como llama.cpp)
        for (symbols.items) |sym| {
            if (self.vocab.get(sym)) |id| {
                try tokens.append(self.allocator, id);
            } else {
                var tmp: [4]u8 = undefined;
                for (sym) |byte| {
                    const tok_str = unicode.byteEncodedToken(byte, &tmp);
                    if (self.vocab.get(tok_str)) |bid| try tokens.append(self.allocator, bid);
                }
            }
        }
    }

    pub const DecodeOptions = struct {
        /// true = emite los especiales como texto, como `llama.cpp -sp`.
        /// Default false: CONTROL/USER_DEFINED se suprimen en la salida.
        allow_special: bool = false,
    };

    /// ¿Es un token especial? Con los tipos del GGUF: CONTROL (3) o
    /// USER_DEFINED (4), que es lo que llama.cpp oculta por defecto. Sin
    /// tipos cargados cae a la heurística antigua de forma `<|...|>`.
    pub fn isSpecialToken(self: *const Self, token: u32) bool {
        if (self.token_types) |tt| {
            if (token < tt.len) {
                const t = tt[token];
                return t == 3 or t == 4;
            }
        }
        const str = self.vocab_inv.get(token) orelse return false;
        return isSpecial(str);
    }

    /// Decode: tokens -> texto (invierte bytes_to_unicode), especiales incluidos.
    pub fn decode(self: Self, tokens: []const u32, allocator: std.mem.Allocator) ![]u8 {
        return self.decodeOpts(tokens, allocator, .{ .allow_special = true });
    }

    /// `decode` con política de especiales: por defecto los suprime (un
    /// especial filtrado en la salida es basura plausible, no un error).
    pub fn decodeOpts(self: Self, tokens: []const u32, allocator: std.mem.Allocator, opts: DecodeOptions) ![]u8 {
        var result: std.ArrayList(u8) = .empty;
        errdefer result.deinit(allocator);

        for (tokens) |token| {
            if (!opts.allow_special and self.isSpecialToken(token)) continue;
            if (self.vocab_inv.get(token)) |str| {
                // Tokens especiales (added_tokens): su contenido es texto literal
                // (p.ej. "</tool_call>", "Subview"), NO byte-level BPE. Emitirlo
                // directamente en vez de intentar decodificarlo como bytes.
                if (str.len > 0 and str[0] == '<') {
                    try result.appendSlice(allocator, str);
                } else {
                    var i: usize = 0;
                    while (i < str.len) {
                        const n = std.unicode.utf8ByteSequenceLength(str[i]) catch {
                            i += 1;
                            continue;
                        };
                        if (i + n > str.len) break;
                        const cpt = std.unicode.utf8Decode(str[i .. i + n]) catch {
                            i += n;
                            continue;
                        };
                        if (unicode.unicodeCptToByte(cpt)) |byte| {
                            try result.append(allocator, byte);
                        }
                        i += n;
                    }
                }
            } else {
                try result.appendSlice(allocator, "<unk>");
            }
        }

        return result.toOwnedSlice(allocator);
    }

    /// Igual que `decode`, pero saltando los tokens especiales (los que su
    /// texto empieza por `<|` y acaba en `|>`: `<|endoftext|>`,
    /// `<|startoftranscript|>`, `<|es|>`...). Es el comportamiento por defecto
    /// de HF al decodificar (`skip_special_tokens=True`), y lo que quiere el
    /// CLI de ASR: sin eso, la transcripcion lleva los especiales incrustados
    /// en el texto. Verificado: HF decodifica ' Y asi, mis amersos...' con
    /// exactamente los mismos ids (el español imperfecto es del modelo).
    pub fn decodeText(self: Self, tokens: []const u32, allocator: std.mem.Allocator) ![]u8 {
        var result: std.ArrayList(u8) = .empty;
        errdefer result.deinit(allocator);

        for (tokens) |token| {
            const str = self.vocab_inv.get(token) orelse continue;
            if (isSpecial(str)) continue;
            var i: usize = 0;
            while (i < str.len) {
                const n = std.unicode.utf8ByteSequenceLength(str[i]) catch {
                    i += 1;
                    continue;
                };
                if (i + n > str.len) break;
                const cpt = std.unicode.utf8Decode(str[i .. i + n]) catch {
                    i += n;
                    continue;
                };
                if (unicode.unicodeCptToByte(cpt)) |byte| {
                    try result.append(allocator, byte);
                }
                i += n;
            }
        }

        return result.toOwnedSlice(allocator);
    }

    /// ¿Es un token especial de Whisper? `<|...|>`.
    fn isSpecial(str: []const u8) bool {
        return str.len >= 4 and std.mem.startsWith(u8, str, "<|") and std.mem.endsWith(u8, str, "|>");
    }

    /// Decode un solo token a un buffer stack (sin allocator).
    /// Escribe los bytes decodificados en `buf` y devuelve la longitud escrita.
    /// Devuelve `error.BufferTooSmall` si el token no cabe en `buf`.
    pub fn decodeOne(self: Self, token: u32, buf: []u8) !usize {
        const str = self.vocab_inv.get(token) orelse {
            if (buf.len < 5) return error.BufferTooSmall;
            @memcpy(buf[0..5], "<unk>");
            return 5;
        };

        var out_i: usize = 0;
        var i: usize = 0;
        while (i < str.len) {
            const n = std.unicode.utf8ByteSequenceLength(str[i]) catch {
                i += 1;
                continue;
            };
            if (i + n > str.len) break;
            const cpt = std.unicode.utf8Decode(str[i .. i + n]) catch {
                i += n;
                continue;
            };
            if (unicode.unicodeCptToByte(cpt)) |byte| {
                if (out_i >= buf.len) return error.BufferTooSmall;
                buf[out_i] = byte;
                out_i += 1;
            }
            i += n;
        }
        return out_i;
    }

    /// Crear un tokenizer dummy para tests (vocab de bytes 0-255 + algunos merges)
    pub fn initDummy(allocator: std.mem.Allocator) !Self {
        var tok = Self.init(allocator);

        // Vocabulario: bytes 0-255 como tokens individuales byte-encodificados
        for (0..256) |b| {
            var buf: [4]u8 = undefined;
            const str = unicode.byteEncodedToken(@as(u8, @intCast(b)), &buf);
            try tok.addToken(str, @as(u32, @intCast(b)));
        }

        tok.unk_token = 0;
        tok.bos_token = 256;
        tok.eos_token = 257;
        try tok.addToken("<bos>", 256);
        try tok.addToken("<eos>", 257);

        return tok;
    }
};

// ─── Tests ───

test "bpe init and encode" {
    const allocator = std.testing.allocator;
    var tok = try BPETokenizer.initDummy(allocator);
    defer tok.deinit();

    const text = "ab";
    const tokens = try tok.encode(text, .{});
    defer allocator.free(tokens);

    try std.testing.expect(tokens.len > 0);
}

// 8.3 BOS-parity: encode() default usa la política del tokenizer
// (self.add_bos) — espejo de llama.cpp vocab.add_bos (pre llama3-like).
test "bpe encode bos policy" {
    const allocator = std.testing.allocator;
    var tok = try BPETokenizer.initDummy(allocator);
    defer tok.deinit();

    const text = "ab";

    // Política ON con bos_token: primera posición = BOS.
    tok.add_bos = true;
    tok.bos_token = 7;
    {
        const tokens = try tok.encode(text, .{});
        defer allocator.free(tokens);
        try std.testing.expectEqual(@as(u32, 7), tokens[0]);
    }

    // Override explícito false gana sobre la política.
    {
        const tokens = try tok.encode(text, .{ .add_bos = false });
        defer allocator.free(tokens);
        try std.testing.expect(tokens[0] != 7);
    }
}

test "bpe decode" {
    const allocator = std.testing.allocator;
    var tok = try BPETokenizer.initDummy(allocator);
    defer tok.deinit();

    const tokens = &[_]u32{ 0, 1, 2 };
    const decoded = try tok.decode(tokens, allocator);
    defer allocator.free(decoded);

    try std.testing.expect(decoded.len > 0);
}

test "bpe decodeOne parity vs decode (single token)" {
    const allocator = std.testing.allocator;
    var tok = try BPETokenizer.initDummy(allocator);
    defer tok.deinit();

    // Probar cada token del vocab dummy (bytes 0-255 + BOS/EOS + unk)
    const test_ids = &[_]u32{ 0, 1, 42, 127, 128, 255, 256, 257, 999 };
    for (test_ids) |id| {
        var buf: [256]u8 = undefined;
        const len = tok.decodeOne(id, &buf) catch 0;
        const piece = buf[0..len];

        // Comparar contra decode() de un solo token
        const full = tok.decode(&[_]u32{id}, allocator) catch "";
        defer allocator.free(full);

        try std.testing.expectEqualSlices(u8, full, piece);
    }
}

// F3-ENG-20: un especial USER_DEFINED cuyo texto NO tiene forma `<|...|>`
// (el caso real del 4B: id 248068 ' thinking') se suprime por defecto y
// se emite con allow_special (equivalente a llama.cpp -sp).
test "bpe decodeOpts: suprime especiales por defecto" {
    const allocator = std.testing.allocator;
    var tok = try BPETokenizer.initDummy(allocator);
    defer tok.deinit();

    try tok.addToken("\u{0120}thinking", 300); // "Ġthinking": espacio byte-level + thinking
    const types = try allocator.alloc(i32, 301);
    @memset(types, 1); // NORMAL
    types[300] = 4; // USER_DEFINED
    tok.token_types = types;

    const seq = [_]u32{ 0, 300, 1 }; // byte0 + especial + byte1

    const hidden = try tok.decodeOpts(&seq, allocator, .{});
    defer allocator.free(hidden);
    try std.testing.expectEqualSlices(u8, &[_]u8{ 0, 1 }, hidden);

    const shown = try tok.decodeOpts(&seq, allocator, .{ .allow_special = true });
    defer allocator.free(shown);
    try std.testing.expectEqualSlices(u8, &[_]u8{0} ++ " thinking" ++ [_]u8{1}, shown);

    // decode() sigue siendo el crudo (compat de los callers que no son salida).
    const raw = try tok.decode(&seq, allocator);
    defer allocator.free(raw);
    try std.testing.expectEqualSlices(u8, shown, raw);
}
