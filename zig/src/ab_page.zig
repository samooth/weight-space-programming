//! Self-contained A/B generation page (offline, no external assets).

const std = @import("std");

pub const ModelSummary = struct {
    label: []const u8,
    text: []const u8,
    tokens: []const usize,
    passes: usize,
    cached_tokens: usize,
};

fn escapeHtml(allocator: std.mem.Allocator, text: []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    for (text) |ch| switch (ch) {
        '&' => try out.appendSlice(allocator, "&amp;"),
        '<' => try out.appendSlice(allocator, "&lt;"),
        '>' => try out.appendSlice(allocator, "&gt;"),
        '"' => try out.appendSlice(allocator, "&quot;"),
        '\'' => try out.appendSlice(allocator, "&#39;"),
        else => try out.append(allocator, ch),
    };
    return out.toOwnedSlice(allocator);
}

const HEAD =
    \\<!doctype html>
    \\<html lang="es">
    \\<head>
    \\<meta charset="utf-8">
    \\<meta name="viewport" content="width=device-width, initial-scale=1">
    \\<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:; connect-src 'none';">
    \\<title>WSP · Generación A/B</title>
    \\<style>
    \\  :root{
    \\    color-scheme:dark;
    \\    --bg:#070a14;--panel:rgba(255,255,255,.045);--border:rgba(255,255,255,.1);
    \\    --text:#e8ecf6;--muted:#8b93a7;--accent:#7c5cff;--accent2:#22d3ee;--accent4:#34d399;
    \\    --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
    \\    --sans:ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif;
    \\  }
    \\  *{box-sizing:border-box}
    \\  body{margin:0;min-height:100vh;font-family:var(--sans);color:var(--text);line-height:1.55;
    \\    background:radial-gradient(900px 420px at 10% -10%,rgba(124,92,255,.22),transparent 55%),
    \\               radial-gradient(800px 380px at 100% 0,rgba(34,211,238,.12),transparent 50%),var(--bg)}
    \\  header{display:flex;align-items:center;gap:12px;padding:16px 22px;border-bottom:1px solid var(--border)}
    \\  .mark{width:34px;height:34px;border-radius:9px;display:grid;place-items:center;font-weight:800;font-size:12px;
    \\    background:linear-gradient(135deg,var(--accent),var(--accent2));color:#fff}
    \\  header h1{margin:0;font-size:1rem}
    \\  header p{margin:0;color:var(--muted);font-size:.75rem}
    \\  main{max-width:1100px;margin:0 auto;padding:20px 18px 50px}
    \\  .prompt{padding:14px 16px;border:1px solid var(--border);border-radius:12px;background:var(--panel);margin-bottom:16px}
    \\  .eyebrow{font-size:.66rem;letter-spacing:.06em;text-transform:uppercase;color:var(--muted)}
    \\  .prompt pre{margin:6px 0 0;font-family:var(--mono);font-size:.85rem;white-space:pre-wrap;overflow-wrap:anywhere}
    \\  .grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}
    \\  .card{border:1px solid var(--border);border-radius:12px;background:var(--panel);padding:14px 16px;min-width:0}
    \\  .card.edited{border-color:rgba(52,211,153,.45)}
    \\  .card h2{margin:0 0 8px;font-size:.78rem;text-transform:uppercase;letter-spacing:.05em;color:var(--muted)}
    \\  .card.edited h2{color:var(--accent4)}
    \\  .out{margin:0;font-family:var(--mono);font-size:.8rem;white-space:pre-wrap;overflow-wrap:anywhere;min-height:7rem;
    \\    padding:10px;border-radius:8px;background:rgba(0,0,0,.28);border:1px solid rgba(255,255,255,.06)}
    \\  .tokens{display:flex;flex-wrap:wrap;gap:5px;margin-top:10px}
    \\  .chip{font-family:var(--mono);font-size:.7rem;padding:2px 7px;border-radius:999px;
    \\    background:rgba(124,92,255,.15);border:1px solid rgba(124,92,255,.35)}
    \\  .card.edited .chip{background:rgba(52,211,153,.12);border-color:rgba(52,211,153,.35)}
    \\  .meta{margin-top:10px;color:var(--muted);font-size:.72rem;display:flex;flex-wrap:wrap;gap:10px}
    \\  .meta b{color:var(--text);font-family:var(--mono)}
    \\  footer{max-width:1100px;margin:0 auto;padding:0 18px 30px;color:var(--muted);font-size:.72rem}
    \\  @media (max-width:760px){.grid{grid-template-columns:1fr}main{padding:14px}}
    \\</style>
    \\</head>
    \\<body>
    \\<header>
    \\  <span class="mark">WSP</span>
    \\  <div><h1>Generación A/B</h1><p>Mismo prompt y muestreo · solo cambian los pesos · offline</p></div>
    \\</header>
    \\<main>
    \\  <div class="prompt"><span class="eyebrow">Prompt</span><pre>
;

const BETWEEN =
    \\</pre></div>
    \\  <div class="grid">
;

const FOOT =
    \\  </div>
    \\</main>
    \\<footer>Generado localmente por <code>wspz generate --compare</code> · sin red, sin telemetría.
    \\Los resultados son un efecto de intervención, no una prueba de causalidad.</footer>
    \\</body>
    \\</html>
;

fn appendCard(
    allocator: std.mem.Allocator,
    page: *std.ArrayList(u8),
    summary: ModelSummary,
    edited: bool,
) !void {
    const text = try escapeHtml(allocator, summary.text);
    try page.appendSlice(allocator, if (edited)
        "<div class=\"card edited\"><h2>"
    else
        "<div class=\"card\"><h2>");
    try page.appendSlice(allocator, summary.label);
    try page.appendSlice(allocator, "</h2><pre class=\"out\">");
    try page.appendSlice(allocator, text);
    try page.appendSlice(allocator, "</pre><div class=\"tokens\">");
    for (summary.tokens) |token| {
        const chip = try std.fmt.allocPrint(allocator, "<span class=\"chip\">{d}</span>", .{token});
        defer allocator.free(chip);
        try page.appendSlice(allocator, chip);
    }
    const meta = try std.fmt.allocPrint(
        allocator,
        "</div><div class=\"meta\"><span>passes <b>{d}</b></span><span>cached tokens <b>{d}</b></span></div></div>",
        .{ summary.passes, summary.cached_tokens },
    );
    defer allocator.free(meta);
    try page.appendSlice(allocator, meta);
}

/// Render the A/B page. All text is HTML-escaped.
pub fn render(
    allocator: std.mem.Allocator,
    prompt: []const u8,
    base: ModelSummary,
    edited: ModelSummary,
) ![]u8 {
    var page = std.ArrayList(u8).empty;
    errdefer page.deinit(allocator);
    try page.appendSlice(allocator, HEAD);
    const escaped_prompt = try escapeHtml(allocator, prompt);
    defer allocator.free(escaped_prompt);
    try page.appendSlice(allocator, escaped_prompt);
    try page.appendSlice(allocator, BETWEEN);
    try appendCard(allocator, &page, base, false);
    try appendCard(allocator, &page, edited, true);
    try page.appendSlice(allocator, FOOT);
    return page.toOwnedSlice(allocator);
}
