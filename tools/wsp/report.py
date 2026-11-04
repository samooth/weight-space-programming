"""Static HTML weight report for humans.

The report is self-contained: inline CSS and inline SVG, no JavaScript and no
external assets. It is intentionally simple to open, diff, archive, or attach
to a lab notebook entry.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

from .io import TensorBundle
from .stats import TensorStats, bundle_stats, explain_tensor
from .util import format_number, human_bytes


def _color(value: float, max_abs: float) -> str:
    if max_abs <= 0.0:
        return "rgb(255,255,255)"
    v = max(-1.0, min(1.0, value / max_abs))
    if v >= 0.0:
        dark = int(230 - 190 * v)
        return f"rgb(255,{dark},{dark})"
    dark = int(230 - 190 * abs(v))
    return f"rgb({dark},{dark},255)"


def _downsample(arr: np.ndarray, max_size: int) -> np.ndarray:
    rows, cols = arr.shape
    out_rows = min(max_size, rows)
    out_cols = min(max_size, cols)
    if rows == out_rows and cols == out_cols:
        return np.nan_to_num(arr.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    row_edges = np.linspace(0, rows, out_rows + 1).astype(int)
    col_edges = np.linspace(0, cols, out_cols + 1).astype(int)
    result = np.zeros((out_rows, out_cols), dtype=np.float64)
    safe = np.nan_to_num(arr.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    for i in range(out_rows):
        for j in range(out_cols):
            block = safe[row_edges[i] : row_edges[i + 1], col_edges[j] : col_edges[j + 1]]
            result[i, j] = float(np.mean(block)) if block.size else 0.0
    return result


def _heatmap_svg(arr: np.ndarray, max_size: int = 64) -> str:
    if arr.ndim != 2 or arr.size == 0:
        return ""
    mat = _downsample(arr, max_size)
    rows, cols = mat.shape
    cell = 7
    width = cols * cell
    height = rows * cell
    max_abs = float(np.max(np.abs(mat))) if mat.size else 0.0
    pieces = [
        f'<svg class="heatmap" viewBox="0 0 {width + 2} {height + 2}" width="{width + 2}" '
        f'height="{height + 2}" role="img" aria-label="weight heatmap, {rows} by {cols} cells">',
        '<rect x="0" y="0" width="100%" height="100%" fill="white"/>',
    ]
    for i in range(rows):
        for j in range(cols):
            value = float(mat[i, j])
            color = _color(value, max_abs)
            pieces.append(
                f'<rect x="{j * cell + 1}" y="{i * cell + 1}" width="{cell}" height="{cell}" '
                f'fill="{color}"><title>row {i}, col {j}: {format_number(value)}</title></rect>'
            )
    pieces.append("</svg>")
    return "".join(pieces)


def _vector_svg(values: Sequence[float], max_bars: int = 128) -> str:
    if not values:
        return ""
    selected = list(values[:max_bars])
    width = 360
    height = 90
    max_abs = max(abs(float(v)) for v in selected) or 1.0
    bar_width = max(1.0, width / len(selected))
    mid = height / 2.0
    pieces = [
        f'<svg class="spectrum" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="bar chart of {len(selected)} values">',
        f'<line x1="0" y1="{mid}" x2="{width}" y2="{mid}" stroke="#bbb" stroke-width="1"/>',
    ]
    for index, value in enumerate(selected):
        value = float(value)
        bar_height = (abs(value) / max_abs) * (mid - 4)
        x = index * bar_width
        y = mid - bar_height if value >= 0 else mid
        color = "#c0392b" if value >= 0 else "#2c5aa0"
        pieces.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{max(1.0, bar_width - 1):.2f}" '
            f'height="{bar_height:.2f}" fill="{color}"><title>{index}: {format_number(value)}</title></rect>'
        )
    pieces.append("</svg>")
    return "".join(pieces)


def _summary_table(stats: Sequence[TensorStats]) -> str:
    rows = [
        "<table>",
        "<thead><tr>"
        "<th>tensor</th><th>shape</th><th>params</th><th>dtype</th>"
        "<th>norm</th><th>mean</th><th>std</th><th>zeros</th><th>eff. rank</th>"
        "</tr></thead><tbody>",
    ]
    for s in stats:
        effective = "n/a" if s.effective_rank is None else format_number(s.effective_rank)
        rows.append(
            "<tr>"
            f"<td class='name'>{html.escape(s.name)}</td>"
            f"<td>{html.escape(str(tuple(s.shape)))}</td>"
            f"<td>{s.numel:,}</td>"
            f"<td>{html.escape(s.dtype)}</td>"
            f"<td>{format_number(s.l2_norm)}</td>"
            f"<td>{format_number(s.mean)}</td>"
            f"<td>{format_number(s.std)}</td>"
            f"<td>{format_number(s.sparsity)}</td>"
            f"<td>{effective}</td>"
            "</tr>"
        )
    rows.append("</tbody></table>")
    return "\n".join(rows)


def _tensor_card(s: TensorStats, arr: np.ndarray, max_heatmap: int) -> str:
    pieces = [
        "<article class='card'>",
        f"<h2>{html.escape(s.name)}</h2>",
        f"<p>{html.escape(explain_tensor(s))}</p>",
    ]
    if arr.ndim == 2 and arr.size > 0:
        pieces.append("<div class='viz'>")
        pieces.append(_heatmap_svg(arr, max_size=max_heatmap))
        pieces.append("<div class='legend'>blue = negative, red = positive, white = near zero</div>")
        pieces.append("</div>")
    if s.top_singular_values:
        pieces.append("<div class='viz'>")
        pieces.append("<div class='viz-title'>top singular values</div>")
        pieces.append(_vector_svg(s.top_singular_values))
        pieces.append("</div>")
    if s.top_rows or s.top_cols:
        pieces.append("<div class='cols'>")
        if s.top_rows:
            items = ", ".join(
                f"{row['index']} ({format_number(row['norm'], 4)})" for row in s.top_rows[:8]
            )
            pieces.append(f"<p><strong>Largest rows:</strong> {html.escape(items)}</p>")
        if s.top_cols:
            items = ", ".join(
                f"{col['index']} ({format_number(col['norm'], 4)})" for col in s.top_cols[:8]
            )
            pieces.append(f"<p><strong>Largest columns:</strong> {html.escape(items)}</p>")
        pieces.append("</div>")
    if s.notes:
        pieces.append(
            "<p class='note'><strong>Notes:</strong> "
            + html.escape("; ".join(s.notes))
            + "</p>"
        )
    pieces.append("</article>")
    return "\n".join(pieces)


def build_report(
    bundle: TensorBundle,
    stats: Optional[Sequence[TensorStats]] = None,
    summary: Optional[Dict[str, Any]] = None,
    title: Optional[str] = None,
    max_heatmap: int = 64,
    top_k: int = 8,
) -> str:
    if stats is None:
        stats, summary = bundle_stats(bundle, top_k=top_k)
    if summary is None:
        summary = {
            "tensor_count": len(bundle.tensors),
            "total_parameters": bundle.total_parameters,
            "total_bytes": bundle.total_bytes,
        }
    page_title = title or "WSP weight report"
    source = bundle.source or "<in-memory>"
    cards = "\n".join(
        _tensor_card(s, bundle.tensors[s.name], max_heatmap=max_heatmap) for s in stats
    )

    css = """
    :root { color-scheme: light; }
    body { font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif;
           max-width: 1100px; margin: 2rem auto; padding: 0 1rem; color: #1d232b;
           background: #fbfbfa; line-height: 1.45; }
    h1 { margin-bottom: 0.2rem; }
    h2 { font-size: 1.05rem; margin: 0 0 0.35rem 0; }
    .meta { color: #59636e; margin: 0.2rem 0; }
    .big { display: flex; gap: 2rem; flex-wrap: wrap; margin: 1.2rem 0; }
    .big div { background: white; border: 1px solid #dde1e6; border-radius: 8px;
               padding: 0.7rem 1rem; min-width: 150px; }
    .big strong { display: block; font-size: 1.3rem; }
    table { border-collapse: collapse; width: 100%; background: white;
            border: 1px solid #dde1e6; font-size: 0.9rem; }
    th, td { text-align: left; padding: 0.35rem 0.5rem; border-bottom: 1px solid #eceff2; }
    th { background: #f1f3f5; position: sticky; top: 0; }
    td.name { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
    .card { background: white; border: 1px solid #dde1e6; border-radius: 10px;
            padding: 1rem; margin: 1rem 0; }
    .viz { margin-top: 0.8rem; }
    .viz-title { color: #59636e; font-size: 0.85rem; margin-bottom: 0.2rem; }
    .heatmap { border: 1px solid #e3e6e9; image-rendering: crisp-edges; }
    .legend { color: #6b7480; font-size: 0.8rem; margin-top: 0.2rem; }
    .note { color: #6b4b00; background: #fff8e6; padding: 0.4rem 0.6rem;
            border-radius: 6px; font-size: 0.85rem; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
    footer { color: #6b7480; font-size: 0.8rem; margin-top: 2rem; }
    """

    body = f"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(page_title)}</title>
<style>{css}</style>
</head>
<body>
<header>
  <h1>{html.escape(page_title)}</h1>
  <p class="meta">source: <span class="mono">{html.escape(str(source))}</span></p>
</header>
<section class="big">
  <div><strong>{summary.get('tensor_count', len(bundle.tensors))}</strong>tensors</div>
  <div><strong>{summary.get('total_parameters', bundle.total_parameters):,}</strong>parameters</div>
  <div><strong>{human_bytes(int(summary.get('total_bytes', bundle.total_bytes)))}</strong>size</div>
  <div><strong>{format_number(summary.get('global_sparsity'))}</strong>zeros</div>
</section>
<section>
  <h2>Overview</h2>
  {_summary_table(stats)}
</section>
<section>
  <h2>Tensor cards</h2>
  {cards}
</section>
<footer>
  Generated by wsp-tools. Statistics are activation-free; a behavioral evaluation is still required.
</footer>
</body>
</html>
"""
    return body


def write_report(
    bundle: TensorBundle,
    path: Path | str,
    title: Optional[str] = None,
    max_heatmap: int = 64,
    top_k: int = 8,
) -> Path:
    stats, summary = bundle_stats(bundle, top_k=top_k)
    text = build_report(
        bundle,
        stats=stats,
        summary=summary,
        title=title,
        max_heatmap=max_heatmap,
        top_k=top_k,
    )
    p = Path(path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p
