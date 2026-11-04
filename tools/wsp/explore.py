"""Build a self-contained interactive HTML explorer for a weight bundle.

Phase 1 of the WSP Studio plan: embed a small bundle, its statistics, a diff
against an optional edited twin, and precomputed LLM renders into one offline HTML
file. The page is read-only; edits still go through the manifest-producing CLI.
"""

from __future__ import annotations

import html
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import __version__
from .diff import diff_bundles
from .errors import WspError
from .io import TensorBundle
from .render import Rendered, render_bundle
from .stats import TensorStats, bundle_stats, explain_tensor
from .util import to_jsonable, utc_now

DEFAULT_MAX_ELEMENTS = 200_000
DEFAULT_HISTOGRAM_BINS = 64
TEMPLATE_PATH = Path(__file__).with_name("templates") / "explore.html"


def _numeric(arr: np.ndarray) -> np.ndarray:
    """Return a finite-friendly real view of an array."""

    if arr.dtype.kind == "c":
        return np.abs(arr).astype(np.float64)
    return arr.astype(np.float64, copy=False)


def _display_array(arr: np.ndarray) -> Tuple[np.ndarray, Optional[str]]:
    if arr.dtype.kind == "c":
        return np.abs(arr).astype(np.float64), "complex tensor: displaying magnitude"
    return arr, None


def _clip(arr: np.ndarray) -> Optional[float]:
    values = _numeric(arr).ravel()
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    return float(np.percentile(np.abs(finite), 99))


def _histogram(arr: np.ndarray, bins: int) -> Dict[str, Any]:
    values = _numeric(arr).ravel()
    finite = values[np.isfinite(values)]
    total = int(values.size)
    if finite.size == 0:
        return {"edges": [], "counts": [], "finite": 0, "total": total, "bins": 0}
    bin_count = max(1, min(int(bins), int(finite.size)))
    counts, edges = np.histogram(finite, bins=bin_count)
    return {
        "edges": [float(value) for value in edges],
        "counts": [int(value) for value in counts],
        "finite": int(finite.size),
        "total": total,
        "bins": int(bin_count),
    }


def _spectrum(
    arr: np.ndarray,
    top_k: int,
    max_svd_elements: int,
) -> List[float]:
    if arr.ndim != 2 or arr.size == 0 or arr.size > max_svd_elements:
        return []
    values = np.nan_to_num(
        _numeric(arr),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    try:
        singular = np.linalg.svd(values, compute_uv=False)
    except np.linalg.LinAlgError:
        return []
    return [float(value) for value in singular[: max(1, int(top_k))]]


def _matrix_payload(arr: np.ndarray) -> Dict[str, Any]:
    """Flatten a tensor into a display matrix without lying about its shape."""

    display, complex_note = _display_array(arr)
    shape = [int(value) for value in arr.shape]
    ndim = int(arr.ndim)
    if arr.size == 0:
        rows = 0
        cols = 0
    elif arr.ndim <= 1:
        rows = 1
        cols = int(arr.size)
    else:
        cols = int(arr.shape[-1])
        rows = int(np.prod(arr.shape[:-1]))

    flat = np.asarray(display).reshape(-1)
    notes: List[str] = []
    if ndim != 2:
        notes.append(
            f"flattened preview from shape {tuple(shape)}; displayed as {rows}×{cols}"
        )
    if complex_note:
        notes.append(complex_note)

    if rows and cols:
        matrix = flat.reshape(rows, cols)
        row_norms = [float(value) for value in np.linalg.norm(matrix, axis=1)]
        col_norms = [float(value) for value in np.linalg.norm(matrix, axis=0)]
    else:
        row_norms = []
        col_norms = []

    return {
        "rows": rows,
        "cols": cols,
        "values": to_jsonable(flat),
        "row_norms": row_norms,
        "col_norms": col_norms,
        "clip": _clip(display),
        "source_ndim": ndim,
        "source_shape": shape,
        "note": "; ".join(notes) if notes else None,
    }


def _render_payload(rendered: Rendered) -> Dict[str, Any]:
    return {
        "mode": rendered.mode,
        "text": rendered.text,
        "estimated_tokens": rendered.estimated_tokens,
        "truncated": rendered.truncated,
        "included_tensors": rendered.included_tensors,
        "total_tensors": rendered.total_tensors,
        "notes": list(rendered.notes),
    }


def _tensor_llm(bundle: TensorBundle, name: str, arr: np.ndarray) -> Dict[str, Any]:
    subset = TensorBundle(
        OrderedDict([(name, arr)]),
        metadata=dict(bundle.metadata),
        source=bundle.source,
    )
    mode = "full" if arr.size <= 4096 else "topk"
    rendered = render_bundle(
        subset,
        mode=mode,
        budget=1600,
        top_k=min(32, max(1, int(arr.size))),
        full_max_elements=4096,
    )
    return _render_payload(rendered)


def _tensor_payload(
    bundle: TensorBundle,
    name: str,
    arr: np.ndarray,
    stats: TensorStats,
    histogram_bins: int,
) -> Dict[str, Any]:
    return {
        "name": name,
        "shape": [int(value) for value in arr.shape],
        "dtype": str(arr.dtype),
        "stats": stats.to_dict(),
        "matrix": _matrix_payload(arr),
        "histogram": _histogram(arr, histogram_bins),
        "spectrum": list(stats.top_singular_values),
        "llm_card": explain_tensor(stats),
        "llm": _tensor_llm(bundle, name, arr),
    }


def _compare_payload(
    base: TensorBundle,
    compare: TensorBundle,
    top_k: int,
    max_svd_elements: int,
    histogram_bins: int,
) -> Dict[str, Any]:
    report = diff_bundles(
        base,
        compare,
        top_k=top_k,
        max_svd_elements=max_svd_elements,
        include_fingerprint=False,
    )
    diff_tensors = {tensor.name: tensor.to_dict() for tensor in report.tensors}
    tensors: Dict[str, Any] = {}
    for name, base_arr in base.tensors.items():
        other = compare.tensors.get(name)
        diff = diff_tensors.get(name, {})
        if other is None:
            tensors[name] = {
                "values": None,
                "shape": None,
                "status": "missing_in_edited",
                "changed_params": 0,
                "changed_fraction": 0.0,
                "delta_norm": 0.0,
                "delta_rank": None,
            }
            continue
        if base_arr.shape != other.shape:
            tensors[name] = {
                "values": None,
                "shape": [int(value) for value in other.shape],
                "status": "shape_mismatch",
                "changed_params": diff.get("changed_params", base_arr.size),
                "changed_fraction": diff.get("changed_fraction", 1.0),
                "delta_norm": diff.get("delta_norm", 0.0),
                "delta_rank": diff.get("delta_rank"),
            }
            continue

        display, _ = _display_array(other)
        delta = _numeric(other) - _numeric(base_arr)
        tensors[name] = {
            "values": to_jsonable(np.asarray(display).reshape(-1)),
            "shape": [int(value) for value in other.shape],
            "clip": _clip(display),
            "delta_clip": _clip(delta),
            "histogram": _histogram(other, histogram_bins),
            "delta_histogram": _histogram(delta, histogram_bins),
            "spectrum": _spectrum(other, top_k, max_svd_elements),
            "delta_spectrum": list(diff.get("top_delta_singular_values", [])),
            "status": diff.get("status"),
            "changed_params": diff.get("changed_params", 0),
            "changed_fraction": diff.get("changed_fraction", 0.0),
            "delta_norm": diff.get("delta_norm", 0.0),
            "relative_delta": diff.get("relative_delta", 0.0),
            "delta_rank": diff.get("delta_rank"),
        }

    compare_fingerprint = compare.fingerprint()
    compare_manifest = compare.manifest(include_fingerprint=False)
    compare_manifest["fingerprint"] = compare_fingerprint
    return {
        "source": compare.source,
        "fingerprint": compare_fingerprint,
        "manifest": compare_manifest,
        "summary": report.summary,
        "diff_tensors": diff_tensors,
        "tensors": tensors,
        "missing_in_edited": list(report.missing_in_edited),
        "missing_in_base": list(report.missing_in_base),
        "notes": list(report.notes),
    }


def build_explore_data(
    bundle: TensorBundle,
    compare: Optional[TensorBundle] = None,
    title: Optional[str] = None,
    top_k: int = 32,
    max_elements: int = DEFAULT_MAX_ELEMENTS,
    histogram_bins: int = DEFAULT_HISTOGRAM_BINS,
    max_svd_elements: int = 1_000_000,
) -> Dict[str, Any]:
    """Build the JSON payload embedded in the standalone HTML page."""

    if max_elements <= 0:
        raise WspError("max_elements must be positive")
    if top_k <= 0:
        raise WspError("top_k must be positive")
    if histogram_bins <= 0:
        raise WspError("histogram_bins must be positive")

    total_elements = bundle.total_parameters
    if compare is not None:
        total_elements += compare.total_parameters
    if total_elements > max_elements:
        raise WspError(
            f"explore embeds {total_elements:,} tensor elements, above the "
            f"--max-elements limit of {max_elements:,}; use a smaller bundle or "
            "wait for the Phase 2 streaming server"
        )

    stats, stats_summary = bundle_stats(
        bundle,
        top_k=top_k,
        max_svd_elements=max_svd_elements,
    )
    stats_by_name = {item.name: item for item in stats}

    if title:
        page_title = title
    elif bundle.metadata.get("name"):
        page_title = str(bundle.metadata["name"])
    elif bundle.source:
        page_title = Path(bundle.source).stem or "Weight bundle"
    else:
        page_title = "Weight bundle"

    summary_render = render_bundle(
        bundle,
        mode="summary",
        budget=4000,
        stats=stats,
        top_k=top_k,
    )
    cards_render = render_bundle(
        bundle,
        mode="cards",
        budget=8000,
        stats=stats,
        top_k=top_k,
    )

    fingerprint = bundle.fingerprint()
    manifest = bundle.manifest(include_fingerprint=False)
    manifest["fingerprint"] = fingerprint
    payload: Dict[str, Any] = {
        "meta": {
            "title": page_title,
            "source": bundle.source,
            "fingerprint": fingerprint,
            "generated_utc": utc_now(),
            "tool_version": __version__,
            "tensor_count": len(bundle.tensors),
            "total_parameters": bundle.total_parameters,
            "total_bytes": bundle.total_bytes,
            "max_elements": int(max_elements),
            "histogram_bins": int(histogram_bins),
            "stats_summary": stats_summary,
        },
        "tensor_order": bundle.names(),
        "tensors": {},
        "llm": {
            "summary": _render_payload(summary_render),
            "cards": _render_payload(cards_render),
        },
        "manifest": manifest,
        "compare": None,
    }

    for name, arr in bundle.tensors.items():
        stats_item = stats_by_name.get(name)
        if stats_item is None:
            continue
        payload["tensors"][name] = _tensor_payload(
            bundle,
            name,
            arr,
            stats_item,
            histogram_bins,
        )

    if compare is not None:
        payload["compare"] = _compare_payload(
            bundle,
            compare,
            top_k=top_k,
            max_svd_elements=max_svd_elements,
            histogram_bins=histogram_bins,
        )

    return to_jsonable(payload)


def build_explore_html(
    bundle: TensorBundle,
    compare: Optional[TensorBundle] = None,
    title: Optional[str] = None,
    top_k: int = 32,
    max_elements: int = DEFAULT_MAX_ELEMENTS,
    histogram_bins: int = DEFAULT_HISTOGRAM_BINS,
    max_svd_elements: int = 1_000_000,
) -> str:
    """Return a self-contained interactive HTML document."""

    if not TEMPLATE_PATH.exists():
        raise WspError(f"explore template not found: {TEMPLATE_PATH}")
    payload = build_explore_data(
        bundle,
        compare=compare,
        title=title,
        top_k=top_k,
        max_elements=max_elements,
        histogram_bins=histogram_bins,
        max_svd_elements=max_svd_elements,
    )
    page_title = str(payload["meta"]["title"])
    data_json = json.dumps(
        to_jsonable(payload),
        ensure_ascii=False,
        separators=(",", ":"),
    ).replace("</", "<\\/")
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    return template.replace("__WSP_TITLE__", html.escape(page_title)).replace(
        "__WSP_DATA__", data_json
    )


def write_explore(
    bundle: TensorBundle,
    path: Path | str,
    compare: Optional[TensorBundle] = None,
    title: Optional[str] = None,
    top_k: int = 32,
    max_elements: int = DEFAULT_MAX_ELEMENTS,
    histogram_bins: int = DEFAULT_HISTOGRAM_BINS,
    max_svd_elements: int = 1_000_000,
) -> Path:
    """Write the interactive exploration page and return its path."""

    text = build_explore_html(
        bundle,
        compare=compare,
        title=title,
        top_k=top_k,
        max_elements=max_elements,
        histogram_bins=histogram_bins,
        max_svd_elements=max_svd_elements,
    )
    output = Path(path).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    return output
