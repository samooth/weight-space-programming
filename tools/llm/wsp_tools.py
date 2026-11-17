"""Function-calling adapter for LLM agents.

This module exposes the core toolbench as plain Python functions that accept
JSON-like dictionaries. Use it behind an agent loop, an MCP server, a local
function-calling model, or a notebook.

It is *not* a sandbox. The harness must enforce path allowlists, budgets, and
the no-training constraint. Every edit writes a manifest; the harness should
also log the tool call and the behavioral evaluation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

import numpy as np

from wsp.diff import diff_bundles
from wsp.edit import graft, merge, project_out, prune, rank1, save_edit, scale
from wsp.errors import WspError
from wsp.io import load_bundle
from wsp.render import render_bundle
from wsp.report import write_report
from wsp.stats import bundle_stats
from wsp.util import load_vector, parse_indices, to_jsonable


def _vector(value: Any, label: str) -> np.ndarray:
    if value is None:
        raise WspError(f"{label} is required")
    if isinstance(value, np.ndarray):
        return value.astype(np.float64, copy=False)
    if isinstance(value, (list, tuple)):
        return np.asarray(value, dtype=np.float64)
    if isinstance(value, str):
        return load_vector(value)
    raise WspError(f"{label} must be an array or a path to a vector file")


def _manifest_path(out: str, manifest: Optional[str]) -> Path:
    if manifest:
        return Path(manifest)
    path = Path(out)
    return path.with_name(path.name + ".manifest.json")


def list_tensors(path: str, unsafe_torch_load: bool = False) -> Dict[str, Any]:
    """List tensor names, shapes, dtypes, and sizes."""

    bundle = load_bundle(path, unsafe_torch_load=unsafe_torch_load)
    return {
        "source": bundle.source,
        "tensor_count": len(bundle.tensors),
        "total_parameters": bundle.total_parameters,
        "total_bytes": bundle.total_bytes,
        "tensors": [
            {
                "name": name,
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "numel": int(arr.size),
                "nbytes": int(arr.nbytes),
            }
            for name, arr in bundle.tensors.items()
        ],
    }


def inspect_weights(
    path: str,
    top_k: int = 8,
    max_svd_elements: int = 1_000_000,
    compute_svd: bool = True,
    unsafe_torch_load: bool = False,
) -> Dict[str, Any]:
    """Activation-free statistics: norms, spectra, sparsity, outlier rows/cols."""

    bundle = load_bundle(path, unsafe_torch_load=unsafe_torch_load)
    stats, summary = bundle_stats(
        bundle,
        top_k=top_k,
        max_svd_elements=max_svd_elements,
        compute_svd=compute_svd,
    )
    return {
        "source": bundle.source,
        "fingerprint": bundle.fingerprint(),
        "summary": summary,
        "tensors": [s.to_dict() for s in stats],
    }


def render_weights(
    path: str,
    mode: str = "auto",
    budget: int = 8000,
    top_k: int = 64,
    full_max_elements: int = 200_000,
    unsafe_torch_load: bool = False,
    tokenizer: Optional[str] = None,
) -> Dict[str, Any]:
    """Render weights as text for an LLM context window.

    ``tokenizer`` is an optional local Hugging Face tokenizer directory. When
    supplied, token counts and truncation are exact for that tokenizer.
    """

    bundle = load_bundle(path, unsafe_torch_load=unsafe_torch_load)
    tokenizer_obj = None
    if tokenizer:
        from wsp.probe_hf import load_hf_tokenizer

        tokenizer_obj = load_hf_tokenizer(tokenizer)
    rendered = render_bundle(
        bundle,
        mode=mode,
        budget=budget,
        top_k=top_k,
        full_max_elements=full_max_elements,
        tokenizer=tokenizer_obj,
    )
    result = rendered.to_dict()
    result["source"] = bundle.source
    return result


def diff_weights(
    base: str,
    edited: str,
    top_k: int = 8,
    max_svd_elements: int = 1_000_000,
    compute_svd: bool = True,
    unsafe_torch_load: bool = False,
) -> Dict[str, Any]:
    """Semantic diff between two weight bundles."""

    base_bundle = load_bundle(base, unsafe_torch_load=unsafe_torch_load)
    edited_bundle = load_bundle(edited, unsafe_torch_load=unsafe_torch_load)
    report = diff_bundles(
        base_bundle,
        edited_bundle,
        top_k=top_k,
        max_svd_elements=max_svd_elements,
        compute_svd=compute_svd,
    )
    return report.to_dict()


def apply_edit(
    path: str,
    op: str,
    tensor: str,
    out: str,
    direction: Optional[Union[Sequence[float], str]] = None,
    axis: Optional[str] = None,
    strength: float = 1.0,
    factor: float = 2.0,
    indices: Optional[Union[str, Sequence[int]]] = None,
    fraction: float = 0.1,
    u: Optional[Union[Sequence[float], str]] = None,
    v: Optional[Union[Sequence[float], str]] = None,
    manifest: Optional[str] = None,
    unsafe_torch_load: bool = False,
) -> Dict[str, Any]:
    """Apply a structured edit and write an output bundle plus manifest."""

    bundle = load_bundle(path, unsafe_torch_load=unsafe_torch_load)
    if op == "project_out":
        result = project_out(
            bundle,
            tensor,
            _vector(direction, "direction"),
            axis=axis or "output",
            strength=strength,
        )
    elif op == "scale":
        arr = bundle.get(tensor)
        if arr.ndim == 1:
            size = arr.shape[0]
        elif arr.ndim == 2:
            selected_axis = axis or "rows"
            size = arr.shape[0] if selected_axis == "rows" else arr.shape[1]
        else:
            raise WspError(f"{tensor}: scale requires a 1-D or 2-D tensor")
        if indices is None:
            parsed_indices = None
        elif isinstance(indices, str):
            parsed_indices = parse_indices(indices, size)
        else:
            parsed_indices = [int(i) for i in indices]
        result = scale(
            bundle,
            tensor,
            factor=factor,
            indices=parsed_indices,
            axis=axis or "rows",
        )
    elif op == "rank1":
        result = rank1(
            bundle,
            tensor,
            _vector(u, "u"),
            _vector(v, "v"),
            strength=strength,
        )
    elif op == "prune":
        result = prune(bundle, tensor, fraction=fraction)
    else:
        raise WspError(f"unknown edit op: {op}")

    manifest_path = _manifest_path(out, manifest)
    save_edit(result, out, manifest_path)
    return {
        "summary": result.summary,
        "out": out,
        "manifest_path": str(manifest_path),
        "manifest": to_jsonable(result.manifest),
    }


def merge_models(
    base: str,
    other: str,
    out: str,
    alpha: float = 0.5,
    mode: str = "interpolate",
    manifest: Optional[str] = None,
    unsafe_torch_load: bool = False,
) -> Dict[str, Any]:
    """Interpolate or task-arithmetic merge two models."""

    base_bundle = load_bundle(base, unsafe_torch_load=unsafe_torch_load)
    other_bundle = load_bundle(other, unsafe_torch_load=unsafe_torch_load)
    result = merge(base_bundle, other_bundle, alpha=alpha, mode=mode)
    manifest_path = _manifest_path(out, manifest)
    save_edit(result, out, manifest_path)
    return {
        "summary": result.summary,
        "out": out,
        "manifest_path": str(manifest_path),
        "manifest": to_jsonable(result.manifest),
    }


def graft_tensors(
    base: str,
    donor: str,
    out: str,
    tensor_names: Sequence[str],
    manifest: Optional[str] = None,
    unsafe_torch_load: bool = False,
) -> Dict[str, Any]:
    """Copy named tensors from a donor model into a base model."""

    base_bundle = load_bundle(base, unsafe_torch_load=unsafe_torch_load)
    donor_bundle = load_bundle(donor, unsafe_torch_load=unsafe_torch_load)
    result = graft(base_bundle, donor_bundle, list(tensor_names))
    manifest_path = _manifest_path(out, manifest)
    save_edit(result, out, manifest_path)
    return {
        "summary": result.summary,
        "out": out,
        "manifest_path": str(manifest_path),
        "manifest": to_jsonable(result.manifest),
    }


def write_html_report(
    path: str,
    out: str,
    title: Optional[str] = None,
    max_heatmap: int = 64,
    top_k: int = 8,
    unsafe_torch_load: bool = False,
) -> Dict[str, Any]:
    """Write a self-contained HTML report for a human reader."""

    bundle = load_bundle(path, unsafe_torch_load=unsafe_torch_load)
    report_path = write_report(
        bundle,
        out,
        title=title,
        max_heatmap=max_heatmap,
        top_k=top_k,
    )
    return {"out": str(report_path), "source": bundle.source}


def fingerprint_model(path: str, unsafe_torch_load: bool = False) -> Dict[str, Any]:
    """Return a deterministic hash of the weight bundle."""

    bundle = load_bundle(path, unsafe_torch_load=unsafe_torch_load)
    return {
        "source": bundle.source,
        "fingerprint": bundle.fingerprint(),
        "tensor_count": len(bundle.tensors),
        "total_parameters": bundle.total_parameters,
    }


TOOL_FUNCTIONS = {
    "list_tensors": list_tensors,
    "inspect_weights": inspect_weights,
    "render_weights": render_weights,
    "diff_weights": diff_weights,
    "apply_edit": apply_edit,
    "merge_models": merge_models,
    "graft_tensors": graft_tensors,
    "write_html_report": write_html_report,
    "fingerprint_model": fingerprint_model,
}


def run_tool(name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Dispatch a tool call by name.

    The arguments are passed as keyword arguments. Unknown tools and bad
    arguments raise ``WspError`` so the harness can return a structured error to
    the model.
    """

    if name not in TOOL_FUNCTIONS:
        raise WspError(f"unknown tool {name!r}; available: {', '.join(sorted(TOOL_FUNCTIONS))}")
    try:
        return TOOL_FUNCTIONS[name](**arguments)
    except TypeError as exc:
        raise WspError(f"invalid arguments for {name}: {exc}") from exc
