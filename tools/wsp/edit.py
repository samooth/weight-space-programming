"""Safe-ish weight edit primitives with provenance manifests.

Every operator returns a new bundle plus a manifest describing exactly what
changed. The functions never mutate the input bundle.

These are low-level primitives, not a safety guarantee. A behavioral evaluation
is still required before trusting an edit.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from . import __version__
from .errors import WspError
from .io import TensorBundle, save_bundle
from .util import to_jsonable, utc_now, write_json


@dataclass
class EditResult:
    bundle: TensorBundle
    manifest: Dict[str, Any]
    summary: str

    def to_dict(self) -> Dict[str, Any]:
        return to_jsonable(
            {
                "summary": self.summary,
                "manifest": self.manifest,
            }
        )


def _replace_tensor(bundle: TensorBundle, name: str, array: np.ndarray) -> TensorBundle:
    tensors = OrderedDict(bundle.tensors)
    tensors[name] = array
    return TensorBundle(tensors, metadata=dict(bundle.metadata), source=bundle.source)


def _real_values(arr: np.ndarray, label: str, operator: str) -> np.ndarray:
    if np.asarray(arr).dtype.kind == "c":
        raise WspError(f"{label}: {operator} does not support complex tensors")
    return np.asarray(arr).astype(np.float64, copy=False)


def _normalize(vector: np.ndarray, expected: int, label: str) -> np.ndarray:
    flat = _real_values(vector, label, "direction").ravel()
    if flat.size != expected:
        raise WspError(f"{label} has size {flat.size}, expected {expected}")
    norm = float(np.linalg.norm(flat))
    if not np.isfinite(norm) or norm <= 0.0:
        raise WspError(f"{label} must have a finite, non-zero norm")
    return flat / norm


def _cast_result(values: np.ndarray, original: np.ndarray, notes: List[str]) -> np.ndarray:
    if original.dtype.kind in "iu":
        notes.append("integer weights: fractional edit results were truncated")
    return values.astype(original.dtype, copy=False)


def _selected_indices(
    indices: Optional[Sequence[int]], size: int, label: str
) -> List[int]:
    selected = list(range(size)) if indices is None else [int(i) for i in indices]
    if not selected:
        raise WspError("no indices selected")
    normalized: List[int] = []
    for index in selected:
        if index < 0:
            index += size
        if index < 0 or index >= size:
            raise WspError(f"index {index} out of range for {label} {size}")
        if index not in normalized:
            normalized.append(index)
    return normalized


def _changed(old: np.ndarray, new: np.ndarray) -> int:
    if old.shape != new.shape:
        return int(max(old.size, new.size))
    return int(np.count_nonzero(old != new))


def _manifest(
    operator: str,
    base: TensorBundle,
    result: TensorBundle,
    parameters: Dict[str, Any],
    changed: Dict[str, int],
    notes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    total_changed = int(sum(changed.values()))
    total_params = int(max(base.total_parameters, result.total_parameters))
    changed_tensors = []
    for name, count in changed.items():
        if count <= 0:
            continue
        old_arr = base.tensors.get(name)
        numel = int(old_arr.size) if old_arr is not None else int(result.tensors[name].size)
        changed_tensors.append(
            {
                "name": name,
                "changed_params": int(count),
                "changed_fraction": float(count / numel) if numel else 0.0,
            }
        )
    return {
        "tool": "wsp-tools",
        "version": __version__,
        "created_utc": utc_now(),
        "operator": operator,
        "parameters": to_jsonable(parameters),
        "base": {
            "source": base.source,
            "fingerprint": base.fingerprint(),
            "total_parameters": base.total_parameters,
        },
        "result": {
            "fingerprint": result.fingerprint(),
            "total_parameters": result.total_parameters,
            "total_bytes": result.total_bytes,
        },
        "changed_tensors": changed_tensors,
        "total_changed_params": total_changed,
        "changed_fraction": float(total_changed / total_params) if total_params else 0.0,
        "verification": {
            "status": "not_run",
            "note": "Run a behavioral panel before trusting this edit.",
        },
        "notes": list(notes or []),
    }


def project_out(
    bundle: TensorBundle,
    tensor: str,
    direction: np.ndarray,
    axis: str = "output",
    strength: float = 1.0,
) -> EditResult:
    """Remove a direction from a 2-D weight matrix.

    ``axis="output"`` removes the component of every column along a direction
    in the output space: ``W <- W - strength * d (d^T W)``.
    ``axis="input"`` removes the component along a direction in the input space:
    ``W <- W - strength * (W d) d^T``.
    """

    arr = bundle.get(tensor)
    if arr.ndim != 2:
        raise WspError(f"{tensor}: project_out requires a 2-D tensor, got shape {arr.shape}")
    if not np.isfinite(strength):
        raise WspError("strength must be finite")
    if axis not in {"output", "input"}:
        raise WspError("axis must be 'output' or 'input'")

    values = _real_values(arr, tensor, "project_out")
    if axis == "output":
        d = _normalize(direction, arr.shape[0], "direction")
        delta = -float(strength) * np.outer(d, d @ values)
    else:
        d = _normalize(direction, arr.shape[1], "direction")
        delta = -float(strength) * np.outer(values @ d, d)

    notes: List[str] = []
    new_values = _cast_result(values + delta, arr, notes)
    result = _replace_tensor(bundle, tensor, new_values)
    count = _changed(arr, new_values)
    manifest = _manifest(
        "project_out",
        bundle,
        result,
        {
            "tensor": tensor,
            "axis": axis,
            "strength": float(strength),
            "direction_norm": float(np.linalg.norm(np.asarray(direction).astype(np.float64))),
        },
        {tensor: count},
        notes,
    )
    summary = (
        f"project_out: {tensor} axis={axis} strength={strength:g}; "
        f"{count}/{arr.size} parameters changed"
    )
    return EditResult(result, manifest, summary)


def scale(
    bundle: TensorBundle,
    tensor: str,
    factor: float,
    indices: Optional[Sequence[int]] = None,
    axis: str = "rows",
) -> EditResult:
    """Multiply selected rows, columns, or elements by ``factor``."""

    arr = bundle.get(tensor)
    if not np.isfinite(factor):
        raise WspError("factor must be finite")
    if axis not in {"rows", "cols"}:
        raise WspError("axis must be 'rows' or 'cols'")

    values = _real_values(arr, tensor, "scale")
    if arr.ndim == 1:
        selected = _selected_indices(indices, arr.shape[0], "size")
        values[selected] *= float(factor)
    elif arr.ndim == 2:
        if axis == "rows":
            selected = _selected_indices(indices, arr.shape[0], "rows")
            values[selected, :] *= float(factor)
        else:
            selected = _selected_indices(indices, arr.shape[1], "columns")
            values[:, selected] *= float(factor)
    else:
        raise WspError(f"{tensor}: scale requires a 1-D or 2-D tensor, got shape {arr.shape}")

    notes: List[str] = []
    new_values = _cast_result(values, arr, notes)
    result = _replace_tensor(bundle, tensor, new_values)
    count = _changed(arr, new_values)
    manifest = _manifest(
        "scale",
        bundle,
        result,
        {
            "tensor": tensor,
            "factor": float(factor),
            "indices": [int(i) for i in selected],
            "axis": axis,
        },
        {tensor: count},
        notes,
    )
    summary = (
        f"scale: {tensor} axis={axis} factor={factor:g} on {len(selected)} indices; "
        f"{count}/{arr.size} parameters changed"
    )
    return EditResult(result, manifest, summary)


def rank1(
    bundle: TensorBundle,
    tensor: str,
    u: np.ndarray,
    v: np.ndarray,
    strength: float = 1.0,
) -> EditResult:
    """Add a rank-one update ``strength * outer(u, v)`` to a 2-D tensor."""

    arr = bundle.get(tensor)
    if arr.ndim != 2:
        raise WspError(f"{tensor}: rank1 requires a 2-D tensor, got shape {arr.shape}")
    if not np.isfinite(strength):
        raise WspError("strength must be finite")
    u_flat = _real_values(u, "u", "rank1").ravel()
    v_flat = _real_values(v, "v", "rank1").ravel()
    if u_flat.size != arr.shape[0]:
        raise WspError(f"u has size {u_flat.size}, expected {arr.shape[0]}")
    if v_flat.size != arr.shape[1]:
        raise WspError(f"v has size {v_flat.size}, expected {arr.shape[1]}")

    notes: List[str] = []
    values = _real_values(arr, tensor, "rank1") + float(strength) * np.outer(u_flat, v_flat)
    new_values = _cast_result(values, arr, notes)
    result = _replace_tensor(bundle, tensor, new_values)
    count = _changed(arr, new_values)
    manifest = _manifest(
        "rank1",
        bundle,
        result,
        {
            "tensor": tensor,
            "strength": float(strength),
            "u_norm": float(np.linalg.norm(u_flat)),
            "v_norm": float(np.linalg.norm(v_flat)),
        },
        {tensor: count},
        notes,
    )
    summary = f"rank1: {tensor} strength={strength:g}; {count}/{arr.size} parameters changed"
    return EditResult(result, manifest, summary)


def prune(bundle: TensorBundle, tensor: str, fraction: float = 0.1) -> EditResult:
    """Zero the smallest-magnitude weights in a tensor."""

    arr = bundle.get(tensor)
    if not (0.0 <= fraction <= 1.0):
        raise WspError("fraction must be between 0 and 1")
    if arr.size == 0:
        raise WspError(f"{tensor}: empty tensor")
    if fraction == 0.0:
        new_values = arr.copy()
    elif fraction >= 1.0:
        new_values = np.zeros_like(arr)
    else:
        magnitudes = np.abs(arr).astype(np.float64, copy=False).ravel()
        k = max(1, int(round(fraction * magnitudes.size)))
        if k >= magnitudes.size:
            threshold = float(np.max(magnitudes))
        else:
            threshold = float(np.partition(magnitudes, k - 1)[k - 1])
        mask = np.abs(arr) <= threshold
        new_values = arr.copy()
        new_values[mask] = 0

    result = _replace_tensor(bundle, tensor, new_values)
    count = _changed(arr, new_values)
    manifest = _manifest(
        "prune",
        bundle,
        result,
        {"tensor": tensor, "fraction": float(fraction)},
        {tensor: count},
    )
    summary = f"prune: {tensor} fraction={fraction:g}; {count}/{arr.size} parameters changed"
    return EditResult(result, manifest, summary)


def merge(
    base: TensorBundle,
    other: TensorBundle,
    alpha: float = 0.5,
    mode: str = "interpolate",
) -> EditResult:
    """Blend two bundles.

    ``interpolate``: ``(1 - alpha) * base + alpha * other``.
    ``task_arithmetic``: ``base + alpha * (other - base)``.

    Both formulas are the same; the mode is recorded for clarity.
    """

    if not np.isfinite(alpha):
        raise WspError("alpha must be finite")
    if mode not in {"interpolate", "task_arithmetic"}:
        raise WspError("mode must be 'interpolate' or 'task_arithmetic'")

    tensors: "OrderedDict[str, np.ndarray]" = OrderedDict()
    changed: Dict[str, int] = {}
    missing = []
    all_notes: List[str] = []
    for name, base_arr in base.tensors.items():
        if name not in other.tensors:
            tensors[name] = base_arr
            missing.append(name)
            continue
        other_arr = other.tensors[name]
        if base_arr.shape != other_arr.shape:
            raise WspError(
                f"{name}: shape mismatch {base_arr.shape} vs {other_arr.shape}; cannot merge"
            )
        base_values = _real_values(base_arr, name, "merge")
        other_values = _real_values(other_arr, name, "merge")
        blended = base_values + float(alpha) * (other_values - base_values)
        new_values = _cast_result(blended, base_arr, all_notes)
        tensors[name] = new_values
        changed[name] = _changed(base_arr, new_values)

    if missing:
        all_notes.append(
            f"{len(missing)} tensor(s) only present in the base bundle: {', '.join(missing[:5])}"
        )
    result = TensorBundle(tensors, metadata=dict(base.metadata), source=base.source)
    manifest = _manifest(
        "merge",
        base,
        result,
        {"other": other.source, "alpha": float(alpha), "mode": mode},
        changed,
        all_notes,
    )
    total_changed = int(sum(changed.values()))
    summary = (
        f"merge: mode={mode} alpha={alpha:g}; "
        f"{total_changed}/{base.total_parameters} parameters changed"
    )
    return EditResult(result, manifest, summary)


def graft(
    base: TensorBundle,
    donor: TensorBundle,
    tensor_names: Sequence[str],
) -> EditResult:
    """Copy named tensors from ``donor`` into ``base``."""

    tensors = OrderedDict(base.tensors)
    changed: Dict[str, int] = {}
    notes: List[str] = []
    for name in tensor_names:
        donor_arr = donor.get(name)
        if name not in tensors:
            tensors[name] = donor_arr
            changed[name] = int(donor_arr.size)
            notes.append(f"{name}: added from donor")
            continue
        base_arr = tensors[name]
        if base_arr.shape != donor_arr.shape:
            raise WspError(
                f"{name}: shape mismatch {base_arr.shape} vs {donor_arr.shape}; cannot graft"
            )
        tensors[name] = donor_arr.copy()
        changed[name] = _changed(base_arr, donor_arr)

    result = TensorBundle(tensors, metadata=dict(base.metadata), source=base.source)
    manifest = _manifest(
        "graft",
        base,
        result,
        {"donor": donor.source, "tensor_names": list(tensor_names)},
        changed,
        notes,
    )
    total_changed = int(sum(changed.values()))
    summary = (
        f"graft: {len(tensor_names)} tensor(s) from donor; "
        f"{total_changed}/{base.total_parameters} parameters changed"
    )
    return EditResult(result, manifest, summary)


def save_edit(
    result: EditResult,
    path: Any,
    manifest_path: Optional[Any] = None,
) -> None:
    """Save the edited bundle and, if requested, its manifest."""

    save_bundle(result.bundle, path)
    result.manifest["result"]["source"] = str(path)
    if manifest_path is not None:
        write_json(manifest_path, result.manifest)
