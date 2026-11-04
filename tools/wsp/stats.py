"""Weight statistics that do not require running the network."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .io import TensorBundle
from .util import format_number, human_bytes, to_jsonable


@dataclass
class TensorStats:
    name: str
    shape: Tuple[int, ...]
    dtype: str
    numel: int
    nbytes: int
    nonzero: int
    mean: float
    std: float
    min: float
    max: float
    abs_mean: float
    l2_norm: float
    rms: float
    sparsity: float
    finite_fraction: float
    effective_rank: Optional[float] = None
    participation_ratio: Optional[float] = None
    spectral_entropy: Optional[float] = None
    condition_number: Optional[float] = None
    top_singular_values: List[float] = field(default_factory=list)
    top_rows: List[Dict[str, Any]] = field(default_factory=list)
    top_cols: List[Dict[str, Any]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return to_jsonable(
            {
                "name": self.name,
                "shape": list(self.shape),
                "dtype": self.dtype,
                "numel": self.numel,
                "nbytes": self.nbytes,
                "nonzero": self.nonzero,
                "mean": self.mean,
                "std": self.std,
                "min": self.min,
                "max": self.max,
                "abs_mean": self.abs_mean,
                "l2_norm": self.l2_norm,
                "rms": self.rms,
                "sparsity": self.sparsity,
                "finite_fraction": self.finite_fraction,
                "effective_rank": self.effective_rank,
                "participation_ratio": self.participation_ratio,
                "spectral_entropy": self.spectral_entropy,
                "condition_number": self.condition_number,
                "top_singular_values": list(self.top_singular_values),
                "top_rows": list(self.top_rows),
                "top_cols": list(self.top_cols),
                "notes": list(self.notes),
            }
        )


def _numeric_array(arr: np.ndarray) -> Optional[np.ndarray]:
    if arr.dtype.kind == "c":
        return np.abs(arr).astype(np.float64, copy=False)
    if arr.dtype.kind in "fiub":
        return arr.astype(np.float64, copy=False)
    return None


def _top_axis(norms: np.ndarray, top_k: int) -> List[Dict[str, Any]]:
    if norms.size == 0 or top_k <= 0:
        return []
    k = min(int(top_k), int(norms.size))
    order = np.argsort(norms)[-k:][::-1]
    return [{"index": int(i), "norm": float(norms[i])} for i in order]


def tensor_stats(
    name: str,
    arr: np.ndarray,
    top_k: int = 8,
    max_svd_elements: int = 1_000_000,
    compute_svd: bool = True,
) -> TensorStats:
    """Compute descriptive statistics for one tensor."""

    arr = np.asarray(arr)
    numel = int(arr.size)
    nbytes = int(arr.nbytes)
    numeric = _numeric_array(arr)
    notes: List[str] = []

    if numeric is None:
        return TensorStats(
            name=name,
            shape=tuple(arr.shape),
            dtype=str(arr.dtype),
            numel=numel,
            nbytes=nbytes,
            nonzero=0,
            mean=0.0,
            std=0.0,
            min=0.0,
            max=0.0,
            abs_mean=0.0,
            l2_norm=0.0,
            rms=0.0,
            sparsity=0.0,
            finite_fraction=0.0,
            notes=["non-numeric tensor; only shape and size are reported"],
        )

    flat = numeric.ravel()
    if flat.size == 0:
        return TensorStats(
            name=name,
            shape=tuple(arr.shape),
            dtype=str(arr.dtype),
            numel=numel,
            nbytes=nbytes,
            nonzero=0,
            mean=0.0,
            std=0.0,
            min=0.0,
            max=0.0,
            abs_mean=0.0,
            l2_norm=0.0,
            rms=0.0,
            sparsity=0.0,
            finite_fraction=1.0,
            notes=["empty tensor"],
        )

    finite_mask = np.isfinite(flat)
    finite = flat[finite_mask]
    finite_fraction = float(finite.size / flat.size)
    if finite.size == 0:
        notes.append("no finite values")
        finite = np.zeros(1, dtype=np.float64)
    elif finite.size != flat.size:
        notes.append("non-finite values ignored in scalar statistics")

    mean = float(np.mean(finite))
    std = float(np.std(finite))
    minimum = float(np.min(finite))
    maximum = float(np.max(finite))
    abs_mean = float(np.mean(np.abs(finite)))
    l2_norm = float(np.linalg.norm(finite))
    rms = float(np.sqrt(np.mean(np.square(finite))))
    sparsity = float(np.count_nonzero(flat == 0) / flat.size)
    nonzero = int(flat.size - np.count_nonzero(flat == 0))

    effective_rank: Optional[float] = None
    participation_ratio: Optional[float] = None
    spectral_entropy: Optional[float] = None
    condition_number: Optional[float] = None
    top_singular_values: List[float] = []
    top_rows: List[Dict[str, Any]] = []
    top_cols: List[Dict[str, Any]] = []

    if numeric.ndim == 2 and numeric.size > 0 and top_k > 0:
        safe = np.nan_to_num(numeric, nan=0.0, posinf=0.0, neginf=0.0)
        top_rows = _top_axis(np.linalg.norm(safe, axis=1), top_k)
        top_cols = _top_axis(np.linalg.norm(safe, axis=0), top_k)

    if compute_svd and numeric.ndim == 2 and numeric.size > 0:
        if numeric.size > max_svd_elements:
            notes.append(
                f"SVD skipped: {numeric.size} elements exceeds max_svd_elements={max_svd_elements}"
            )
        else:
            try:
                singular = np.linalg.svd(
                    np.nan_to_num(numeric, nan=0.0, posinf=0.0, neginf=0.0),
                    compute_uv=False,
                )
                singular = np.nan_to_num(singular, nan=0.0, posinf=0.0, neginf=0.0)
                singular = np.clip(singular, 0.0, None)
                if singular.size and float(np.sum(singular)) > 0.0:
                    probabilities = singular / float(np.sum(singular))
                    probabilities = probabilities[probabilities > 0.0]
                    entropy = float(-np.sum(probabilities * np.log(probabilities)))
                    effective_rank = float(math.exp(entropy))
                    spectral_entropy = float(entropy / math.log(singular.size)) if singular.size > 1 else 0.0
                    squared = np.square(singular)
                    denominator = float(np.sum(np.square(squared)))
                    participation_ratio = (
                        float(np.square(np.sum(squared)) / denominator) if denominator > 0.0 else None
                    )
                    if singular[-1] > 0.0:
                        condition_number = float(singular[0] / singular[-1])
                    else:
                        condition_number = float("inf")
                    top_singular_values = [float(x) for x in singular[:top_k]]
            except np.linalg.LinAlgError as exc:
                notes.append(f"SVD failed: {exc}")

    return TensorStats(
        name=name,
        shape=tuple(arr.shape),
        dtype=str(arr.dtype),
        numel=numel,
        nbytes=nbytes,
        nonzero=nonzero,
        mean=mean,
        std=std,
        min=minimum,
        max=maximum,
        abs_mean=abs_mean,
        l2_norm=l2_norm,
        rms=rms,
        sparsity=sparsity,
        finite_fraction=finite_fraction,
        effective_rank=effective_rank,
        participation_ratio=participation_ratio,
        spectral_entropy=spectral_entropy,
        condition_number=condition_number,
        top_singular_values=top_singular_values,
        top_rows=top_rows,
        top_cols=top_cols,
        notes=notes,
    )


def bundle_stats(
    bundle: TensorBundle,
    top_k: int = 8,
    max_svd_elements: int = 1_000_000,
    compute_svd: bool = True,
) -> Tuple[List[TensorStats], Dict[str, Any]]:
    """Compute stats for every tensor and a bundle-level summary."""

    all_stats = [
        tensor_stats(
            name,
            arr,
            top_k=top_k,
            max_svd_elements=max_svd_elements,
            compute_svd=compute_svd,
        )
        for name, arr in bundle.tensors.items()
    ]

    total_nonzero = int(sum(s.nonzero for s in all_stats))
    dtype_counts: Dict[str, int] = {}
    for s in all_stats:
        dtype_counts[s.dtype] = dtype_counts.get(s.dtype, 0) + 1

    largest_tensor = max(all_stats, key=lambda s: s.numel, default=None)
    largest_norm = max(all_stats, key=lambda s: s.l2_norm, default=None)

    summary: Dict[str, Any] = {
        "tensor_count": len(all_stats),
        "total_parameters": bundle.total_parameters,
        "total_bytes": bundle.total_bytes,
        "total_nonzero": total_nonzero,
        "global_sparsity": (
            float(1.0 - total_nonzero / bundle.total_parameters)
            if bundle.total_parameters
            else 0.0
        ),
        "dtype_counts": dtype_counts,
        "largest_tensor": (
            {"name": largest_tensor.name, "numel": largest_tensor.numel}
            if largest_tensor is not None
            else None
        ),
        "largest_norm": (
            {"name": largest_norm.name, "l2_norm": largest_norm.l2_norm}
            if largest_norm is not None
            else None
        ),
    }
    return all_stats, summary


def format_stats_text(
    stats: Sequence[TensorStats],
    summary: Dict[str, Any],
    max_tensors: Optional[int] = None,
) -> str:
    """Human/LLM-readable text report for ``inspect``."""

    lines = [
        "# WSP inspection",
        f"# tensors: {summary.get('tensor_count')}",
        f"# parameters: {summary.get('total_parameters'):,}",
        f"# size: {human_bytes(int(summary.get('total_bytes', 0)))}",
        f"# global sparsity: {format_number(summary.get('global_sparsity'))}",
        "",
        "name | shape | dtype | params | norm | mean | std | zeros | eff_rank | top_sv",
    ]
    selected = list(stats)
    if max_tensors is not None and max_tensors >= 0:
        selected = selected[:max_tensors]
    for s in selected:
        effective = "n/a" if s.effective_rank is None else format_number(s.effective_rank)
        top_sv = ",".join(format_number(x, 4) for x in s.top_singular_values[:4]) or "n/a"
        lines.append(
            "{} | {} | {} | {} | {} | {} | {} | {} | {} | {}".format(
                s.name,
                s.shape,
                s.dtype,
                s.numel,
                format_number(s.l2_norm),
                format_number(s.mean),
                format_number(s.std),
                format_number(s.sparsity),
                effective,
                top_sv,
            )
        )
    if max_tensors is not None and len(stats) > len(selected):
        lines.append(f"... [{len(stats) - len(selected)} tensors omitted]")
    return "\n".join(lines)


def explain_tensor(s: TensorStats) -> str:
    """A compact natural-language card for one tensor."""

    parts = [
        f"{s.name}: shape {s.shape}, {s.numel:,} parameters, dtype {s.dtype}.",
        f"Scale: L2 norm {format_number(s.l2_norm)}, RMS {format_number(s.rms)}, "
        f"mean {format_number(s.mean)}, std {format_number(s.std)}, "
        f"range [{format_number(s.min)}, {format_number(s.max)}].",
        f"Sparsity: {format_number(s.sparsity)} zeros.",
    ]
    if s.effective_rank is not None:
        dimensions = s.shape[-1] if s.shape else 0
        parts.append(
            f"Spectrum: effective rank {format_number(s.effective_rank)}"
            + (f" of {dimensions}" if dimensions else "")
            + f", spectral entropy {format_number(s.spectral_entropy)}, "
            + f"condition number {format_number(s.condition_number)}."
        )
    if s.top_rows:
        rows = ", ".join(
            f"{row['index']} (norm {format_number(row['norm'], 4)})" for row in s.top_rows[:5]
        )
        parts.append(f"Largest rows: {rows}.")
    if s.top_cols:
        cols = ", ".join(
            f"{col['index']} (norm {format_number(col['norm'], 4)})" for col in s.top_cols[:5]
        )
        parts.append(f"Largest columns: {cols}.")
    if s.notes:
        parts.append("Notes: " + "; ".join(s.notes) + ".")
    return " ".join(parts)
