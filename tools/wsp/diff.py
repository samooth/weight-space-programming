"""Semantic weight diffs.

A weight diff is only the beginning. This module reports the changed fraction,
the delta norm, the rank of the delta, and the rows/columns that moved most, so
a reader can decide where to look before spending a forward pass.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .io import TensorBundle
from .util import format_number, to_jsonable


@dataclass
class TensorDiff:
    name: str
    status: str
    base_shape: Tuple[int, ...]
    edited_shape: Tuple[int, ...]
    base_numel: int
    changed_params: int = 0
    changed_fraction: float = 0.0
    delta_norm: float = 0.0
    base_norm: float = 0.0
    relative_delta: float = 0.0
    max_abs_delta: float = 0.0
    finite_fraction: float = 1.0
    delta_rank: Optional[int] = None
    top_delta_singular_values: List[float] = field(default_factory=list)
    top_rows: List[Dict[str, Any]] = field(default_factory=list)
    top_cols: List[Dict[str, Any]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return to_jsonable(
            {
                "name": self.name,
                "status": self.status,
                "base_shape": list(self.base_shape),
                "edited_shape": list(self.edited_shape),
                "base_numel": self.base_numel,
                "changed_params": self.changed_params,
                "changed_fraction": self.changed_fraction,
                "delta_norm": self.delta_norm,
                "base_norm": self.base_norm,
                "relative_delta": self.relative_delta,
                "max_abs_delta": self.max_abs_delta,
                "finite_fraction": self.finite_fraction,
                "delta_rank": self.delta_rank,
                "top_delta_singular_values": list(self.top_delta_singular_values),
                "top_rows": list(self.top_rows),
                "top_cols": list(self.top_cols),
                "notes": list(self.notes),
            }
        )


@dataclass
class DiffReport:
    base_source: Optional[str]
    edited_source: Optional[str]
    base_fingerprint: Optional[str]
    edited_fingerprint: Optional[str]
    summary: Dict[str, Any]
    tensors: List[TensorDiff]
    missing_in_edited: List[str] = field(default_factory=list)
    missing_in_base: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return to_jsonable(
            {
                "base_source": self.base_source,
                "edited_source": self.edited_source,
                "base_fingerprint": self.base_fingerprint,
                "edited_fingerprint": self.edited_fingerprint,
                "summary": self.summary,
                "tensors": [t.to_dict() for t in self.tensors],
                "missing_in_edited": list(self.missing_in_edited),
                "missing_in_base": list(self.missing_in_base),
                "notes": list(self.notes),
            }
        )

    def to_text(self) -> str:
        lines = [
            "# WSP weight diff",
            f"# base: {self.base_source or '<in-memory>'}",
            f"# edited: {self.edited_source or '<in-memory>'}",
        ]
        if self.base_fingerprint:
            lines.append(f"# base fingerprint: {self.base_fingerprint}")
        if self.edited_fingerprint:
            lines.append(f"# edited fingerprint: {self.edited_fingerprint}")
        summary = self.summary
        lines.extend(
            [
                f"# total parameters: {summary.get('total_parameters', 0):,}",
                f"# changed parameters: {summary.get('changed_params', 0):,} "
                f"({format_number(summary.get('changed_fraction', 0.0))})",
                f"# changed tensors: {summary.get('changed_tensors', 0)} / {summary.get('tensor_count', 0)}",
                f"# total delta norm: {format_number(summary.get('total_delta_norm', 0.0))}",
                f"# relative delta: {format_number(summary.get('relative_delta', 0.0))}",
                "",
                "name | status | shape | changed | frac | ||delta|| | rel | max|delta| | delta_rank",
            ]
        )
        for t in self.tensors:
            lines.append(
                "{} | {} | {} | {} | {} | {} | {} | {} | {}".format(
                    t.name,
                    t.status,
                    t.base_shape,
                    t.changed_params,
                    format_number(t.changed_fraction),
                    format_number(t.delta_norm),
                    format_number(t.relative_delta),
                    format_number(t.max_abs_delta),
                    "n/a" if t.delta_rank is None else t.delta_rank,
                )
            )
        if self.missing_in_edited:
            lines.append("")
            lines.append("# missing in edited: " + ", ".join(self.missing_in_edited))
        if self.missing_in_base:
            lines.append("# extra in edited: " + ", ".join(self.missing_in_base))
        top = summary.get("top_tensors") or []
        if top:
            lines.append("")
            lines.append("# top tensors by delta norm")
            for item in top:
                lines.append(
                    "- {}: ||delta||={} changed={} ({})".format(
                        item["name"],
                        format_number(item["delta_norm"]),
                        item["changed_params"],
                        format_number(item["changed_fraction"]),
                    )
                )
        if self.notes:
            lines.append("")
            lines.extend("# note: " + note for note in self.notes)
        return "\n".join(lines)


def _numeric(arr: np.ndarray) -> Optional[np.ndarray]:
    if arr.dtype.kind == "c":
        return arr.astype(np.complex128, copy=False)
    if arr.dtype.kind in "fiub":
        return arr.astype(np.float64, copy=False)
    return None


def _top_axis(norms: np.ndarray, top_k: int) -> List[Dict[str, Any]]:
    if norms.size == 0 or top_k <= 0:
        return []
    k = min(int(top_k), int(norms.size))
    order = np.argsort(norms)[-k:][::-1]
    return [{"index": int(i), "norm": float(norms[i])} for i in order]


def _tensor_diff(
    name: str,
    base: np.ndarray,
    edited: np.ndarray,
    top_k: int,
    max_svd_elements: int,
    compute_svd: bool,
) -> TensorDiff:
    base_numel = int(base.size)
    if base.shape != edited.shape:
        return TensorDiff(
            name=name,
            status="shape_mismatch",
            base_shape=tuple(base.shape),
            edited_shape=tuple(edited.shape),
            base_numel=base_numel,
            changed_params=base_numel,
            changed_fraction=1.0 if base_numel else 0.0,
            notes=[f"shape changed from {base.shape} to {edited.shape}"],
        )

    base_numeric = _numeric(base)
    edited_numeric = _numeric(edited)
    if base_numeric is None or edited_numeric is None:
        return TensorDiff(
            name=name,
            status="non_numeric",
            base_shape=tuple(base.shape),
            edited_shape=tuple(edited.shape),
            base_numel=base_numel,
            notes=["non-numeric tensors cannot be diffed"],
        )

    delta = edited_numeric - base_numeric
    finite_fraction = float(np.mean(np.isfinite(delta))) if delta.size else 1.0
    safe_delta = np.nan_to_num(delta, nan=0.0, posinf=0.0, neginf=0.0)
    safe_base = np.nan_to_num(base_numeric, nan=0.0, posinf=0.0, neginf=0.0)

    changed = int(np.count_nonzero(delta != 0))
    changed_fraction = float(changed / base_numel) if base_numel else 0.0
    delta_norm = float(np.linalg.norm(safe_delta))
    base_norm = float(np.linalg.norm(safe_base))
    relative_delta = float(delta_norm / (base_norm + 1e-12))
    max_abs_delta = float(np.max(np.abs(safe_delta))) if safe_delta.size else 0.0

    top_rows: List[Dict[str, Any]] = []
    top_cols: List[Dict[str, Any]] = []
    if safe_delta.ndim == 2 and safe_delta.size > 0:
        top_rows = _top_axis(np.linalg.norm(safe_delta, axis=1), top_k)
        top_cols = _top_axis(np.linalg.norm(safe_delta, axis=0), top_k)

    delta_rank: Optional[int] = None
    top_singular: List[float] = []
    notes: List[str] = []
    if finite_fraction < 1.0:
        notes.append("non-finite values ignored in norms")
    if compute_svd and safe_delta.ndim == 2 and safe_delta.size > 0:
        if safe_delta.size > max_svd_elements:
            notes.append(
                f"delta SVD skipped: {safe_delta.size} elements exceeds max_svd_elements={max_svd_elements}"
            )
        else:
            try:
                singular = np.linalg.svd(safe_delta, compute_uv=False)
                singular = np.nan_to_num(singular, nan=0.0, posinf=0.0, neginf=0.0)
                singular = np.clip(singular, 0.0, None)
                if singular.size:
                    tolerance = max(float(singular[0]) * 1e-6, 1e-12)
                    delta_rank = int(np.count_nonzero(singular > tolerance))
                    top_singular = [float(x) for x in singular[:top_k]]
            except np.linalg.LinAlgError as exc:
                notes.append(f"delta SVD failed: {exc}")

    status = "changed" if changed > 0 else "unchanged"
    return TensorDiff(
        name=name,
        status=status,
        base_shape=tuple(base.shape),
        edited_shape=tuple(edited.shape),
        base_numel=base_numel,
        changed_params=changed,
        changed_fraction=changed_fraction,
        delta_norm=delta_norm,
        base_norm=base_norm,
        relative_delta=relative_delta,
        max_abs_delta=max_abs_delta,
        finite_fraction=finite_fraction,
        delta_rank=delta_rank,
        top_delta_singular_values=top_singular,
        top_rows=top_rows,
        top_cols=top_cols,
        notes=notes,
    )


def diff_bundles(
    base: TensorBundle,
    edited: TensorBundle,
    top_k: int = 8,
    max_svd_elements: int = 1_000_000,
    compute_svd: bool = True,
    include_fingerprint: bool = True,
) -> DiffReport:
    """Compare two bundles tensor by tensor."""

    base_names = list(base.tensors.keys())
    edited_names = set(edited.tensors.keys())
    missing_in_edited = [name for name in base_names if name not in edited_names]
    missing_in_base = [name for name in edited.tensors.keys() if name not in base.tensors]
    common = [name for name in base_names if name in edited_names]

    diffs = [
        _tensor_diff(
            name,
            base.tensors[name],
            edited.tensors[name],
            top_k=top_k,
            max_svd_elements=max_svd_elements,
            compute_svd=compute_svd,
        )
        for name in common
    ]

    total_parameters = int(sum(t.base_numel for t in diffs))
    changed_params = int(sum(t.changed_params for t in diffs))
    total_delta_norm = float(np.sqrt(sum(t.delta_norm ** 2 for t in diffs)))
    total_base_norm = float(np.sqrt(sum(t.base_norm ** 2 for t in diffs)))
    top_tensors = sorted(diffs, key=lambda t: t.delta_norm, reverse=True)[:top_k]

    summary: Dict[str, Any] = {
        "tensor_count": len(diffs),
        "total_parameters": total_parameters,
        "changed_params": changed_params,
        "changed_fraction": float(changed_params / total_parameters) if total_parameters else 0.0,
        "changed_tensors": int(
            sum(1 for t in diffs if t.status in {"changed", "shape_mismatch"})
        ),
        "total_delta_norm": total_delta_norm,
        "total_base_norm": total_base_norm,
        "relative_delta": float(total_delta_norm / (total_base_norm + 1e-12)),
        "top_tensors": [
            {
                "name": t.name,
                "delta_norm": t.delta_norm,
                "changed_params": t.changed_params,
                "changed_fraction": t.changed_fraction,
            }
            for t in top_tensors
            if t.delta_norm > 0.0
        ],
    }

    notes: List[str] = []
    if missing_in_edited:
        notes.append(f"{len(missing_in_edited)} tensor(s) missing from edited bundle")
    if missing_in_base:
        notes.append(f"{len(missing_in_base)} extra tensor(s) in edited bundle")

    return DiffReport(
        base_source=base.source,
        edited_source=edited.source,
        base_fingerprint=base.fingerprint() if include_fingerprint else None,
        edited_fingerprint=edited.fingerprint() if include_fingerprint else None,
        summary=summary,
        tensors=diffs,
        missing_in_edited=missing_in_edited,
        missing_in_base=missing_in_base,
        notes=notes,
    )
