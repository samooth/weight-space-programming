"""Jacobian-space helpers for local sensitivity analysis.

This module never trains and never modifies a model. It reads a Jacobian
captured by ``wsp probe --capture jacobian`` and reports:

* the top right-singular directions of ``J`` (eigenvectors of ``JᵀJ``), i.e.
  input directions with the largest first-order effect on the logits;
* the first-order prediction ``J · δx`` for a user-supplied perturbation.

Results are *local linear approximations* and intervention effects, not proofs
of causation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from . import __version__
from .errors import WspError
from .util import to_jsonable


def _matrix(result: Dict[str, Any]) -> np.ndarray:
    jac = result.get("jacobian") or result.get("result", {}).get("jacobian") or {}
    shape = jac.get("shape")
    values = jac.get("values")
    if not isinstance(shape, list) or len(shape) != 2 or not isinstance(values, list):
        raise WspError("no Jacobian in probe result; run with --capture jacobian")
    rows, cols = int(shape[0]), int(shape[1])
    if rows <= 0 or cols <= 0 or len(values) < rows * cols:
        raise WspError("Jacobian payload is incomplete")
    return np.asarray(values[: rows * cols], dtype=np.float64).reshape(rows, cols)


def suggest_directions(result: Dict[str, Any], top_k: int = 3) -> Dict[str, Any]:
    """Return the top sensitivity directions of the captured Jacobian."""

    if int(top_k) < 1:
        raise WspError("top_k must be positive")
    matrix = _matrix(result)
    try:
        _, singular, vt = np.linalg.svd(matrix, full_matrices=False)
    except np.linalg.LinAlgError as exc:
        raise WspError(f"could not decompose the Jacobian: {exc}") from exc

    items: List[Dict[str, Any]] = []
    for index in range(min(int(top_k), len(singular))):
        direction = vt[index]
        norm = float(np.linalg.norm(direction))
        if norm <= 0:
            continue
        unit = direction / norm
        items.append(
            {
                "rank": index + 1,
                "singular_value": float(singular[index]),
                "direction": to_jsonable(unit),
                "predicted_logit_delta_per_unit": to_jsonable(matrix @ unit),
                "largest_components": [
                    {"index": int(i), "value": float(unit[i])}
                    for i in np.argsort(-np.abs(unit))[: min(4, len(unit))]
                ],
            }
        )
    return to_jsonable(
        {
            "tool": "wsp-jspace",
            "version": __version__,
            "status": "not_run",
            "method": "top right-singular vectors of J (eigenvectors of JᵀJ)",
            "shape": list(matrix.shape),
            "directions": items,
            "warning": "Local first-order approximation; edit with --ablate and verify behavior.",
        }
    )


def jacobian_dot(result: Dict[str, Any], delta: Sequence[Any]) -> Dict[str, Any]:
    """Return the first-order prediction ``J · δx``."""

    matrix = _matrix(result)
    vector = np.asarray([float(value) for value in delta], dtype=np.float64)
    if vector.size != matrix.shape[1]:
        raise WspError(
            f"delta has {vector.size} elements; Jacobian expects {matrix.shape[1]}"
        )
    predicted = matrix @ vector
    return to_jsonable(
        {
            "tool": "wsp-jspace",
            "version": __version__,
            "delta": to_jsonable(vector),
            "predicted_logit_delta": to_jsonable(predicted),
            "predicted_norm": float(np.linalg.norm(predicted)),
            "note": "First-order prediction only; re-run the probe to verify the real delta.",
        }
    )
