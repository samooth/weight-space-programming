"""Audit helpers: verify manifests, budgets and reproducibility for WSP bundles."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import __version__
import numpy as np

from .errors import WspError
from .io import TensorBundle
from .util import to_jsonable, utc_now


def _load_manifest(path: Optional[Path | str]) -> Optional[Dict[str, Any]]:
    if path is None:
        return None
    p = Path(path).expanduser()
    if not p.is_file():
        raise WspError(f"manifest not found: {p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise WspError(f"invalid JSON in {p}: {exc}") from exc
    if not isinstance(raw, dict):
        raise WspError(f"manifest must be a JSON object: {p}")
    return raw


def audit_bundle(
    bundle: TensorBundle,
    *,
    manifest: Optional[Dict[str, Any]] = None,
    max_parameters: Optional[int] = None,
    max_bytes: Optional[int] = None,
    require_finite: bool = True,
) -> Dict[str, Any]:
    """Verify a bundle against an optional manifest and budget limits.

    Returns a structured report with a ``status`` of ``pass`` or ``fail`` and a
    list of ``issues`` (empty on pass).
    """

    issues: List[str] = []
    checks: List[Dict[str, Any]] = []

    # Basic finiteness check.
    if require_finite:
        non_finite: List[str] = []
        for name, arr in bundle.tensors.items():
            if arr.dtype.kind in "fc":
                if not bool(np.isfinite(arr).all()):
                    non_finite.append(name)
        if non_finite:
            issues.append(f"non-finite values in: {', '.join(non_finite)}")
        checks.append({"name": "finite_values", "passed": not non_finite})

    # Manifest verification.
    if manifest is not None:
        expected_fingerprint = manifest.get("fingerprint")
        if expected_fingerprint is not None and expected_fingerprint != bundle.fingerprint():
            issues.append(
                f"fingerprint mismatch: manifest {expected_fingerprint} != bundle {bundle.fingerprint()}"
            )
        checks.append(
            {
                "name": "fingerprint",
                "passed": expected_fingerprint is None or expected_fingerprint == bundle.fingerprint(),
            }
        )

        expected_count = manifest.get("tensor_count")
        if expected_count is not None and int(expected_count) != len(bundle.tensors):
            issues.append(
                f"tensor count mismatch: manifest {expected_count} != bundle {len(bundle.tensors)}"
            )
        checks.append(
            {
                "name": "tensor_count",
                "passed": expected_count is None or int(expected_count) == len(bundle.tensors),
            }
        )

        expected_params = manifest.get("total_parameters")
        if expected_params is not None and int(expected_params) != bundle.total_parameters:
            issues.append(
                f"total parameters mismatch: manifest {expected_params} != bundle {bundle.total_parameters}"
            )
        checks.append(
            {
                "name": "total_parameters",
                "passed": expected_params is None or int(expected_params) == bundle.total_parameters,
            }
        )

        expected_bytes = manifest.get("total_bytes")
        if expected_bytes is not None and int(expected_bytes) != bundle.total_bytes:
            issues.append(
                f"total bytes mismatch: manifest {expected_bytes} != bundle {bundle.total_bytes}"
            )
        checks.append(
            {
                "name": "total_bytes",
                "passed": expected_bytes is None or int(expected_bytes) == bundle.total_bytes,
            }
        )

        expected_tensors = manifest.get("tensors")
        if isinstance(expected_tensors, list):
            by_name = {item.get("name"): item for item in expected_tensors if isinstance(item, dict)}
            for name, arr in bundle.tensors.items():
                exp = by_name.get(name)
                if exp is None:
                    issues.append(f"tensor {name!r} present in bundle but missing from manifest")
                    checks.append({"name": f"tensor:{name}", "passed": False})
                    continue
                ok = True
                if "shape" in exp and list(exp["shape"]) != list(arr.shape):
                    issues.append(f"tensor {name!r}: shape {list(arr.shape)} != manifest {list(exp['shape'])}")
                    ok = False
                if "dtype" in exp and str(exp["dtype"]) != str(arr.dtype):
                    issues.append(f"tensor {name!r}: dtype {arr.dtype} != manifest {exp['dtype']}")
                    ok = False
                if "numel" in exp and int(exp["numel"]) != int(arr.size):
                    issues.append(f"tensor {name!r}: numel {arr.size} != manifest {exp['numel']}")
                    ok = False
                checks.append({"name": f"tensor:{name}", "passed": ok})
            for exp_name in by_name:
                if exp_name not in bundle.tensors:
                    issues.append(f"tensor {exp_name!r} in manifest but missing from bundle")
                    checks.append({"name": f"tensor:{exp_name}", "passed": False})

    # Budget checks.
    if max_parameters is not None:
        if bundle.total_parameters > int(max_parameters):
            issues.append(
                f"budget: {bundle.total_parameters} parameters exceed limit {max_parameters}"
            )
        checks.append(
            {
                "name": "budget_parameters",
                "passed": bundle.total_parameters <= int(max_parameters),
            }
        )
    if max_bytes is not None:
        if bundle.total_bytes > int(max_bytes):
            issues.append(
                f"budget: {bundle.total_bytes} bytes exceed limit {max_bytes}"
            )
        checks.append(
            {
                "name": "budget_bytes",
                "passed": bundle.total_bytes <= int(max_bytes),
            }
        )

    status = "pass" if not issues else "fail"
    return to_jsonable(
        {
            "tool": "wsp-audit",
            "version": __version__,
            "created_utc": utc_now(),
            "status": status,
            "issues": issues,
            "checks": checks,
            "summary": {
                "tensor_count": len(bundle.tensors),
                "total_parameters": bundle.total_parameters,
                "total_bytes": bundle.total_bytes,
                "fingerprint": bundle.fingerprint(),
            },
            "budget": {
                "max_parameters": max_parameters,
                "max_bytes": max_bytes,
            },
        }
    )


def format_audit_text(report: Dict[str, Any]) -> str:
    lines = [f"audit: {report['status']}"]
    summary = report.get("summary", {})
    lines.append(
        f"tensors={summary.get('tensor_count')} parameters={summary.get('total_parameters')} "
        f"bytes={summary.get('total_bytes')}"
    )
    lines.append(f"fingerprint={summary.get('fingerprint')}")
    issues = report.get("issues", [])
    if issues:
        lines.append("issues:")
        for issue in issues:
            lines.append(f"  - {issue}")
    else:
        lines.append("no issues found")
    return "\n".join(lines)