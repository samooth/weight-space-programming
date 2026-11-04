"""Small shared utilities for the WSP tools."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional

import numpy as np

from .errors import WspError


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp."""

    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy/python objects into JSON-safe values.

    Non-finite floats become ``None`` because strict JSON has no NaN/Infinity.
    """

    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return to_jsonable(obj.item())
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (int, str, bool)) or obj is None:
        return obj
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def json_default(obj: Any) -> Any:
    """Fallback for ``json.dumps``."""

    converted = to_jsonable(obj)
    if converted is obj:
        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")
    return converted


def write_text(path: Path | str, text: str) -> None:
    p = Path(path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def write_json(path: Path | str, obj: Any) -> None:
    write_text(path, json.dumps(to_jsonable(obj), indent=2) + "\n")


def read_json(path: Path | str) -> Any:
    p = Path(path).expanduser()
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise WspError(f"file not found: {p}") from exc
    except json.JSONDecodeError as exc:
        raise WspError(f"invalid JSON in {p}: {exc}") from exc


def estimate_tokens(text: str) -> int:
    """Conservative token estimate: roughly four characters per token."""

    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def truncate_text(text: str, token_budget: int) -> str:
    """Truncate text to an estimated token budget, at a line boundary if possible."""

    if token_budget <= 0:
        return ""
    char_budget = max(0, token_budget * 4)
    if len(text) <= char_budget:
        return text
    clipped = text[:char_budget]
    newline = clipped.rfind("\n")
    if newline > char_budget // 2:
        clipped = clipped[:newline]
    return clipped.rstrip() + "\n... [truncated]"


def format_number(value: Any, digits: int = 6) -> str:
    """Compact, deterministic number formatting for reports."""

    if value is None:
        return "n/a"
    try:
        x = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(x):
        if math.isnan(x):
            return "nan"
        return "inf" if x > 0 else "-inf"
    return f"{x:.{digits}g}"


def load_vector(path: Path | str) -> np.ndarray:
    """Load a numeric vector from .npy, .json, or whitespace/comma-separated text."""

    p = Path(path).expanduser()
    if not p.exists():
        raise WspError(f"vector file not found: {p}")
    suffix = p.suffix.lower()
    if suffix == ".npy":
        return np.load(p, allow_pickle=False)
    if suffix == ".json":
        raw = read_json(p)
        if isinstance(raw, dict):
            for key in ("data", "vector", "values"):
                if key in raw:
                    return np.asarray(raw[key], dtype=np.float64)
            raise WspError(f"{p}: expected one of 'data', 'vector', or 'values'")
        return np.asarray(raw, dtype=np.float64)
    text = p.read_text(encoding="utf-8").replace(",", " ")
    try:
        return np.asarray([float(token) for token in text.split()], dtype=np.float64)
    except ValueError as exc:
        raise WspError(f"{p}: could not parse a numeric vector") from exc


def parse_indices(spec: Optional[str], size: int) -> List[int]:
    """Parse ``1,3,5-7`` or ``1:7`` into a validated list of indices.

    ``None`` or an empty string means "all indices". Negative indices follow
    Python conventions (``-1`` is the last index).
    """

    if spec is None or str(spec).strip() == "":
        return list(range(size))
    result: List[int] = []
    for chunk in str(spec).split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        separator = "-" if "-" in chunk[1:] else (":" if ":" in chunk else None)
        if separator is None:
            indices = [int(chunk)]
        else:
            # Preserve a leading minus sign for negative indices.
            if separator == "-" and chunk.startswith("-"):
                split_at = chunk.find("-", 1)
            else:
                split_at = chunk.find(separator)
            if split_at < 0:
                indices = [int(chunk)]
            else:
                start_s = chunk[:split_at].strip()
                end_s = chunk[split_at + 1 :].strip()
                start = int(start_s) if start_s not in ("", "-") else 0
                end = int(end_s) if end_s not in ("", "-") else size - 1
                if end < start:
                    raise WspError(f"invalid index range: {chunk!r}")
                indices = list(range(start, end + 1))
        for index in indices:
            if index < 0:
                index += size
            if index < 0 or index >= size:
                raise WspError(f"index {index} out of range for size {size}")
            if index not in result:
                result.append(index)
    if not result:
        raise WspError(f"no indices parsed from {spec!r}")
    return result


def human_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(value) < 1024.0 or unit == "TB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{value:.1f} TB"
