"""Build a self-contained microscope snapshot from probe results.

This is M1 of the microscope plan in ``docs/13-microscope.md``: a read-only
behavior panel with one or more precomputed inputs, top-k logits, entropy and
margin. The HTML is offline, has no external assets, and embeds every view so the
input selector works without a server.

The module does not run models itself. The CLI calls ``probe_bundle`` or
``probe_hf_model`` and passes the resulting ``ProbeResult`` objects here.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from . import __version__
from .errors import WspError
from .probe import ProbeResult
from .util import to_jsonable, utc_now

TEMPLATE_PATH = Path(__file__).with_name("templates") / "microscope.html"
DEFAULT_CAPTURE = ("behavior",)
DEFAULT_TOP_K = 5
MAX_VIEWS = 16
MAX_TOP_K = 50


def _cache_summary(result: ProbeResult) -> Dict[str, Any]:
    """Keep only portable cache fields; omit local filesystem paths."""

    cache = result.to_dict().get("cache", {})
    summary = {
        "enabled": bool(cache.get("enabled", False)),
        "hit": bool(cache.get("hit", False)),
    }
    if cache.get("key"):
        summary["key"] = cache["key"]
    return summary


def view_from_probe(
    result: ProbeResult,
    *,
    index: int,
    input_kind: str,
    input_values: Sequence[Any],
    text: Optional[str] = None,
    label: Optional[str] = None,
    captures: Sequence[str] = DEFAULT_CAPTURE,
) -> Dict[str, Any]:
    """Convert one probe result into a microscope view.

    Fields outside the requested capture set are omitted to keep the snapshot
    small. Behavior is always included because it powers the M1 panel.
    """

    if index < 0:
        raise WspError("view index must be non-negative")
    if input_kind not in {"vector", "text", "tokens"}:
        raise WspError(f"unknown input kind {input_kind!r}")

    data = result.to_dict()
    capture_set = set(captures)
    view: Dict[str, Any] = {
        "id": f"view-{index}",
        "label": label or f"input {index + 1}",
        "input": {
            "kind": input_kind,
            "values": to_jsonable(list(input_values)),
        },
        "result": {
            "model_fingerprint": data["model_fingerprint"],
            "architecture": data["architecture"],
            "layers": data["layers"],
            "input": data["input"],
            "behavior": data["behavior"],
            "cache": _cache_summary(result),
            "notes": list(data.get("notes", [])),
        },
    }
    if text is not None:
        view["input"]["text"] = str(text)
    if "logits" in capture_set:
        view["result"]["logits"] = data["logits"]
        view["result"]["probabilities"] = data["probabilities"]
    if "activations" in capture_set:
        view["result"]["activations"] = data["activations"]
    if "attention" in capture_set:
        view["result"]["attention"] = data["attention"]
    if "logit_lens" in capture_set:
        view["result"]["logit_lens"] = data["logit_lens"]
    if "jacobian" in capture_set:
        view["result"]["jacobian"] = data["jacobian"]
        view["result"]["jacobians"] = data["jacobians"]
    return to_jsonable(view)


def parse_capture(value: Any, adapter: str) -> List[str]:
    """Normalize and validate a capture selection for the chosen adapter."""

    if value in (None, "", []):
        return list(DEFAULT_CAPTURE)
    if isinstance(value, str):
        items = [part.strip().lower() for part in value.split(",") if part.strip()]
    elif isinstance(value, (list, tuple)):
        items = [str(part).strip().lower() for part in value]
    else:
        raise WspError("capture must be a list or comma-separated string")
    if not items:
        raise WspError("no capture kinds selected")

    if adapter == "numpy-mlp":
        allowed = {"activations", "logits", "behavior", "jacobian"}
    elif adapter == "hf":
        allowed = {"activations", "attention", "logits", "logit_lens", "behavior"}
    else:
        raise WspError(f"unknown adapter {adapter!r}")

    unknown = [item for item in items if item not in allowed]
    if unknown:
        raise WspError(
            f"unknown capture kind(s) for {adapter}: {', '.join(unknown)}; "
            f"choose from {', '.join(sorted(allowed))}"
        )
    return list(dict.fromkeys(items))


def build_microscope_data(
    *,
    adapter: str,
    fingerprint: str,
    architecture: Dict[str, Any],
    views: Sequence[Dict[str, Any]],
    title: Optional[str] = None,
    source: Optional[str] = None,
    captures: Sequence[str] = DEFAULT_CAPTURE,
    budget: Optional[Dict[str, Any]] = None,
    notes: Sequence[str] = (),
    comparison: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the JSON payload embedded in the microscope page."""

    if adapter not in {"numpy-mlp", "hf"}:
        raise WspError(f"unknown adapter {adapter!r}")
    if not views:
        raise WspError("at least one microscope view is required")
    if len(views) > MAX_VIEWS:
        raise WspError(f"microscope supports at most {MAX_VIEWS} views per page")
    if not fingerprint:
        raise WspError("model fingerprint is required")

    page_title = str(title or "WSP Microscope")
    payload = {
        "tool": "wsp-microscope",
        "version": __version__,
        "created_utc": utc_now(),
        "meta": {
            "title": page_title,
            "view_count": len(views),
            "captures": list(captures),
            "tool_version": __version__,
        },
        "model": {
            "adapter": adapter,
            "fingerprint": str(fingerprint),
            "source": source,
            "architecture": architecture,
        },
        "budget": budget or {},
        "views": list(views),
        "comparison": comparison,
        "notes": [str(note) for note in notes],
        "verification": {"status": "not_run"},
    }
    return to_jsonable(payload)


def build_microscope_html(data: Dict[str, Any]) -> str:
    """Return a self-contained microscope HTML document."""

    if not TEMPLATE_PATH.exists():
        raise WspError(f"microscope template not found: {TEMPLATE_PATH}")
    if not isinstance(data, dict) or not data.get("views"):
        raise WspError("microscope data must contain at least one view")
    page_title = str(data.get("meta", {}).get("title") or "WSP Microscope")
    data_json = json.dumps(
        to_jsonable(data),
        ensure_ascii=False,
        separators=(",", ":"),
    ).replace("</", "<\\/")
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    return template.replace("__WSP_TITLE__", html.escape(page_title)).replace(
        "__WSP_DATA__", data_json
    )


def write_microscope(data: Dict[str, Any], path: Path | str) -> Path:
    """Write the microscope page and return its path."""

    output = Path(path).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(build_microscope_html(data), encoding="utf-8")
    return output
