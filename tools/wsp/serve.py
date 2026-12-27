"""Optional local workbench server for WSP (stdlib only).

This is Phase 2 of the web studio plan: a localhost-only server with lazy tensor
slicing, diff/render endpoints, edit preview, and manifest-producing apply.
It deliberately uses only the Python standard library so the core package keeps
its "numpy only" dependency promise; FastAPI remains an optional future extra.
"""

from __future__ import annotations

import argparse
import http.server
import json
import queue
import secrets
import socket
import threading
import time
import urllib.parse
import uuid
from http import HTTPStatus
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from . import __version__
from .diff import diff_bundles
from .edit import (
    EditResult,
    graft,
    merge,
    project_out,
    prune,
    rank1,
    save_edit,
    scale,
)
from .errors import WspError
from .explore import build_explore_html
from .io import TensorBundle, load_bundle, save_bundle
from .probe import probe_bundle
from .render import render_bundle
from .stats import bundle_stats
from .util import to_jsonable, write_text


SUPPORTED_SUFFIXES = {".json", ".npz", ".safetensors", ".pt", ".pth", ".bin", ".npy", ".gguf"}

_EVENT_LOCK = threading.Lock()
_EVENT_QUEUES: List["queue.Queue[Dict[str, Any]]"] = []


def _register_events() -> "queue.Queue[Dict[str, Any]]":
    q: "queue.Queue[Dict[str, Any]]" = queue.Queue()
    with _EVENT_LOCK:
        _EVENT_QUEUES.append(q)
    return q


def _unregister_events(q: "queue.Queue[Dict[str, Any]]") -> None:
    with _EVENT_LOCK:
        if q in _EVENT_QUEUES:
            _EVENT_QUEUES.remove(q)


def _broadcast_event(event: str, data: Any) -> int:
    payload = {"event": event, "data": data, "ts": time.time()}
    with _EVENT_LOCK:
        queues = list(_EVENT_QUEUES)
    for q in queues:
        try:
            q.put_nowait(payload)
        except queue.Full:
            pass
    return len(queues)


def _safe_relative(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise WspError("a relative path is required")
    value = value.strip().replace("\\", "/")
    if value.startswith("/"):
        raise WspError("absolute paths are not allowed")
    parts = [part for part in value.split("/") if part not in ("", ".")]
    if any(part == ".." for part in parts):
        raise WspError("path traversal is not allowed")
    if not parts:
        raise WspError("a relative path is required")
    return "/".join(parts)


def _resolve_under(root: Path, relative: str) -> Path:
    root = root.resolve()
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise WspError("path escapes the allowed root") from exc
    return candidate


def _resolve_model(roots: Sequence[Path], root_index: int, relative: str) -> Path:
    if root_index < 0 or root_index >= len(roots):
        raise WspError("unknown root index")
    relative = _safe_relative(relative)
    path = _resolve_under(roots[root_index], relative)
    if not path.exists():
        raise WspError(f"model not found: {relative}")
    if path.is_file() and path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise WspError(f"unsupported model format: {path.suffix}")
    return path


def _load_model(roots: Sequence[Path], root_index: int, relative: str) -> TensorBundle:
    path = _resolve_model(roots, root_index, relative)
    bundle = load_bundle(path)
    if bundle.source is None:
        bundle.source = str(path)
    return bundle


def _list_models(roots: Sequence[Path]) -> List[Dict[str, Any]]:
    models: List[Dict[str, Any]] = []
    for index, root in enumerate(roots):
        root = root.resolve()
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() not in SUPPORTED_SUFFIXES:
                continue
            try:
                relative = path.relative_to(root).as_posix()
            except ValueError:
                continue
            models.append(
                {
                    "id": f"{index}:{relative}",
                    "root": index,
                    "path": relative,
                    "source": str(path),
                    "size_bytes": path.stat().st_size,
                }
            )
    return models


def _parse_slice(spec: str, shape: Sequence[int]) -> tuple:
    ndim = len(shape)
    if not spec:
        return (slice(None),) * ndim
    if spec.startswith("flat:"):
        # Returns a flat slice as a 1-D array.
        body = spec[len("flat:") :]
        if ":" in body:
            start_s, end_s = body.split(":", 1)
            start = int(start_s) if start_s.strip() else 0
            end = int(end_s) if end_s.strip() else None
        else:
            start = int(body)
            end = start + 1
        # Sentinel handled by caller; here return a marker tuple.
        return ("__flat__", start, end)
    parts = [part.strip() for part in spec.split(",")]
    slices: List[Any] = []
    for part in parts:
        if part == "" or part == ":":
            slices.append(slice(None))
        elif ":" in part:
            start_s, end_s = part.split(":", 1)
            slices.append(
                slice(
                    int(start_s) if start_s.strip() else None,
                    int(end_s) if end_s.strip() else None,
                )
            )
        else:
            slices.append(int(part))
    while len(slices) < ndim:
        slices.append(slice(None))
    return tuple(slices[:ndim])


def _apply_slice(arr: np.ndarray, spec: str) -> np.ndarray:
    parsed = _parse_slice(spec, arr.shape)
    if parsed and parsed[0] == "__flat__":
        flat = np.asarray(arr).ravel()
        start = parsed[1]
        end = parsed[2]
        return flat[start:end]
    return np.asarray(arr)[parsed]


def _tensor_payload(arr: np.ndarray, sliced: np.ndarray) -> Dict[str, Any]:
    return {
        "shape": [int(v) for v in arr.shape],
        "dtype": str(arr.dtype),
        "sliced_shape": [int(v) for v in np.asarray(sliced).shape],
        "values": to_jsonable(sliced),
    }


def _apply_edit_op(bundle: TensorBundle, params: Dict[str, Any]) -> EditResult:
    op = params.get("op")
    tensor = params.get("tensor")
    if not tensor:
        raise WspError("--tensor is required for edit")
    if op == "project_out":
        direction_path = params.get("direction")
        if not direction_path:
            raise WspError("--direction is required for project_out")
        from .util import load_vector

        direction = load_vector(direction_path)
        axis = params.get("axis") or "output"
        strength = float(params.get("strength", 1.0))
        return project_out(bundle, tensor, direction, axis=axis, strength=strength)
    if op == "scale":
        arr = bundle.get(tensor)
        if arr.ndim == 1:
            size = arr.shape[0]
        elif arr.ndim == 2:
            axis = params.get("axis") or "rows"
            size = arr.shape[0] if axis == "rows" else arr.shape[1]
        else:
            raise WspError(f"{tensor}: scale requires a 1-D or 2-D tensor")
        from .util import parse_indices

        indices = (
            parse_indices(params.get("indices"), size)
            if params.get("indices") not in (None, "")
            else None
        )
        factor = float(params.get("factor", 2.0))
        axis = params.get("axis") or "rows"
        return scale(bundle, tensor, factor=factor, indices=indices, axis=axis)
    if op == "rank1":
        if not params.get("u") or not params.get("v"):
            raise WspError("--u and --v are required for rank1")
        from .util import load_vector

        u = load_vector(params["u"])
        v = load_vector(params["v"])
        strength = float(params.get("strength", 1.0))
        return rank1(bundle, tensor, u, v, strength=strength)
    if op == "prune":
        fraction = float(params.get("fraction", 0.1))
        return prune(bundle, tensor, fraction=fraction)
    if op == "merge":
        other_path = params.get("other")
        if not other_path:
            raise WspError("--other is required for merge")
        other = load_bundle(other_path)
        alpha = float(params.get("alpha", 0.5))
        mode = params.get("mode", "interpolate")
        return merge(bundle, other, alpha=alpha, mode=mode)
    if op == "graft":
        tensors = params.get("tensors")
        if not tensors:
            raise WspError("--tensors is required for graft")
        names = [item.strip() for item in str(tensors).split(",") if item.strip()]
        if not names:
            raise WspError("--tensors must name at least one tensor")
        donor = load_bundle(params.get("donor"))
        return graft(bundle, donor, names)
    raise WspError(f"unknown edit operator: {op}")


class WspRequestHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    roots: List[Path] = []
    output_root: Path = Path(".")
    csrf_token: str = ""
    max_request_size: int = 1_000_000

    def log_message(self, format: str, *args: Any) -> None:
        # Keep the server quiet by default; errors still surface.
        return

    def _send_json(self, status: int, payload: Any) -> None:
        data = json.dumps(to_jsonable(payload), ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_text(self, status: int, text: str, content_type: str = "text/plain; charset=utf-8") -> None:
        data = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self) -> Dict[str, Any]:
        length_header = self.headers.get("Content-Length")
        if length_header is None:
            raise WspError("Content-Length is required")
        try:
            length = int(length_header)
        except ValueError as exc:
            raise WspError("invalid Content-Length") from exc
        if length < 0 or length > self.max_request_size:
            raise WspError("request body too large")
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise WspError(f"invalid JSON body: {exc}") from exc
        if not isinstance(payload, dict):
            raise WspError("JSON body must be an object")
        return payload

    def _check_csrf(self) -> None:
        token = self.headers.get("X-CSRF-Token", "")
        if not self.csrf_token or token != self.csrf_token:
            raise WspError("invalid or missing CSRF token")

    def _query(self) -> Dict[str, str]:
        parsed = urllib.parse.urlsplit(self.path)
        return {key: values[-1] for key, values in urllib.parse.parse_qs(parsed.query).items()}

    def _root_index(self, query: Dict[str, str]) -> int:
        raw = query.get("root", "0")
        try:
            return int(raw)
        except ValueError as exc:
            raise WspError("root must be an integer") from exc

    def _model_params(self, query: Dict[str, str]) -> tuple:
        root = self._root_index(query)
        relative = _safe_relative(query.get("path", ""))
        return root, relative

    def _serve_sse(self) -> None:
        q = _register_events()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        try:
            # Initial hello.
            self.wfile.write(b"event: hello\ndata: {}\n\n")
            self.wfile.flush()
            while True:
                try:
                    payload = q.get(timeout=15)
                except queue.Empty:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    continue
                data = json.dumps(to_jsonable(payload), ensure_ascii=False)
                self.wfile.write(f"event: {payload.get('event', 'message')}\ndata: {data}\n\n".encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, socket.timeout):
            pass
        finally:
            _unregister_events(q)

    def _stream_compare(self, body: Dict[str, Any]) -> None:
        """Stream a bounded A/B probe comparison as server-sent events."""

        base_ref = body.get("base")
        edited_ref = body.get("edited")
        if not isinstance(base_ref, dict) or not isinstance(edited_ref, dict):
            raise WspError("base and edited objects are required")
        input_value = body.get("input")
        if input_value is None:
            raise WspError("input is required")
        top_k = int(body.get("top_k", 5))
        max_passes = body.get("max_passes")
        base_bundle = _load_model(
            self.roots, int(base_ref.get("root", 0)), _safe_relative(base_ref.get("path", ""))
        )
        edited_bundle = _load_model(
            self.roots, int(edited_ref.get("root", 0)), _safe_relative(edited_ref.get("path", ""))
        )

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        def emit(event: str, payload: Any) -> None:
            data = json.dumps(to_jsonable(payload), ensure_ascii=False)
            self.wfile.write(f"event: {event}\ndata: {data}\n\n".encode("utf-8"))
            self.wfile.flush()

        try:
            emit(
                "start",
                {
                    "base_fingerprint": base_bundle.fingerprint(),
                    "edited_fingerprint": edited_bundle.fingerprint(),
                    "input": input_value,
                    "max_passes": max_passes,
                },
            )
            behaviors: Dict[str, Dict[str, Any]] = {}
            for side, bundle in (("base", base_bundle), ("edited", edited_bundle)):
                result = probe_bundle(
                    bundle,
                    input_value,
                    capture=["behavior"],
                    top_k=top_k,
                    use_cache=False,
                    max_passes=max_passes,
                )
                behavior = result.behavior
                behaviors[side] = behavior
                emit(
                    side,
                    {
                        "predicted": behavior["predicted"],
                        "predicted_label": behavior["predicted_label"],
                        "entropy": behavior["entropy"],
                        "margin": behavior["margin"],
                        "top_k": behavior["top_k"],
                        "budget_used": result.budget_used,
                    },
                )
            emit(
                "delta",
                {
                    "entropy": behaviors["edited"]["entropy"] - behaviors["base"]["entropy"],
                    "margin": behaviors["edited"]["margin"] - behaviors["base"]["margin"],
                    "prediction_changed": behaviors["edited"]["predicted"]
                    != behaviors["base"]["predicted"],
                },
            )
            emit("done", {"status": "ok"})
            self.close_connection = True
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:
            try:
                emit("error", {"message": str(exc)})
            except (BrokenPipeError, ConnectionResetError):
                pass

    def do_GET(self) -> None:
        self.request.settimeout(30)
        parsed = urllib.parse.urlsplit(self.path)
        route = parsed.path.rstrip("/") or "/"
        query = self._query()
        try:
            if route == "/":
                self._send_text(
                    HTTPStatus.OK,
                    "<!doctype html><html><head><meta charset=utf-8><title>WSP Serve</title></head>"
                    "<body><h1>WSP Serve</h1><p>Localhost-only workbench API. "
                    "Use /api/health, /api/csrf, /api/models.</p></body></html>",
                    "text/html; charset=utf-8",
                )
                return
            if route == "/api/health":
                self._send_json(HTTPStatus.OK, {"status": "ok", "version": __version__, "roots": [str(p) for p in self.roots]})
                return
            if route == "/api/csrf":
                self._send_json(HTTPStatus.OK, {"csrf_token": self.csrf_token})
                return
            if route == "/api/models":
                self._send_json(HTTPStatus.OK, {"models": _list_models(self.roots), "csrf_token": self.csrf_token})
                return
            if route == "/api/events":
                self._serve_sse()
                return
            if route == "/files":
                relative = _safe_relative(query.get("path", ""))
                path = _resolve_under(self.output_root, relative)
                if not path.is_file():
                    raise WspError("file not found")
                data = path.read_bytes()
                content_type = "text/html; charset=utf-8" if path.suffix.lower() in {".html", ".htm"} else "application/octet-stream"
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
                return
            if route == "/api/model":
                root, relative = self._model_params(query)
                bundle = _load_model(self.roots, root, relative)
                self._send_json(HTTPStatus.OK, {"root": root, "path": relative, "manifest": bundle.manifest()})
                return
            if route == "/api/tensor":
                root, relative = self._model_params(query)
                name = query.get("name")
                if not name:
                    raise WspError("name is required")
                bundle = _load_model(self.roots, root, relative)
                if name not in bundle.tensors:
                    raise WspError(f"tensor not found: {name}")
                arr = bundle.tensors[name]
                sliced = _apply_slice(arr, query.get("slice", ""))
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "root": root,
                        "path": relative,
                        "name": name,
                        "slice": query.get("slice", ""),
                        **_tensor_payload(arr, sliced),
                    },
                )
                return
            if route == "/api/gguf":
                from .gguf import open_gguf

                root, relative = self._model_params(query)
                path = _resolve_model(self.roots, root, relative)
                index = open_gguf(path)
                limit = max(0, min(int(query.get("limit", "200")), 5000))
                offset = max(0, int(query.get("offset", "0")))
                names = list(index.tensors)
                selected = names[offset : offset + limit]
                tensors = []
                for name in selected:
                    info = index.tensors[name]
                    tensors.append(
                        {
                            "name": name,
                            "shape": list(info.np_shape),
                            "gguf_dims": list(info.dims),
                            "dtype": info.type_name,
                            "ggml_type_id": info.type_id,
                            "nbytes": info.nbytes,
                            "n_elements": info.n_elements,
                            "shard": Path(info.shard_source).name,
                        }
                    )
                payload = {
                    "root": root,
                    "path": relative,
                    "summary": index.summary(),
                    "tensors": tensors,
                    "offset": offset,
                    "limit": limit,
                    "total_tensors": len(names),
                }
                if query.get("metadata") == "1":
                    payload["metadata"] = to_jsonable(index.metadata)
                self._send_json(HTTPStatus.OK, payload)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
        except WspError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:  # pragma: no cover - defensive
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    def do_POST(self) -> None:
        self.request.settimeout(30)
        parsed = urllib.parse.urlsplit(self.path)
        route = parsed.path.rstrip("/") or "/"
        try:
            self._check_csrf()
            body = self._read_json()
            if route == "/api/compare/stream":
                self._stream_compare(body)
                return
            if route == "/api/diff":
                base = body.get("base")
                edited = body.get("edited")
                if not isinstance(base, dict) or not isinstance(edited, dict):
                    raise WspError("base and edited objects are required")
                base_bundle = _load_model(self.roots, int(base.get("root", 0)), _safe_relative(base.get("path", "")))
                edited_bundle = _load_model(self.roots, int(edited.get("root", 0)), _safe_relative(edited.get("path", "")))
                report = diff_bundles(
                    base_bundle,
                    edited_bundle,
                    top_k=int(body.get("top_k", 8)),
                    max_svd_elements=int(body.get("max_svd_elements", 1_000_000)),
                    compute_svd=bool(body.get("compute_svd", True)),
                    include_fingerprint=bool(body.get("include_fingerprint", True)),
                )
                self._send_json(HTTPStatus.OK, {"report": report.to_dict()})
                return
            if route == "/api/render":
                root = int(body.get("root", 0))
                relative = _safe_relative(body.get("path", ""))
                bundle = _load_model(self.roots, root, relative)
                tokenizer = None
                tokenizer_path = body.get("tokenizer")
                if tokenizer_path:
                    from .probe_hf import load_hf_tokenizer

                    tokenizer = load_hf_tokenizer(_resolve_under(self.roots[root], _safe_relative(tokenizer_path)))
                rendered = render_bundle(
                    bundle,
                    mode=body.get("mode", "auto"),
                    budget=int(body.get("budget", 8000)),
                    top_k=int(body.get("top_k", 64)),
                    full_max_elements=int(body.get("full_max_elements", 200_000)),
                    sparse_quantile=float(body.get("sparse_quantile", 0.99)),
                    tokenizer=tokenizer,
                )
                self._send_json(HTTPStatus.OK, {"root": root, "path": relative, "render": rendered.to_dict()})
                return
            if route == "/api/edits/preview":
                root = int(body.get("root", 0))
                relative = _safe_relative(body.get("path", ""))
                bundle = _load_model(self.roots, root, relative)
                result = _apply_edit_op(bundle, body)
                report = diff_bundles(bundle, result.bundle, compute_svd=False)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "summary": result.summary,
                        "manifest": result.manifest,
                        "diff": report.to_dict(),
                    },
                )
                return
            if route == "/api/edits/apply":
                root = int(body.get("root", 0))
                relative = _safe_relative(body.get("path", ""))
                bundle = _load_model(self.roots, root, relative)
                result = _apply_edit_op(bundle, body)
                out_relative = _safe_relative(body.get("out", ""))
                output_path = _resolve_under(self.output_root, out_relative)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                save_bundle(result.bundle, output_path)
                manifest_path = output_path.with_name(output_path.name + ".manifest.json")
                if body.get("manifest"):
                    manifest_path = _resolve_under(self.output_root, _safe_relative(body["manifest"]))
                write_text(manifest_path, json.dumps(to_jsonable(result.manifest), indent=2) + "\n")
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "out": str(output_path),
                        "manifest": str(manifest_path),
                        "result": result.manifest,
                    },
                )
                return
            if route == "/api/broadcast":
                event = str(body.get("event", "message"))
                data = body.get("data")
                count = _broadcast_event(event, data)
                self._send_json(HTTPStatus.OK, {"delivered": count})
                return
            if route == "/api/tutorial/labs":
                from .microscope import (
                    build_microscope_data,
                    build_microscope_html,
                    view_from_probe,
                )

                root = int(body.get("root", 0))
                relative = _safe_relative(body.get("path", ""))
                bundle = _load_model(self.roots, root, relative)
                input_value = body.get("input")
                if input_value is None:
                    raise WspError("input is required for the tutorial lab")
                top_k = int(body.get("top_k", 5))
                probe_result = probe_bundle(
                    bundle,
                    input_value,
                    capture=["behavior", "logits"],
                    top_k=top_k,
                    use_cache=False,
                )
                view = view_from_probe(
                    probe_result,
                    index=0,
                    input_kind="vector",
                    input_values=probe_result.input,
                    label="tutorial input",
                    captures=["behavior", "logits"],
                )
                microscope_data = build_microscope_data(
                    adapter="numpy-mlp",
                    fingerprint=probe_result.model_fingerprint,
                    architecture=probe_result.architecture,
                    views=[view],
                    title=f"Laboratorio: {relative}",
                    source=relative,
                    captures=["behavior", "logits"],
                    budget={"top_k": top_k, "views": 1, "captures": ["behavior", "logits"]},
                    notes=["Generated on demand by wsp serve."],
                )
                explore_html = build_explore_html(bundle, title=body.get("title"), top_k=body.get("top_k", 32))
                microscope_html = build_microscope_html(microscope_data)
                labs_dir = self.output_root / "labs"
                labs_dir.mkdir(parents=True, exist_ok=True)
                token = uuid.uuid4().hex
                explore_name = f"tutorial_explore_{token}.html"
                microscope_name = f"tutorial_microscope_{token}.html"
                (labs_dir / explore_name).write_text(explore_html, encoding="utf-8")
                (labs_dir / microscope_name).write_text(microscope_html, encoding="utf-8")
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "explore": f"/files?path=labs/{explore_name}",
                        "microscope": f"/files?path=labs/{microscope_name}",
                    },
                )
                return
            if route == "/api/explore":
                root = int(body.get("root", 0))
                relative = _safe_relative(body.get("path", ""))
                bundle = _load_model(self.roots, root, relative)
                compare_bundle = None
                compare = body.get("compare")
                if isinstance(compare, dict):
                    compare_bundle = _load_model(
                        self.roots, int(compare.get("root", root)), _safe_relative(compare.get("path", ""))
                    )
                html = build_explore_html(
                    bundle,
                    compare=compare_bundle,
                    title=body.get("title"),
                    top_k=int(body.get("top_k", 32)),
                    max_elements=int(body.get("max_elements", 200_000)),
                    histogram_bins=int(body.get("histogram_bins", 64)),
                    max_svd_elements=int(body.get("max_svd_elements", 1_000_000)),
                )
                labs_dir = self.output_root / "labs"
                labs_dir.mkdir(parents=True, exist_ok=True)
                filename = f"explore_{uuid.uuid4().hex}.html"
                output_path = labs_dir / filename
                output_path.write_text(html, encoding="utf-8")
                self._send_json(
                    HTTPStatus.OK,
                    {"url": f"/files?path=labs/{filename}", "path": str(output_path)},
                )
                return
            if route == "/api/microscope":
                from .microscope import (
                    build_microscope_data,
                    build_microscope_html,
                    view_from_probe,
                )

                root = int(body.get("root", 0))
                relative = _safe_relative(body.get("path", ""))
                path = _resolve_model(self.roots, root, relative)
                inputs = body.get("inputs") or []
                if isinstance(inputs, (str, int, float)):
                    inputs = [inputs]
                if not inputs:
                    raise WspError("inputs is required")
                if len(inputs) > 16:
                    raise WspError("at most 16 microscope views are supported")
                title = str(body.get("title") or f"WSP Microscope — {relative}")
                top_k = int(body.get("top_k", 5))
                capture = body.get("capture") or ["behavior"]
                if isinstance(capture, str):
                    capture = [item.strip() for item in capture.split(",") if item.strip()]
                results = []
                input_kinds = []
                input_values = []
                input_texts = []
                if path.is_dir() and (path / "config.json").is_file():
                    from .probe_hf import encode_text, load_hf_model, load_hf_tokenizer, probe_hf_model

                    model = load_hf_model(path, device=str(body.get("device", "cpu")))
                    tokenizer = None
                    if any(isinstance(item, str) for item in inputs):
                        tokenizer = load_hf_tokenizer(path)
                    max_tokens = max(1, min(int(body.get("max_tokens", 64)), 256))
                    for item in inputs:
                        if isinstance(item, str):
                            ids = encode_text(tokenizer, item, max_tokens=max_tokens)
                            input_kinds.append("text")
                            input_texts.append(item)
                        else:
                            ids = item
                            input_kinds.append("tokens")
                            input_texts.append(None)
                        input_values.append(ids)
                        results.append(
                            probe_hf_model(
                                model,
                                ids,
                                layers=body.get("layers"),
                                heads=body.get("heads"),
                                capture=capture,
                                top_k=top_k,
                                max_tokens=max_tokens,
                                tokenizer=tokenizer,
                            )
                        )
                    adapter = "hf"
                else:
                    bundle = _load_model(self.roots, root, relative)
                    for item in inputs:
                        input_kinds.append("vector")
                        input_texts.append(None)
                        results.append(
                            probe_bundle(
                                bundle,
                                item,
                                layers=body.get("layers"),
                                capture=capture,
                                activation=str(body.get("activation", "relu")),
                                top_k=top_k,
                                labels=body.get("labels"),
                            )
                        )
                        input_values.append(results[-1].input)
                    adapter = "numpy-mlp"

                views = []
                for index, result in enumerate(results):
                    view = view_from_probe(
                        result,
                        index=index,
                        input_kind=input_kinds[index],
                        input_values=input_values[index],
                        text=input_texts[index],
                        captures=capture,
                    )
                    view["result"]["budget_used"] = result.budget_used
                    views.append(view)

                comparison = None
                compare_ref = body.get("compare")
                if isinstance(compare_ref, dict):
                    if adapter != "numpy-mlp":
                        raise WspError("microscope compare is only supported for weight bundles")
                    edited_bundle = _load_model(
                        self.roots,
                        int(compare_ref.get("root", root)),
                        _safe_relative(compare_ref.get("path", "")),
                    )
                    base_count = len(views)
                    pairs = []
                    for index in range(base_count):
                        edited_result = probe_bundle(
                            edited_bundle,
                            input_values[index],
                            capture=capture,
                            top_k=top_k,
                            use_cache=False,
                            max_passes=body.get("max_passes"),
                        )
                        views[index]["pair"] = index
                        views[index]["side"] = "base"
                        views[index]["label"] = f"base · input {index + 1}"
                        edited_view = view_from_probe(
                            edited_result,
                            index=len(views),
                            input_kind=input_kinds[index],
                            input_values=edited_result.input,
                            captures=capture,
                            label=f"edited · input {index + 1}",
                        )
                        edited_view["pair"] = index
                        edited_view["side"] = "edited"
                        edited_view["result"]["budget_used"] = edited_result.budget_used
                        views.append(edited_view)
                        pairs.append({"base": f"view-{index}", "edited": f"view-{len(views) - 1}"})
                    comparison = {
                        "enabled": True,
                        "pairs": pairs,
                        "base_source": relative,
                        "edited_source": str(compare_ref.get("path", "")),
                    }

                data = build_microscope_data(
                    adapter=adapter,
                    fingerprint=results[0].model_fingerprint,
                    architecture=results[0].architecture,
                    views=views,
                    title=title,
                    source=relative,
                    captures=capture,
                    budget={"top_k": top_k, "views": len(views), "captures": capture},
                    notes=["Generated by wsp serve; see /api/probe for raw results."],
                    comparison=comparison,
                )
                html = build_microscope_html(data)
                labs_dir = self.output_root / "labs"
                labs_dir.mkdir(parents=True, exist_ok=True)
                filename = f"microscope_{uuid.uuid4().hex}.html"
                output_path = labs_dir / filename
                output_path.write_text(html, encoding="utf-8")
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "url": f"/files?path=labs/{filename}",
                        "path": str(output_path),
                        "views": len(views),
                        "adapter": adapter,
                    },
                )
                return
            if route == "/api/probe-hf":
                from .probe_hf import encode_text, load_hf_model, load_hf_tokenizer, probe_hf_model

                root = int(body.get("root", 0))
                relative = _safe_relative(body.get("path") or body.get("model_dir") or "")
                path = _resolve_model(self.roots, root, relative)
                if not path.is_dir() or not (path / "config.json").is_file():
                    raise WspError("probe-hf requires a model directory with config.json")
                device = str(body.get("device", "cpu"))
                if device not in {"cpu", "cuda"}:
                    raise WspError("device must be 'cpu' or 'cuda'")
                max_tokens = max(1, min(int(body.get("max_tokens", 64)), 256))
                model = load_hf_model(path, device=device)
                tokenizer = None
                if body.get("text") is not None:
                    tokenizer = load_hf_tokenizer(path)
                    input_ids = encode_text(tokenizer, str(body["text"]), max_tokens=max_tokens)
                else:
                    input_ids = body.get("input_ids")
                    if input_ids is None:
                        inputs = body.get("inputs")
                        input_ids = inputs[0] if isinstance(inputs, list) and inputs else None
                if input_ids is None:
                    raise WspError("text or input_ids is required")
                result = probe_hf_model(
                    model,
                    input_ids,
                    layers=body.get("layers"),
                    heads=body.get("heads"),
                    capture=body.get("capture"),
                    top_k=int(body.get("top_k", 5)),
                    ablations=body.get("ablate") or body.get("ablations") or [],
                    max_capture_elements=max(
                        1, min(int(body.get("max_capture_elements", 200_000)), 1_000_000)
                    ),
                    max_tokens=max_tokens,
                    tokenizer=tokenizer,
                )
                self._send_json(
                    HTTPStatus.OK,
                    {"root": root, "path": relative, "result": result.to_dict()},
                )
                return
            if route == "/api/jspace":
                from .jspace import jacobian_dot, suggest_directions

                root = int(body.get("root", 0))
                relative = _safe_relative(body.get("path", ""))
                bundle = _load_model(self.roots, root, relative)
                input_value = body.get("input")
                if input_value is None:
                    inputs = body.get("inputs")
                    if isinstance(inputs, list) and inputs:
                        input_value = inputs[0]
                if input_value is None:
                    raise WspError("input is required")
                result = probe_bundle(
                    bundle,
                    input_value,
                    capture=["jacobian", "behavior", "logits"],
                    activation=str(body.get("activation", "relu")),
                    top_k=int(body.get("top_k", 5)),
                    labels=body.get("labels"),
                    max_capture_elements=max(
                        1, min(int(body.get("max_capture_elements", 200_000)), 1_000_000)
                    ),
                    max_passes=body.get("max_passes"),
                    use_cache=bool(body.get("cache", False)),
                )
                delta = body.get("delta")
                if delta is None:
                    analysis = suggest_directions(result.to_dict(), top_k=int(body.get("suggest", 3)))
                else:
                    analysis = jacobian_dot(result.to_dict(), delta)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "root": root,
                        "path": relative,
                        "input": result.input,
                        "behavior": result.behavior,
                        "budget_used": result.budget_used,
                        "jspace": analysis,
                    },
                )
                return
            if route == "/api/probe":
                root = int(body.get("root", 0))
                relative = _safe_relative(body.get("path", ""))
                bundle = _load_model(self.roots, root, relative)
                input_value = body.get("input")
                if input_value is None:
                    inputs = body.get("inputs")
                    if isinstance(inputs, list) and inputs:
                        input_value = inputs[0]
                if input_value is None:
                    raise WspError("input is required")
                result = probe_bundle(
                    bundle,
                    input_value,
                    layers=body.get("layers"),
                    capture=body.get("capture"),
                    activation=str(body.get("activation", "relu")),
                    top_k=int(body.get("top_k", 5)),
                    labels=body.get("labels"),
                    ablations=body.get("ablate") or body.get("ablations") or [],
                    direction=body.get("direction"),
                    max_capture_elements=max(
                        1, min(int(body.get("max_capture_elements", 200_000)), 1_000_000)
                    ),
                    use_cache=bool(body.get("cache", True)),
                )
                self._send_json(
                    HTTPStatus.OK,
                    {"root": root, "path": relative, "result": result.to_dict()},
                )
                return
            if route == "/api/validate":
                model_info = body.get("model")
                view = body.get("view")
                expected_fingerprint = None
                actual_fingerprint = None
                changed_ok = None
                changed_actual = None
                expected_changed = body.get("expected_changed")
                if isinstance(model_info, dict):
                    try:
                        bundle = _load_model(
                            self.roots, int(model_info.get("root", 0)), _safe_relative(model_info.get("path", ""))
                        )
                        expected_fingerprint = bundle.fingerprint()
                        if isinstance(view, dict) and isinstance(view.get("compare"), dict):
                            # Recompute diff against the provided edited model if available.
                            pass
                    except WspError as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                        return
                if isinstance(view, dict):
                    meta = view.get("meta") if isinstance(view.get("meta"), dict) else {}
                    actual_fingerprint = meta.get("fingerprint")
                    if isinstance(view.get("compare"), dict):
                        changed_actual = view["compare"].get("summary", {}).get("changed_params")
                fingerprint_ok = (
                    expected_fingerprint is None
                    or actual_fingerprint is None
                    or expected_fingerprint == actual_fingerprint
                )
                if expected_changed is not None and changed_actual is not None:
                    changed_ok = int(changed_actual) == int(expected_changed)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "fingerprint_ok": fingerprint_ok,
                        "expected_fingerprint": expected_fingerprint,
                        "actual_fingerprint": actual_fingerprint,
                        "changed_ok": changed_ok,
                        "actual_changed": changed_actual,
                        "expected_changed": expected_changed,
                    },
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
        except WspError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:  # pragma: no cover - defensive
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})


class WspServer:
    def __init__(
        self,
        roots: Sequence[Path | str],
        host: str = "127.0.0.1",
        port: int = 7860,
        output_root: Optional[Path | str] = None,
        max_request_size: int = 1_000_000,
        csrf_token: Optional[str] = None,
    ) -> None:
        self.roots = [Path(root).expanduser().resolve() for root in roots]
        if not self.roots:
            raise WspError("at least one --allow-root is required")
        for root in self.roots:
            if not root.exists() or not root.is_dir():
                raise WspError(f"allow-root does not exist or is not a directory: {root}")
        self.host = host
        self.port = port
        self.output_root = Path(output_root).expanduser().resolve() if output_root else self.roots[0]
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.max_request_size = max_request_size
        self.csrf_token = csrf_token or _generate_csrf_token()
        handler = WspRequestHandler
        handler.roots = self.roots
        handler.output_root = self.output_root
        handler.csrf_token = self.csrf_token
        handler.max_request_size = self.max_request_size
        self.httpd = http.server.ThreadingHTTPServer((self.host, self.port), handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_port

    def serve_forever(self) -> None:
        if self.httpd is None:
            raise WspError("server is not initialized")
        self.httpd.serve_forever()

    def shutdown(self) -> None:
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()


def _generate_csrf_token() -> str:
    import secrets

    return secrets.token_urlsafe(32)


def create_server(
    roots: Sequence[Path | str],
    host: str = "127.0.0.1",
    port: int = 7860,
    output_root: Optional[Path | str] = None,
    max_request_size: int = 1_000_000,
    csrf_token: Optional[str] = None,
) -> WspServer:
    return WspServer(
        roots=roots,
        host=host,
        port=port,
        output_root=output_root,
        max_request_size=max_request_size,
        csrf_token=csrf_token,
    )


def run_server(
    roots: Sequence[Path | str],
    host: str = "127.0.0.1",
    port: int = 7860,
    output_root: Optional[Path | str] = None,
    max_request_size: int = 1_000_000,
    csrf_token: Optional[str] = None,
) -> None:
    server = create_server(
        roots=roots,
        host=host,
        port=port,
        output_root=output_root,
        max_request_size=max_request_size,
        csrf_token=csrf_token,
    )
    print(f"wsp serve listening on http://{host}:{port}")
    print(f"allowed roots: {', '.join(str(p) for p in server.roots)}")
    print(f"output root: {server.output_root}")
    print(f"csrf token: {server.csrf_token}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
