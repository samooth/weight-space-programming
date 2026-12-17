"""Command-line interface for the WSP tools."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from . import __version__
from .audit import audit_bundle, format_audit_text
from .diff import diff_bundles
from .edit import EditResult, graft, merge, project_out, prune, rank1, save_edit, scale
from .errors import WspError
from .explore import write_explore
from .io import TensorBundle, load_bundle
from .probe import format_probe_text, parse_input, probe_bundle
from .render import render_bundle
from .report import write_report
from .serve import run_server
from .stats import bundle_stats, format_stats_text
from .util import load_vector, parse_indices, to_jsonable, write_text


def _load(path: str, unsafe_torch_load: bool = False) -> TensorBundle:
    return load_bundle(path, unsafe_torch_load=unsafe_torch_load)


def _default_manifest_path(out: str) -> Path:
    path = Path(out)
    return path.with_name(path.name + ".manifest.json")


def _output(args: argparse.Namespace, text: str, obj: Optional[Any] = None) -> None:
    """Print to stdout or write to ``--out``.

    For commands whose ``--out`` is a report file, this writes the report. For
    edit/merge/graft, the output model is handled separately.
    """

    as_json = bool(getattr(args, "json", False)) and obj is not None
    if as_json:
        payload = json.dumps(to_jsonable(obj), indent=2) + "\n"
    else:
        payload = text.rstrip() + "\n"
    out = getattr(args, "out", None)
    if out:
        write_text(out, payload)
        print(f"wrote {out}")
    else:
        print(payload, end="")


def _print_edit(result: EditResult, out: str, manifest_path: Path, as_json: bool) -> None:
    if as_json:
        print(json.dumps(to_jsonable(result.to_dict()), indent=2))
        return
    print(result.summary)
    print(f"wrote {out}")
    print(f"manifest {manifest_path}")


def cmd_manifest(args: argparse.Namespace) -> int:
    bundle = _load(args.path, args.unsafe_torch_load)
    manifest = bundle.manifest(include_fingerprint=not args.no_hash)
    lines = [
        "# WSP manifest",
        f"source: {bundle.source}",
        f"tensor_count: {manifest['tensor_count']}",
        f"total_parameters: {manifest['total_parameters']:,}",
        f"total_bytes: {manifest['total_bytes']:,}",
    ]
    if "fingerprint" in manifest:
        lines.append(f"fingerprint: {manifest['fingerprint']}")
    lines.append("")
    lines.append("name | shape | dtype | params | bytes")
    for item in manifest["tensors"]:
        lines.append(
            "{} | {} | {} | {} | {}".format(
                item["name"], tuple(item["shape"]), item["dtype"], item["numel"], item["nbytes"]
            )
        )
    _output(args, "\n".join(lines), manifest)
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    bundle = _load(args.path, args.unsafe_torch_load)
    rows = [
        {
            "name": name,
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "numel": int(arr.size),
            "nbytes": int(arr.nbytes),
        }
        for name, arr in bundle.tensors.items()
    ]
    lines = ["name | shape | dtype | params"]
    for row in rows:
        lines.append(
            "{} | {} | {} | {}".format(
                row["name"], tuple(row["shape"]), row["dtype"], row["numel"]
            )
        )
    _output(args, "\n".join(lines), rows)
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    bundle = _load(args.path, args.unsafe_torch_load)
    stats, summary = bundle_stats(
        bundle,
        top_k=args.top_k,
        max_svd_elements=args.max_svd_elements,
        compute_svd=not args.no_svd,
    )
    text_parts = [
        f"# source: {bundle.source}",
        f"# fingerprint: {bundle.fingerprint() if not args.no_hash else 'skipped'}",
        format_stats_text(stats, summary, max_tensors=args.max_tensors),
    ]
    obj = {
        "source": bundle.source,
        "fingerprint": None if args.no_hash else bundle.fingerprint(),
        "summary": summary,
        "tensors": [s.to_dict() for s in stats],
    }
    _output(args, "\n".join(text_parts), obj)
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    bundle = _load(args.path, args.unsafe_torch_load)
    tokenizer = None
    if getattr(args, "tokenizer", None):
        from .probe_hf import load_hf_tokenizer

        tokenizer = load_hf_tokenizer(args.tokenizer)
    if getattr(args, "stream", False):
        from .render import stream_bundle

        out = Path(args.out).expanduser() if getattr(args, "out", None) else None
        if out:
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("w", encoding="utf-8") as handle:
                for chunk in stream_bundle(
                    bundle,
                    mode=args.mode,
                    budget=args.budget,
                    top_k=args.top_k,
                    full_max_elements=args.full_max_elements,
                    sparse_quantile=args.sparse_quantile,
                    tokenizer=tokenizer,
                ):
                    handle.write(chunk)
            print(f"wrote {out}")
        else:
            for chunk in stream_bundle(
                bundle,
                mode=args.mode,
                budget=args.budget,
                top_k=args.top_k,
                full_max_elements=args.full_max_elements,
                sparse_quantile=args.sparse_quantile,
                tokenizer=tokenizer,
            ):
                print(chunk, end="", flush=True)
        return 0

    rendered = render_bundle(
        bundle,
        mode=args.mode,
        budget=args.budget,
        top_k=args.top_k,
        full_max_elements=args.full_max_elements,
        sparse_quantile=args.sparse_quantile,
        tokenizer=tokenizer,
    )
    obj = rendered.to_dict()
    obj["source"] = bundle.source
    _output(args, rendered.text, obj)
    return 0


def cmd_diff(args: argparse.Namespace) -> int:
    base = _load(args.base, args.unsafe_torch_load)
    edited = _load(args.edited, args.unsafe_torch_load)
    report = diff_bundles(
        base,
        edited,
        top_k=args.top_k,
        max_svd_elements=args.max_svd_elements,
        compute_svd=not args.no_svd,
        include_fingerprint=not args.no_hash,
    )
    _output(args, report.to_text(), report.to_dict())
    return 0


def cmd_edit(args: argparse.Namespace) -> int:
    bundle = _load(args.path, args.unsafe_torch_load)
    if not args.tensor:
        raise WspError("--tensor is required for edit")
    if args.op == "project_out":
        if not args.direction:
            raise WspError("--direction is required for project_out")
        axis = args.axis or "output"
        result = project_out(
            bundle,
            args.tensor,
            load_vector(args.direction),
            axis=axis,
            strength=args.strength,
        )
    elif args.op == "scale":
        arr = bundle.get(args.tensor)
        if arr.ndim == 1:
            size = arr.shape[0]
        elif arr.ndim == 2:
            axis = args.axis or "rows"
            size = arr.shape[0] if axis == "rows" else arr.shape[1]
        else:
            raise WspError(f"{args.tensor}: scale requires a 1-D or 2-D tensor")
        indices = parse_indices(args.indices, size) if args.indices else None
        result = scale(
            bundle,
            args.tensor,
            factor=args.factor,
            indices=indices,
            axis=args.axis or "rows",
        )
    elif args.op == "rank1":
        if not args.u or not args.v:
            raise WspError("--u and --v are required for rank1")
        result = rank1(
            bundle,
            args.tensor,
            load_vector(args.u),
            load_vector(args.v),
            strength=args.strength,
        )
    elif args.op == "prune":
        result = prune(bundle, args.tensor, fraction=args.fraction)
    else:
        raise WspError(f"unknown edit operator: {args.op}")

    manifest_path = Path(args.manifest) if args.manifest else _default_manifest_path(args.out)
    save_edit(result, args.out, manifest_path)
    _print_edit(result, args.out, manifest_path, args.json)
    return 0


def cmd_merge(args: argparse.Namespace) -> int:
    base = _load(args.base, args.unsafe_torch_load)
    other = _load(args.other, args.unsafe_torch_load)
    result = merge(base, other, alpha=args.alpha, mode=args.mode)
    manifest_path = Path(args.manifest) if args.manifest else _default_manifest_path(args.out)
    save_edit(result, args.out, manifest_path)
    _print_edit(result, args.out, manifest_path, args.json)
    return 0


def cmd_graft(args: argparse.Namespace) -> int:
    base = _load(args.base, args.unsafe_torch_load)
    donor = _load(args.donor, args.unsafe_torch_load)
    names = [item.strip() for item in args.tensors.split(",") if item.strip()]
    if not names:
        raise WspError("--tensors must name at least one tensor")
    result = graft(base, donor, names)
    manifest_path = Path(args.manifest) if args.manifest else _default_manifest_path(args.out)
    save_edit(result, args.out, manifest_path)
    _print_edit(result, args.out, manifest_path, args.json)
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    bundle = _load(args.path, args.unsafe_torch_load)
    path = write_report(
        bundle,
        args.out,
        title=args.title,
        max_heatmap=args.max_heatmap,
        top_k=args.top_k,
    )
    print(f"wrote {path}")
    return 0


def cmd_gguf(args: argparse.Namespace) -> int:
    from .gguf import open_gguf

    index = open_gguf(Path(args.path).expanduser())
    summary = index.summary()
    if args.json:
        _output(args, "", summary)
    else:
        lines = [
            f"# gguf: {summary['source']}",
            f"version={summary['gguf_version']} shards={summary['n_shards']} tensors={summary['n_tensors']}",
            f"architecture={summary['architecture']} params={summary['total_params']:,} "
            f"mib={summary['total_tensor_mib']} bpw={summary['effective_bpw']}",
        ]
        for quant, info in summary["quant_breakdown"].items():
            lines.append(
                f"  {quant}: tensors={info['tensors']} params={info['params']:,} "
                f"mib={info['mib']} bpw={info['effective_bpw']}"
            )
        _output(args, "\n".join(lines), None)
    return 0


def cmd_fingerprint(args: argparse.Namespace) -> int:
    bundle = _load(args.path, args.unsafe_torch_load)
    print(bundle.fingerprint())
    return 0


def cmd_explore(args: argparse.Namespace) -> int:
    bundle = _load(args.path, args.unsafe_torch_load)
    compare = (
        _load(args.compare, args.unsafe_torch_load)
        if getattr(args, "compare", None)
        else None
    )
    path = write_explore(
        bundle,
        args.out,
        compare=compare,
        title=args.title,
        top_k=args.top_k,
        max_elements=args.max_elements,
        histogram_bins=args.histogram_bins,
        max_svd_elements=args.max_svd_elements,
    )
    print(f"wrote {path}")
    return 0


def _probe_input(args: argparse.Namespace) -> Any:
    if args.input_file:
        path = Path(args.input_file).expanduser()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise WspError(f"input file not found: {path}") from exc
        except json.JSONDecodeError as exc:
            raise WspError(f"invalid JSON in {path}: {exc}") from exc
        if isinstance(raw, dict):
            for key in ("input", "values", "vector"):
                if key in raw:
                    return raw[key]
            raise WspError(f"{path}: expected one of 'input', 'values', or 'vector'")
        return raw
    if args.input is None:
        raise WspError("--input or --input-file is required for probe")
    return parse_input(args.input)


def cmd_probe(args: argparse.Namespace) -> int:
    bundle = _load(args.path, args.unsafe_torch_load)
    labels = (
        [item.strip() for item in args.labels.split(",") if item.strip()]
        if args.labels
        else None
    )
    direction = load_vector(args.direction) if args.direction else None
    result = probe_bundle(
        bundle,
        _probe_input(args),
        layers=args.layers,
        capture=args.capture,
        activation=args.activation,
        top_k=args.top_k,
        labels=labels,
        ablations=args.ablate,
        direction=direction,
        max_capture_elements=args.max_capture_elements,
        cache_dir=args.cache_dir,
        use_cache=not args.no_cache,
        max_passes=args.max_passes,
    )
    if args.json:
        _output(args, "", result.to_dict())
    else:
        _output(args, format_probe_text(result), None)
    return 0


def cmd_probe_hf(args: argparse.Namespace) -> int:
    # Optional imports stay inside the command so core CLI startup remains NumPy-only.
    from .probe_hf import encode_text, load_hf_model, load_hf_tokenizer, probe_hf_model

    model = load_hf_model(args.model_dir, device=args.device)
    tokenizer = None
    if args.text is not None:
        tokenizer = load_hf_tokenizer(args.model_dir)
        input_ids = encode_text(tokenizer, args.text, max_tokens=args.max_tokens)
    else:
        input_ids = args.input_ids
    result = probe_hf_model(
        model,
        input_ids,
        layers=args.layers,
        heads=args.heads,
        capture=args.capture,
        top_k=args.top_k,
        ablations=list(args.ablate_head or []) + list(args.ablate_direction or []),
        max_capture_elements=args.max_capture_elements,
        max_tokens=args.max_tokens,
        max_passes=args.max_passes,
        tokenizer=tokenizer,
    )
    if args.json:
        _output(args, "", result.to_dict())
    else:
        _output(args, format_probe_text(result), None)
    return 0


def _parse_microscope_labels(value: Optional[str]) -> Optional[List[str]]:
    if not value:
        return None
    labels = [item.strip() for item in value.split(",") if item.strip()]
    return labels or None


def _short_microscope_label(text: str, limit: int = 60) -> str:
    cleaned = " ".join(str(text).split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 1] + "…"


def _parse_token_id_values(value: str) -> List[int]:
    try:
        return [int(piece) for piece in value.replace(",", " ").split()]
    except ValueError as exc:
        raise WspError(f"invalid token ids: {value!r}") from exc


def _is_hf_model_dir(path: Path) -> bool:
    return path.is_dir() and (path / "config.json").is_file()


def cmd_microscope(args: argparse.Namespace) -> int:
    from .microscope import (
        MAX_TOP_K,
        MAX_VIEWS,
        build_microscope_data,
        parse_capture,
        view_from_probe,
        write_microscope,
    )

    path = Path(args.path).expanduser()
    if not path.exists():
        raise WspError(f"model path not found: {path}")

    is_hf = _is_hf_model_dir(path)
    adapter = "hf" if is_hf else "numpy-mlp"
    captures = parse_capture(args.capture, adapter)

    top_k = int(args.top_k)
    if top_k < 1 or top_k > MAX_TOP_K:
        raise WspError(f"top-k must be between 1 and {MAX_TOP_K}")
    max_capture = int(args.max_capture_elements)
    if max_capture < 1:
        raise WspError("max-capture-elements must be positive")

    inputs = list(args.input or [])
    texts = list(args.text or [])
    token_specs = list(args.input_ids or [])
    labels = _parse_microscope_labels(args.labels)

    if is_hf:
        if inputs:
            raise WspError("a Hugging Face model directory does not accept --input; use --text or --input-ids")
        if not texts and not token_specs:
            raise WspError("microscope on a Hugging Face model needs --text or --input-ids")
    else:
        if texts or token_specs:
            raise WspError("a weight bundle does not accept --text or --input-ids; use --input")
        if not inputs:
            raise WspError("microscope on a weight bundle needs at least one --input")

    total_views = len(inputs) + len(texts) + len(token_specs)
    if total_views > MAX_VIEWS:
        raise WspError(f"microscope supports at most {MAX_VIEWS} views per page")

    views: List[Dict[str, Any]] = []
    first_result = None

    if is_hf:
        from .probe_hf import encode_text, load_hf_model, load_hf_tokenizer, probe_hf_model

        tokenizer = None
        if texts:
            tokenizer = load_hf_tokenizer(path)
        elif labels is None:
            try:
                tokenizer = load_hf_tokenizer(path)
            except WspError:
                tokenizer = None

        model = load_hf_model(path, device=args.device)
        ablations = list(args.ablate_head or []) + list(args.ablate_direction or [])
        layers = args.layers
        heads = args.heads
        max_tokens = int(args.max_tokens)
        if max_tokens < 1:
            raise WspError("max-tokens must be positive")

        for index, text in enumerate(texts):
            input_ids = encode_text(tokenizer, text, max_tokens=max_tokens)
            result = probe_hf_model(
                model,
                input_ids,
                layers=layers,
                heads=heads,
                capture=captures,
                top_k=top_k,
                ablations=ablations,
                max_capture_elements=max_capture,
                max_tokens=max_tokens,
                max_passes=args.max_passes,
                tokenizer=tokenizer,
                labels=labels,
            )
            if first_result is None:
                first_result = result
            view = view_from_probe(
                result,
                index=len(views),
                input_kind="text",
                input_values=result.input,
                text=text,
                label=_short_microscope_label(text) or f"text {index + 1}",
                captures=captures,
            )
            view["result"]["budget_used"] = result.budget_used
            views.append(view)

        for index, spec in enumerate(token_specs):
            ids = _parse_token_id_values(spec)
            result = probe_hf_model(
                model,
                ids,
                layers=layers,
                heads=heads,
                capture=captures,
                top_k=top_k,
                ablations=ablations,
                max_capture_elements=max_capture,
                max_tokens=max_tokens,
                max_passes=args.max_passes,
                tokenizer=tokenizer,
                labels=labels,
            )
            if first_result is None:
                first_result = result
            view = view_from_probe(
                result,
                index=len(views),
                input_kind="tokens",
                input_values=result.input,
                label=f"tokens {index + 1}",
                captures=captures,
            )
            view["result"]["budget_used"] = result.budget_used
            views.append(view)
    else:
        from .probe import parse_input, probe_bundle

        bundle = _load(path, args.unsafe_torch_load)
        activation = args.activation
        cache_dir = args.cache_dir
        use_cache = not bool(args.no_cache)
        for index, raw_input in enumerate(inputs):
            parsed = parse_input(raw_input)
            result = probe_bundle(
                bundle,
                parsed,
                layers=args.layers,
                capture=captures,
                activation=activation,
                top_k=top_k,
                labels=labels,
                max_capture_elements=max_capture,
                cache_dir=cache_dir,
                use_cache=use_cache,
                max_passes=args.max_passes,
            )
            if first_result is None:
                first_result = result
            view = view_from_probe(
                result,
                index=len(views),
                input_kind="vector",
                input_values=result.input,
                label=f"input {index + 1}",
                captures=captures,
            )
            view["result"]["budget_used"] = result.budget_used
            views.append(view)

    if first_result is None:  # pragma: no cover - validated above
        raise WspError("no microscope views were produced")

    comparison = None
    compare_value = getattr(args, "compare", None)
    if compare_value:
        if is_hf:
            raise WspError("--compare is currently supported only for weight bundles")
        from .probe import parse_input as _parse_microscope_input

        compare_path = Path(compare_value).expanduser()
        edited_bundle = _load(compare_value, args.unsafe_torch_load)
        base_count = len(views)
        pairs = []
        for index in range(base_count):
            result = probe_bundle(
                edited_bundle,
                _parse_microscope_input(inputs[index]),
                layers=args.layers,
                capture=captures,
                activation=args.activation,
                top_k=top_k,
                labels=labels,
                max_capture_elements=max_capture,
                cache_dir=cache_dir,
                use_cache=use_cache,
                max_passes=args.max_passes,
            )
            views[index]["pair"] = index
            views[index]["side"] = "base"
            views[index]["label"] = f"base · input {index + 1}"
            edited_view = view_from_probe(
                result,
                index=len(views),
                input_kind="vector",
                input_values=result.input,
                label=f"edited · input {index + 1}",
                captures=captures,
            )
            edited_view["pair"] = index
            edited_view["side"] = "edited"
            edited_view["result"]["budget_used"] = result.budget_used
            views.append(edited_view)
            pairs.append({"base": f"view-{index}", "edited": f"view-{len(views) - 1}"})
        comparison = {
            "enabled": True,
            "pairs": pairs,
            "base_source": path.name,
            "edited_source": compare_path.name,
        }

    title = args.title or f"WSP Microscope — {path.name}"
    budget: Dict[str, Any] = {
        "top_k": top_k,
        "views": len(views),
        "captures": list(captures),
        "max_capture_elements": max_capture,
    }
    notes: List[str] = []
    if is_hf:
        budget["max_tokens"] = int(args.max_tokens)
        budget["layers"] = args.layers or "all"
        budget["heads"] = args.heads or "all"
        notes.append(
            "Transformer snapshot: each input is probed independently; no KV-cache reuse."
        )
    else:
        budget["activation"] = args.activation
        notes.append(f"MLP snapshot: activation={args.activation}.")

    data = build_microscope_data(
        adapter=adapter,
        fingerprint=first_result.model_fingerprint,
        architecture=first_result.architecture,
        views=views,
        title=title,
        source=path.name,
        captures=captures,
        budget=budget,
        notes=notes,
        comparison=comparison,
    )
    output = write_microscope(data, args.out)
    print(f"wrote {output} ({len(views)} view{'s' if len(views) != 1 else ''})")
    return 0


def cmd_jspace(args: argparse.Namespace) -> int:
    from .jspace import jacobian_dot, suggest_directions

    bundle = _load(args.path, args.unsafe_torch_load)
    labels = (
        [item.strip() for item in args.labels.split(",") if item.strip()]
        if args.labels
        else None
    )
    result = probe_bundle(
        bundle,
        _probe_input(args),
        capture="behavior,jacobian",
        activation=args.activation,
        top_k=int(args.top_k),
        labels=labels,
        max_passes=args.max_passes,
        use_cache=False,
    ).to_dict()
    if args.delta:
        try:
            delta = [float(item) for item in args.delta.split(",") if item.strip()]
        except ValueError as exc:
            raise WspError("--delta must be comma-separated numbers") from exc
        payload = jacobian_dot(result, delta)
    else:
        payload = suggest_directions(result, top_k=int(args.suggest))
    if args.json:
        _output(args, "", payload)
    else:
        lines = [f"jspace: {payload['tool']} · {payload.get('shape', payload.get('delta'))}"]
        if "directions" in payload:
            for item in payload["directions"]:
                lines.append(
                    f"  {item['rank']}: singular={item['singular_value']:.6g} "
                    f"direction={['%.4g' % v for v in item['direction']]}"
                )
        else:
            lines.append(f"  predicted logit delta={payload['predicted_logit_delta']}")
        lines.append(f"  {payload.get('warning', payload.get('note', ''))}")
        _output(args, "\n".join(lines), None)
    return 0


def cmd_mcp(args: argparse.Namespace) -> int:
    from .mcp import serve_stdio

    serve_stdio(args.allow_root, read_only=bool(args.read_only), allow_any=bool(args.allow_any))
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    import json as _json

    from .bench import builtin_tasks, format_bench_text, parse_tasks, run_suite

    if args.tasks:
        path = Path(args.tasks).expanduser()
        if not path.is_file():
            raise WspError(f"task suite not found: {path}")
        try:
            raw = _json.loads(path.read_text(encoding="utf-8"))
        except _json.JSONDecodeError as exc:
            raise WspError(f"invalid JSON in {path}: {exc}") from exc
        tasks = parse_tasks(raw, root=path.parent)
    else:
        tasks = builtin_tasks()

    report = run_suite(tasks, reveal_hidden=bool(args.reveal_hidden))
    if args.json:
        _output(args, "", report)
    else:
        _output(args, format_bench_text(report), None)
    return 0 if report["summary"]["errors"] == 0 else 1


def cmd_audit(args: argparse.Namespace) -> int:
    bundle = _load(args.path, args.unsafe_torch_load)
    manifest = None
    if args.manifest:
        from pathlib import Path as _Path
        import json as _json

        manifest_path = _Path(args.manifest).expanduser()
        try:
            manifest = _json.loads(manifest_path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise WspError(f"manifest not found: {manifest_path}") from exc
        except _json.JSONDecodeError as exc:
            raise WspError(f"invalid JSON in {manifest_path}: {exc}") from exc
    if getattr(args, "against", None):
        from .audit import audit_against, format_against_text

        against_path = Path(args.against).expanduser()
        try:
            against = json.loads(against_path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise WspError(f"manifest not found: {against_path}") from exc
        except json.JSONDecodeError as exc:
            raise WspError(f"invalid JSON in {against_path}: {exc}") from exc
        report = audit_against(bundle, against)
        if args.json:
            _output(args, "", report)
        else:
            _output(args, format_against_text(report), None)
        return 0 if report["status"] == "pass" else 1

    report = audit_bundle(
        bundle,
        manifest=manifest,
        max_parameters=args.max_parameters,
        max_bytes=args.max_bytes,
    )
    if args.json:
        _output(args, "", report)
    else:
        _output(args, format_audit_text(report), None)
    return 0 if report["status"] == "pass" else 1


def cmd_serve(args: argparse.Namespace) -> int:
    run_server(
        roots=args.allow_root,
        host=args.host,
        port=args.port,
        output_root=args.output_root,
        max_request_size=args.max_request_size,
        csrf_token=getattr(args, "csrf_token", None),
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wsp",
        description="Inspect, render, diff, edit, and explore neural network weights.",
    )
    parser.add_argument("--version", action="version", version=f"wsp {__version__}")

    loader = argparse.ArgumentParser(add_help=False)
    loader.add_argument(
        "--unsafe-torch-load",
        action="store_true",
        help="allow unsafe torch.load for checkpoints that fail weights_only=True",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("manifest", parents=[loader], help="describe tensors and hashes")
    p.add_argument("path")
    p.add_argument("--no-hash", action="store_true", help="skip the expensive full fingerprint")
    p.add_argument("--json", action="store_true")
    p.add_argument("--out", help="write JSON or text to this path")
    p.set_defaults(func=cmd_manifest)

    p = sub.add_parser("list", parents=[loader], help="list tensor names and shapes")
    p.add_argument("path")
    p.add_argument("--json", action="store_true")
    p.add_argument("--out", help="write output to this path")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("inspect", parents=[loader], help="activation-free weight statistics")
    p.add_argument("path")
    p.add_argument("--top-k", type=int, default=8, help="top rows/cols/singular values to report")
    p.add_argument("--max-tensors", type=int, default=None, help="limit the number of tensor lines")
    p.add_argument("--max-svd-elements", type=int, default=1_000_000)
    p.add_argument("--no-svd", action="store_true")
    p.add_argument("--no-hash", action="store_true")
    p.add_argument("--json", action="store_true")
    p.add_argument("--out", help="write output to this path")
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser("render", parents=[loader], help="budget-aware text rendering for LLMs")
    p.add_argument("path")
    p.add_argument(
        "--mode",
        choices=["auto", "full", "summary", "cards", "topk", "sparse"],
        default="auto",
    )
    p.add_argument("--budget", type=int, default=8000, help="estimated token budget")
    p.add_argument("--top-k", type=int, default=64)
    p.add_argument("--full-max-elements", type=int, default=200_000)
    p.add_argument("--sparse-quantile", type=float, default=0.99)
    p.add_argument("--tokenizer", help="local HF tokenizer directory for exact token counts")
    p.add_argument("--stream", action="store_true", help="stream the render incrementally (lower memory)")
    p.add_argument("--json", action="store_true")
    p.add_argument("--out", help="write output to this path")
    p.set_defaults(func=cmd_render)

    p = sub.add_parser("diff", parents=[loader], help="semantic diff between two weight bundles")
    p.add_argument("base")
    p.add_argument("edited")
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--max-svd-elements", type=int, default=1_000_000)
    p.add_argument("--no-svd", action="store_true")
    p.add_argument("--no-hash", action="store_true")
    p.add_argument("--json", action="store_true")
    p.add_argument("--out", help="write output to this path")
    p.set_defaults(func=cmd_diff)

    p = sub.add_parser("edit", parents=[loader], help="apply a weight edit primitive")
    p.add_argument("path")
    p.add_argument(
        "--op",
        choices=["project_out", "scale", "rank1", "prune"],
        required=True,
    )
    p.add_argument("--tensor", required=True)
    p.add_argument("--direction", help="direction vector file (.npy, .json, or text)")
    p.add_argument("--axis", help="output/input for project_out; rows/cols for scale")
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--factor", type=float, default=2.0)
    p.add_argument("--indices", help="comma-separated indices or ranges, e.g. 1,3,5-7")
    p.add_argument("--fraction", type=float, default=0.1)
    p.add_argument("--u", help="left vector file for rank1")
    p.add_argument("--v", help="right vector file for rank1")
    p.add_argument("--out", required=True, help="output weight file")
    p.add_argument("--manifest", help="manifest path (default: <out>.manifest.json)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_edit)

    p = sub.add_parser("merge", parents=[loader], help="interpolate or task-arithmetic merge")
    p.add_argument("base")
    p.add_argument("other")
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--mode", choices=["interpolate", "task_arithmetic"], default="interpolate")
    p.add_argument("--out", required=True, help="output weight file")
    p.add_argument("--manifest", help="manifest path (default: <out>.manifest.json)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_merge)

    p = sub.add_parser("graft", parents=[loader], help="copy named tensors from a donor model")
    p.add_argument("base")
    p.add_argument("donor")
    p.add_argument("--tensors", required=True, help="comma-separated tensor names")
    p.add_argument("--out", required=True, help="output weight file")
    p.add_argument("--manifest", help="manifest path (default: <out>.manifest.json)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_graft)

    p = sub.add_parser("report", parents=[loader], help="write a self-contained HTML report")
    p.add_argument("path")
    p.add_argument("--out", required=True, help="output HTML path")
    p.add_argument("--title")
    p.add_argument("--max-heatmap", type=int, default=64)
    p.add_argument("--top-k", type=int, default=8)
    p.set_defaults(func=cmd_report)

    p = sub.add_parser(
        "explore",
        parents=[loader],
        help="write a self-contained interactive HTML weight explorer",
    )
    p.add_argument("path")
    p.add_argument("--out", required=True, help="output HTML path")
    p.add_argument("--compare", help="edited bundle to compare against")
    p.add_argument("--title")
    p.add_argument("--top-k", type=int, default=32, help="singular values and outliers to embed")
    p.add_argument("--max-elements", type=int, default=200_000, help="maximum embedded elements across base and compare bundles")
    p.add_argument("--histogram-bins", type=int, default=64)
    p.add_argument("--max-svd-elements", type=int, default=1_000_000)
    p.set_defaults(func=cmd_explore)

    p = sub.add_parser("probe", parents=[loader], help="run a forward pass and inspect activations/logits")
    p.add_argument("path")
    p.add_argument("--input", help="comma-separated numbers or a JSON array")
    p.add_argument("--input-file", help="JSON file containing an input vector")
    p.add_argument("--layers", help="comma-separated hidden layer indices to capture")
    p.add_argument(
        "--capture",
        default="activations,logits",
        help="comma-separated capture kinds: activations, logits, behavior, jacobian",
    )
    p.add_argument(
        "--activation",
        choices=["relu", "tanh", "gelu", "sigmoid", "identity"],
        default="relu",
    )
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--labels", help="comma-separated output labels")
    p.add_argument(
        "--ablate",
        action="append",
        default=[],
        metavar="SPEC",
        help="neuron:LAYER:NEURON, layer:LAYER, or direction:LAYER (repeatable)",
    )
    p.add_argument("--direction", help="direction vector file for direction ablation")
    p.add_argument("--max-capture-elements", type=int, default=200_000)
    p.add_argument("--max-passes", type=int, help="maximum number of forward passes")
    p.add_argument("--cache-dir", help="probe cache directory (default: ~/.cache/wsp/probe)")
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--json", action="store_true")
    p.add_argument("--out", help="write output to this path")
    p.set_defaults(func=cmd_probe)

    p = sub.add_parser(
        "probe-hf",
        help="optional transformer probe: attention, logit lens, head ablation",
    )
    p.add_argument("model_dir", help="local Hugging Face model directory")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="text to tokenize with the model's tokenizer")
    source.add_argument("--input-ids", help="comma-separated token ids")
    p.add_argument("--layers", help="comma-separated transformer layer indices")
    p.add_argument("--heads", help="comma-separated attention head indices")
    p.add_argument(
        "--capture",
        default="activations,attention,logits,logit_lens",
        help="comma-separated: activations, attention, logits, logit_lens, behavior",
    )
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument(
        "--ablate-head",
        action="append",
        default=[],
        metavar="SPEC",
        help="head:LAYER:HEAD; zero one attention head's output projection (repeatable)",
    )
    p.add_argument(
        "--ablate-direction",
        action="append",
        default=[],
        metavar="SPEC",
        help="direction:LAYER:MODULE:VECTOR[:STRENGTH]; remove a direction from a 2-D weight (repeatable)",
    )
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--max-capture-elements", type=int, default=200_000)
    p.add_argument("--max-passes", type=int, help="maximum number of forward passes")
    p.add_argument("--device", default="cpu")
    p.add_argument("--json", action="store_true")
    p.add_argument("--out", help="write output to this path")
    p.set_defaults(func=cmd_probe_hf)

    p = sub.add_parser(
        "microscope",
        parents=[loader],
        help="write a self-contained microscope snapshot from probe results",
    )
    p.add_argument("path", help="weight bundle path or Hugging Face model directory")
    p.add_argument("--out", required=True, help="output HTML path")
    p.add_argument("--title")
    p.add_argument("--compare", help="edited bundle for a side-by-side A/B snapshot (MLP bundles)")
    p.add_argument(
        "--capture",
        default="behavior",
        help="comma-separated captures: behavior always; plus activations, logits, "
        "jacobian (MLP) or attention, logit_lens (HF)",
    )
    p.add_argument("--top-k", type=int, default=5, help="top logits to embed")
    p.add_argument("--labels", help="comma-separated output labels")
    p.add_argument("--layers", help="comma-separated layer indices")
    p.add_argument("--heads", help="comma-separated attention head indices")
    p.add_argument("--max-tokens", type=int, default=64, help="maximum tokens for text inputs")
    p.add_argument("--max-capture-elements", type=int, default=200_000)
    p.add_argument("--max-passes", type=int, help="maximum number of forward passes")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument(
        "--activation",
        choices=["relu", "tanh", "gelu", "sigmoid", "identity"],
        default="relu",
    )
    p.add_argument("--cache-dir", help="probe cache directory (MLP adapter)")
    p.add_argument("--no-cache", action="store_true", help="disable probe cache (MLP adapter)")
    p.add_argument(
        "--input",
        action="append",
        default=[],
        metavar="VECTOR",
        help="input vector for a weight bundle (repeatable)",
    )
    p.add_argument(
        "--text",
        action="append",
        default=[],
        metavar="TEXT",
        help="text input for a Hugging Face model (repeatable)",
    )
    p.add_argument(
        "--input-ids",
        action="append",
        default=[],
        dest="input_ids",
        metavar="IDS",
        help="comma-separated token ids for a Hugging Face model (repeatable)",
    )
    p.add_argument(
        "--ablate-head",
        action="append",
        default=[],
        metavar="SPEC",
        help="head:LAYER:HEAD ablation for a Hugging Face model (repeatable)",
    )
    p.add_argument(
        "--ablate-direction",
        action="append",
        default=[],
        metavar="SPEC",
        help="direction:LAYER:MODULE:VECTOR[:STRENGTH] ablation (repeatable)",
    )
    p.set_defaults(func=cmd_microscope)

    p = sub.add_parser("jspace", parents=[loader], help="local Jacobian sensitivity analysis")
    p.add_argument("path")
    p.add_argument("--input", help="comma-separated numbers or a JSON array")
    p.add_argument("--input-file", help="JSON file containing an input vector")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--labels", help="comma-separated output labels")
    p.add_argument(
        "--activation",
        choices=["relu", "tanh", "gelu", "sigmoid", "identity"],
        default="relu",
    )
    p.add_argument("--max-passes", type=int, help="maximum number of forward passes")
    p.add_argument("--suggest", type=int, default=3, help="number of sensitivity directions")
    p.add_argument("--delta", help="comma-separated perturbation; report J·delta instead")
    p.add_argument("--json", action="store_true")
    p.add_argument("--out", help="write output to this path")
    p.set_defaults(func=cmd_jspace)

    p = sub.add_parser("mcp", help="run a stdio MCP server exposing WSP tools")
    p.add_argument(
        "--allow-root",
        action="append",
        default=[],
        required=True,
        help="directory allowed for tool path arguments (repeatable)",
    )
    p.add_argument("--read-only", action="store_true", help="disable mutating tools")
    p.add_argument("--allow-any", action="store_true", help="allow any path (unsafe; for local experiments)")
    p.set_defaults(func=cmd_mcp)

    p = sub.add_parser("bench", help="run the WSP-Bench scripted baseline suite")
    p.add_argument("--tasks", help="JSON task suite (default: built-in tiny-mlp suite)")
    p.add_argument("--reveal-hidden", action="store_true", help="include expected values of hidden checks")
    p.add_argument("--json", action="store_true")
    p.add_argument("--out", help="write output to this path")
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("audit", parents=[loader], help="verify a bundle's manifest, budgets and reproducibility")
    p.add_argument("path")
    p.add_argument("--manifest", help="manifest JSON to verify against")
    p.add_argument("--against", help="published tensor-hash manifest for bit-exact reconciliation")
    p.add_argument("--max-parameters", type=int, help="maximum allowed total parameters")
    p.add_argument("--max-bytes", type=int, help="maximum allowed total bytes")
    p.add_argument("--json", action="store_true")
    p.add_argument("--out", help="write output to this path")
    p.set_defaults(func=cmd_audit)

    p = sub.add_parser("serve", parents=[loader], help="run a localhost-only WSP workbench server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--allow-root", nargs="+", required=True, help="directories allowed to load models from")
    p.add_argument("--output-root", help="directory for applied edits (default: first allow-root)")
    p.add_argument("--max-request-size", type=int, default=1_000_000)
    p.add_argument("--csrf-token", help="override the generated CSRF token")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("gguf", help="inspect a GGUF header without decoding tensors")
    p.add_argument("path", help=".gguf file or directory of GGUF shards")
    p.add_argument("--json", action="store_true")
    p.add_argument("--out", help="write output to this path")
    p.set_defaults(func=cmd_gguf)

    p = sub.add_parser("fingerprint", parents=[loader], help="print a deterministic weight hash")
    p.add_argument("path")
    p.set_defaults(func=cmd_fingerprint)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except WspError as exc:
        print(f"wsp: error: {exc}", file=sys.stderr)
        return 2
    except BrokenPipeError:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
