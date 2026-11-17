"""Budget-aware text renderings of weights for LLM context windows.

The renderer deliberately exposes several modes because no single representation
is best for every task:

``full``     every value (tiny models only)
``summary``  one compact line per tensor
``cards``    short natural-language cards per tensor
``topk``     largest-magnitude values with multi-dimensional indices
``sparse``   values above a magnitude quantile
``auto``     best mode that fits the budget

All output is deterministic. By default token counts are conservative estimates
(roughly four characters per token). Pass a Hugging Face tokenizer to obtain
exact counts for that tokenizer instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .errors import WspError
from .io import TensorBundle
from .stats import TensorStats, bundle_stats, explain_tensor
from .util import estimate_tokens, format_number, to_jsonable, truncate_text


@dataclass
class Rendered:
    text: str
    mode: str
    estimated_tokens: int
    truncated: bool
    included_tensors: int
    total_tensors: int
    notes: List[str] = field(default_factory=list)
    token_counter: str = "estimate"

    def to_dict(self) -> Dict[str, Any]:
        return to_jsonable(
            {
                "text": self.text,
                "mode": self.mode,
                "estimated_tokens": self.estimated_tokens,
                "token_counter": self.token_counter,
                "truncated": self.truncated,
                "included_tensors": self.included_tensors,
                "total_tensors": self.total_tensors,
                "notes": list(self.notes),
            }
        )


def count_tokens(text: str, tokenizer: Optional[Any] = None) -> int:
    """Count tokens with *tokenizer* when provided, else use the estimator."""

    if tokenizer is None:
        return estimate_tokens(text)
    try:
        return int(len(tokenizer.encode(text, add_special_tokens=False)))
    except (TypeError, AttributeError):
        # Some tokenizers do not accept add_special_tokens.
        return int(len(tokenizer.encode(text)))


def truncate_tokens(text: str, budget: int, tokenizer: Optional[Any] = None) -> str:
    """Truncate *text* to *budget* tokens, line-aware when possible."""

    if tokenizer is None:
        return truncate_text(text, budget)
    if count_tokens(text, tokenizer) <= budget:
        return text
    ids = tokenizer.encode(text, add_special_tokens=False)[: max(1, budget)]
    try:
        result = tokenizer.decode(ids, skip_special_tokens=True)
    except TypeError:
        result = tokenizer.decode(ids)
    if result and not result.endswith("\n"):
        result += "\n... [truncated]"
    return result


def _header(bundle: TensorBundle, mode: str, budget: int, tokenizer: Optional[Any] = None) -> str:
    source = bundle.source or "<in-memory>"
    counter = "exact (tokenizer)" if tokenizer is not None else "estimated"
    return "\n".join(
        [
            "# WSP weight rendering",
            f"# source: {source}",
            f"# tensors: {len(bundle.tensors)}; parameters: {bundle.total_parameters:,}; bytes: {bundle.total_bytes:,}",
            f"# mode: {mode}; budget: {budget} tokens ({counter})",
            "# Values are row-major. Token counts are "
            + ("exact for the supplied tokenizer." if tokenizer is not None else "estimates, not tokenizer counts."),
        ]
    )


def _summary_section(s: TensorStats) -> str:
    effective = "n/a" if s.effective_rank is None else format_number(s.effective_rank)
    top_sv = ",".join(format_number(x, 4) for x in s.top_singular_values[:5]) or "n/a"
    return (
        f"- {s.name} | shape={s.shape} dtype={s.dtype} params={s.numel} | "
        f"norm={format_number(s.l2_norm)} rms={format_number(s.rms)} "
        f"mean={format_number(s.mean)} std={format_number(s.std)} "
        f"zeros={format_number(s.sparsity)} | eff_rank={effective} top_sv=[{top_sv}]"
    )


def _card_section(s: TensorStats) -> str:
    return "### " + explain_tensor(s)


def _full_section(name: str, arr: np.ndarray) -> str:
    body = np.array2string(
        arr,
        precision=8,
        floatmode="unique",
        threshold=np.inf,
        max_line_width=200,
        separator=", ",
    )
    return f"## {name} shape={arr.shape} dtype={arr.dtype}\n{body}"


def _topk_section(name: str, arr: np.ndarray, k: int) -> str:
    flat = np.asarray(arr).ravel()
    if flat.size == 0:
        return f"## {name} shape={arr.shape} dtype={arr.dtype}\n(empty)"
    k = max(0, min(int(k), int(flat.size)))
    if k == 0:
        return f"## {name} shape={arr.shape} dtype={arr.dtype}\n(k=0)"
    if k < flat.size:
        candidates = np.argpartition(np.abs(flat), -k)[-k:]
    else:
        candidates = np.arange(flat.size)
    order = candidates[np.lexsort((candidates, -np.abs(flat[candidates])))]
    lines = [
        f"## {name} shape={arr.shape} dtype={arr.dtype} top_k={k}/{flat.size}",
        "flat_index | index | value",
    ]
    for flat_index in order:
        multi = np.unravel_index(int(flat_index), np.asarray(arr).shape)
        lines.append(
            "{} | {} | {}".format(
                int(flat_index),
                tuple(int(x) for x in multi),
                format_number(float(flat[flat_index])),
            )
        )
    return "\n".join(lines)


def _sparse_section(name: str, arr: np.ndarray, quantile: float, k: int) -> str:
    flat = np.asarray(arr).ravel()
    if flat.size == 0:
        return f"## {name} shape={arr.shape} dtype={arr.dtype}\n(empty)"
    magnitudes = np.abs(flat)
    threshold = float(np.quantile(magnitudes, quantile))
    selected = np.flatnonzero(magnitudes > threshold)
    if selected.size == 0:
        selected = np.array([], dtype=np.int64)
    if selected.size > k:
        order = selected[np.lexsort((selected, -magnitudes[selected]))][:k]
    else:
        order = selected[np.lexsort((selected, -magnitudes[selected]))]
    lines = [
        f"## {name} shape={arr.shape} dtype={arr.dtype} sparse q={quantile} threshold>{format_number(threshold)}",
        f"selected={int(order.size)} of {flat.size}",
        "flat_index | index | value",
    ]
    for flat_index in order:
        multi = np.unravel_index(int(flat_index), np.asarray(arr).shape)
        lines.append(
            "{} | {} | {}".format(
                int(flat_index),
                tuple(int(x) for x in multi),
                format_number(float(flat[flat_index])),
            )
        )
    return "\n".join(lines)


def _pack(
    header: str,
    sections: Sequence[str],
    budget: int,
    tokenizer: Optional[Any] = None,
) -> tuple:
    """Pack sections until the budget is reached.

    Returns ``(text, included, omitted, truncated)``.
    """

    if budget <= 0:
        return truncate_tokens(header, 1, tokenizer), 0, len(sections), True
    header_tokens = count_tokens(header, tokenizer)
    if header_tokens > budget:
        return truncate_tokens(header, budget, tokenizer), 0, len(sections), True

    output = [header]
    used = header_tokens
    included = 0
    truncated = False
    for section in sections:
        section_tokens = count_tokens(section, tokenizer)
        if used + section_tokens <= budget:
            output.append(section)
            used += section_tokens
            included += 1
            continue
        if included == 0:
            remaining = max(1, budget - used)
            output.append(truncate_tokens(section, remaining, tokenizer))
            used = budget
            included = 1
            truncated = True
        else:
            truncated = True
        break

    omitted = len(sections) - included
    if omitted > 0 or truncated:
        output.append(
            f"... [render truncated: {included}/{len(sections)} tensor sections included, "
            f"{omitted} omitted, ~{max(0, budget - used)} tokens left]"
        )
    return "\n\n".join(output), included, omitted, truncated


def _sections_for_mode(
    bundle: TensorBundle,
    stats: Sequence[TensorStats],
    mode: str,
    top_k: int,
    sparse_quantile: float,
) -> List[str]:
    stats_by_name = {s.name: s for s in stats}
    sections: List[str] = []
    for name, arr in bundle.tensors.items():
        if mode == "full":
            sections.append(_full_section(name, arr))
        elif mode == "summary":
            section = stats_by_name.get(name)
            if section is not None:
                sections.append(_summary_section(section))
        elif mode == "cards":
            section = stats_by_name.get(name)
            if section is not None:
                sections.append(_card_section(section))
        elif mode == "topk":
            sections.append(_topk_section(name, arr, top_k))
        elif mode == "sparse":
            sections.append(_sparse_section(name, arr, sparse_quantile, top_k))
        else:
            raise WspError(f"unknown render mode: {mode}")
    return sections


def iter_sections(
    bundle: TensorBundle,
    stats: Sequence[TensorStats],
    mode: str,
    top_k: int,
    sparse_quantile: float,
    full_max_elements: int,
) -> Any:
    """Yield one rendered section at a time (lazy, memory-bounded).

    Unlike :func:`_sections_for_mode`, this does not build the full list of
    sections before returning. For ``full`` mode oversized tensors are skipped
    with an explicit note instead of being materialised into a huge string.
    """

    stats_by_name = {s.name: s for s in stats}
    for name, arr in bundle.tensors.items():
        if mode == "full":
            if int(arr.size) > full_max_elements:
                yield f"### {name} — omitted: {arr.size:,} values exceed full_max_elements={full_max_elements:,}"
                continue
            yield _full_section(name, arr)
        elif mode == "summary":
            section = stats_by_name.get(name)
            if section is not None:
                yield _summary_section(section)
        elif mode == "cards":
            section = stats_by_name.get(name)
            if section is not None:
                yield _card_section(section)
        elif mode == "topk":
            yield _topk_section(name, arr, top_k)
        elif mode == "sparse":
            yield _sparse_section(name, arr, sparse_quantile, top_k)
        else:
            raise WspError(f"unknown render mode: {mode}")


def stream_bundle(
    bundle: TensorBundle,
    mode: str = "auto",
    budget: int = 8000,
    stats: Optional[Sequence[TensorStats]] = None,
    top_k: int = 64,
    full_max_elements: int = 200_000,
    sparse_quantile: float = 0.99,
    tokenizer: Optional[Any] = None,
) -> Any:
    """Yield rendering chunks incrementally under a token budget.

    This is the streaming counterpart of :func:`render_bundle`. It yields the
    header first, then one section at a time, and stops as soon as the budget is
    exhausted. It never builds the complete document in memory.
    """

    if stats is None:
        stats = (
            bundle_stats(bundle, top_k=min(top_k, 8))[0]
            if mode in {"summary", "cards", "auto"}
            else []
        )
    if mode == "auto":
        mode = "cards" if bundle.total_parameters > full_max_elements else "full"

    header = _header(bundle, mode, budget, tokenizer)
    yield header
    used = count_tokens(header, tokenizer)
    if used > budget:
        yield truncate_tokens(header, budget, tokenizer)
        return

    included = 0
    total = len(bundle.tensors)
    for section in iter_sections(bundle, stats, mode, top_k, sparse_quantile, full_max_elements):
        section_tokens = count_tokens(section, tokenizer)
        if used + section_tokens <= budget:
            yield "\n\n" + section
            used += section_tokens
            included += 1
            continue
        if included == 0:
            remaining = max(1, budget - used)
            yield "\n\n" + truncate_tokens(section, remaining, tokenizer)
            included = 1
        break
    omitted = total - included
    if omitted > 0:
        yield (
            f"\n\n... [stream truncated: {included}/{total} tensor sections included, "
            f"{omitted} omitted]"
        )


def render_bundle(
    bundle: TensorBundle,
    mode: str = "auto",
    budget: int = 8000,
    stats: Optional[Sequence[TensorStats]] = None,
    top_k: int = 64,
    full_max_elements: int = 200_000,
    sparse_quantile: float = 0.99,
    tokenizer: Optional[Any] = None,
) -> Rendered:
    """Render a bundle under a token budget.

    When *tokenizer* is supplied (a Hugging Face tokenizer), token counts and
    truncation are exact for that tokenizer. Otherwise a conservative
    characters/4 estimate is used.
    """

    if stats is None:
        # ``full``, ``topk``, and ``sparse`` do not use statistics; avoid paying
        # for SVDs when the caller asked for raw values only.
        stats = (
            bundle_stats(bundle, top_k=min(top_k, 8))[0]
            if mode in {"summary", "cards", "auto"}
            else []
        )

    if mode == "auto":
        candidates = ["full", "cards", "summary", "topk"]
        fallback: Optional[Rendered] = None
        for candidate in candidates:
            if candidate == "full" and bundle.total_parameters > full_max_elements:
                continue
            rendered = _render_mode(
                bundle,
                stats,
                candidate,
                budget,
                top_k,
                sparse_quantile,
                full_max_elements,
                tokenizer,
            )
            if not rendered.truncated:
                return rendered
            if fallback is None:
                fallback = rendered
        if fallback is not None:
            return fallback
        raise WspError("could not render the bundle; try increasing --budget")

    return _render_mode(bundle, stats, mode, budget, top_k, sparse_quantile, full_max_elements, tokenizer)


def _render_mode(
    bundle: TensorBundle,
    stats: Sequence[TensorStats],
    mode: str,
    budget: int,
    top_k: int,
    sparse_quantile: float,
    full_max_elements: int,
    tokenizer: Optional[Any] = None,
) -> Rendered:
    if mode == "full" and bundle.total_parameters > full_max_elements:
        raise WspError(
            f"full rendering is limited to {full_max_elements:,} parameters; "
            "use --mode summary or --mode cards"
        )
    sections = _sections_for_mode(bundle, stats, mode, top_k, sparse_quantile)
    text, included, omitted, truncated = _pack(
        _header(bundle, mode, budget, tokenizer), sections, budget, tokenizer
    )
    notes: List[str] = []
    if truncated:
        notes.append(f"{omitted} tensor section(s) omitted to fit the token budget")
    return Rendered(
        text=text,
        mode=mode,
        estimated_tokens=count_tokens(text, tokenizer),
        truncated=truncated,
        included_tensors=included,
        total_tensors=len(bundle.tensors),
        notes=notes,
        token_counter="tokenizer" if tokenizer is not None else "estimate",
    )
