"""Optional transformer probe adapter (Phase 3, P2).

This module is imported only by the ``probe-hf`` command and the optional server
endpoint. It requires ``torch`` and ``transformers``; the core NumPy MLP probe in
``wsp.probe`` does not. Models are loaded from local directories only
(``local_files_only=True``) and remote code is never enabled.

Head ablation zeroes the output-projection columns belonging to one attention
head. That is an intervention on the model's computation, not proof that the head
is the unique cause of a behavior.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .errors import WspError
from .probe import (
    DEFAULT_MAX_CAPTURE_ELEMENTS,
    ForwardBudget,
    ProbeResult,
    _array_payload,
    _behavior,
    _softmax,
    _summary,
)
from .util import to_jsonable, utc_now

HF_CAPTURE_KINDS = ("activations", "attention", "logits", "logit_lens", "behavior")
DEFAULT_HF_CAPTURE = HF_CAPTURE_KINDS
DEFAULT_MAX_TOKENS = 64
MAX_ATTENTION_CAPTURES = 256


def _require_optional() -> Tuple[Any, Any]:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise WspError(
            "transformer probes require torch; install with "
            "`pip install -e '.[hf]'` from the tools directory"
        ) from exc
    try:
        import transformers
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise WspError(
            "transformer probes require transformers; install with "
            "`pip install -e '.[hf]'` from the tools directory"
        ) from exc
    return torch, transformers


def _dtype_keyword(transformers: Any) -> str:
    """Return the dtype keyword supported by this transformers version.

    ``dtype`` replaced ``torch_dtype`` in transformers 4.56. The old keyword is
    still accepted but emits a deprecation warning on newer releases.
    """

    version = str(getattr(transformers, "__version__", "0"))
    parts: List[int] = []
    for piece in version.split(".")[:2]:
        digits = "".join(character for character in piece if character.isdigit())
        parts.append(int(digits) if digits else 0)
    while len(parts) < 2:
        parts.append(0)
    return "dtype" if tuple(parts) >= (4, 56) else "torch_dtype"


def load_hf_model(model_dir: Path | str, device: str = "cpu") -> Any:
    """Load a local causal language model without remote code or downloads."""

    torch, transformers = _require_optional()
    if device not in {"cpu", "cuda"}:
        raise WspError("device must be 'cpu' or 'cuda'")
    path = Path(model_dir).expanduser()
    if not path.is_dir():
        raise WspError(f"model directory not found: {path}")
    if not (path / "config.json").is_file():
        raise WspError(f"{path}: config.json not found; expected a Hugging Face model directory")

    kwargs: Dict[str, Any] = {
        "local_files_only": True,
        "trust_remote_code": False,
        "attn_implementation": "eager",
        _dtype_keyword(transformers): torch.float32,
    }
    try:
        model = transformers.AutoModelForCausalLM.from_pretrained(str(path), **kwargs)
    except TypeError:
        # Older transformers versions do not accept attn_implementation here.
        kwargs.pop("attn_implementation", None)
        try:
            model = transformers.AutoModelForCausalLM.from_pretrained(str(path), **kwargs)
        except Exception as exc:
            raise WspError(f"could not load transformer model from {path}: {exc}") from exc
    except Exception as exc:
        raise WspError(f"could not load transformer model from {path}: {exc}") from exc
    try:
        model.to(device)
        model.eval()
    except Exception as exc:
        raise WspError(f"could not move model to {device}: {exc}") from exc
    return model


def load_hf_tokenizer(model_dir: Path | str) -> Any:
    """Load the matching local tokenizer, if one is present."""

    _, transformers = _require_optional()
    path = Path(model_dir).expanduser()
    try:
        return transformers.AutoTokenizer.from_pretrained(
            str(path), local_files_only=True, trust_remote_code=False
        )
    except Exception as exc:
        raise WspError(f"could not load tokenizer from {path}: {exc}") from exc


def encode_text(tokenizer: Any, text: str, max_tokens: int = DEFAULT_MAX_TOKENS) -> List[int]:
    if not isinstance(text, str) or not text:
        raise WspError("text input is empty")
    try:
        encoded = tokenizer(text, truncation=True, max_length=max_tokens)
    except Exception as exc:
        raise WspError(f"tokenizer failed: {exc}") from exc
    ids = encoded.get("input_ids") if isinstance(encoded, dict) else None
    if ids is None:
        raise WspError("tokenizer did not return input_ids")
    if isinstance(ids, list) and ids and isinstance(ids[0], list):
        ids = ids[0]
    return _parse_ids(ids, max_tokens=max_tokens)


def _parse_ids(value: Any, max_tokens: int = DEFAULT_MAX_TOKENS) -> List[int]:
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise WspError("input ids are empty")
        try:
            values = [int(token) for token in text.replace(",", " ").split()]
        except ValueError as exc:
            raise WspError("input ids must be comma-separated integers") from exc
    elif isinstance(value, (list, tuple, np.ndarray)):
        try:
            values = [int(token) for token in np.asarray(value).ravel()]
        except (TypeError, ValueError) as exc:
            raise WspError("input ids must be integers") from exc
    else:
        raise WspError("input ids must be a list or comma-separated string")
    if not values:
        raise WspError("input ids are empty")
    if any(token < 0 for token in values):
        raise WspError("input ids must be non-negative")
    if len(values) > max_tokens:
        raise WspError(f"input has {len(values)} tokens; limit is {max_tokens}")
    return values


def _parse_indices(value: Any, count: int, label: str) -> List[int]:
    if value in (None, "", []):
        return list(range(count))
    if isinstance(value, str):
        raw = [part.strip() for part in value.split(",") if part.strip()]
        try:
            requested = [int(part) for part in raw]
        except ValueError as exc:
            raise WspError(f"{label} must be comma-separated integers") from exc
    elif isinstance(value, (list, tuple)):
        try:
            requested = [int(part) for part in value]
        except (TypeError, ValueError) as exc:
            raise WspError(f"{label} must contain integers") from exc
    else:
        raise WspError(f"{label} must be a list or comma-separated string")

    selected: List[int] = []
    for index in requested:
        if index < 0:
            index += count
        if index < 0 or index >= count:
            raise WspError(f"{label} index {index} out of range (0..{count - 1})")
        if index not in selected:
            selected.append(index)
    if not selected:
        raise WspError(f"no {label} selected")
    return selected


def _parse_capture(value: Any) -> Tuple[str, ...]:
    if value in (None, "", []):
        return DEFAULT_HF_CAPTURE
    if isinstance(value, str):
        items = [part.strip().lower() for part in value.split(",") if part.strip()]
    elif isinstance(value, (list, tuple)):
        items = [str(part).strip().lower() for part in value]
    else:
        raise WspError("capture must be a list or comma-separated string")
    unknown = [item for item in items if item not in HF_CAPTURE_KINDS]
    if unknown:
        raise WspError(
            f"unknown capture kind(s): {', '.join(unknown)}; "
            f"choose from {', '.join(HF_CAPTURE_KINDS)}"
        )
    return tuple(dict.fromkeys(items))


def _model_device(model: Any) -> Any:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return "cpu"


def _find_layers(model: Any) -> List[Any]:
    paths = (
        ("transformer", "h"),
        ("gpt_neox", "layers"),
        ("model", "layers"),
        ("bert", "encoder", "layer"),
        ("roberta", "encoder", "layer"),
        ("xlm_roberta", "encoder", "layer"),
        ("deberta", "encoder", "layer"),
    )
    for path in paths:
        current = model
        for part in path:
            current = getattr(current, part, None)
            if current is None:
                break
        if current is not None and len(current) > 0:
            return list(current)

    fallback = []
    for module in model.modules():
        if module is model:
            continue
        if _find_attention(module) is not None:
            fallback.append(module)
    if fallback:
        return fallback
    raise WspError(
        "could not locate transformer layers; the model architecture is not supported "
        "by the minimal adapter"
    )


def _find_attention(layer: Any) -> Optional[Any]:
    for name in ("self_attn", "attn", "attention"):
        module = getattr(layer, name, None)
        if module is not None and _find_output_projection(module) is not None:
            return module
    return None


def _find_output_projection(attention: Any) -> Optional[Any]:
    for name in ("o_proj", "c_proj", "out_proj", "dense", "output"):
        module = getattr(attention, name, None)
        if module is not None and hasattr(module, "weight") and getattr(module.weight, "ndim", 0) == 2:
            return module
    return None


def _config_int(config: Any, names: Sequence[str], default: int = 0) -> int:
    for name in names:
        value = getattr(config, name, None)
        if value is not None:
            try:
                return int(value)
            except (TypeError, ValueError):
                continue
    return default


def _fingerprint(model: Any) -> str:
    torch, _ = _require_optional()
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if not isinstance(tensor, torch.Tensor):
            continue
        array = tensor.detach().cpu().float().numpy()
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(tuple(array.shape)).encode("ascii"))
        digest.update(b"\0")
        digest.update(array.tobytes(order="C"))
    return "sha256:" + digest.hexdigest()


def _forward(model: Any, token_tensor: Any, need_attention: bool) -> Any:
    torch, _ = _require_optional()
    with torch.no_grad():
        try:
            return model(
                input_ids=token_tensor,
                output_hidden_states=True,
                output_attentions=need_attention,
                use_cache=False,
                return_dict=True,
            )
        except TypeError as exc:
            raise WspError(
                "model does not support the forward options required by probe-hf "
                "(output_hidden_states/output_attentions/use_cache)"
            ) from exc


def _final_norm(model: Any) -> Optional[Any]:
    for path in ("transformer.ln_f", "model.norm", "gpt_neox.final_layer_norm"):
        current = model
        for part in path.split("."):
            current = getattr(current, part, None)
            if current is None:
                break
        if current is not None and callable(current):
            return current
    return None


def _decode(tokenizer: Any, token_id: int) -> str:
    if tokenizer is None:
        return str(token_id)
    try:
        return str(tokenizer.decode([int(token_id)]))
    except Exception:
        return str(token_id)


def _behavior_with_tokenizer(
    logits: np.ndarray,
    top_k: int,
    tokenizer: Any,
    labels: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Build the behavior panel; explicit labels take precedence over decoding."""

    behavior = _behavior(logits, top_k, labels)
    if tokenizer is None or labels is not None:
        return behavior
    for item in behavior["top_k"]:
        item["label"] = _decode(tokenizer, item["index"])
    behavior["predicted_label"] = _decode(tokenizer, behavior["predicted"])
    return behavior


def _attention_payload(
    tensor: Any,
    max_tokens: int,
    max_elements: int,
) -> Dict[str, Any]:
    array = tensor.detach().float().cpu().numpy()
    original_shape = [int(value) for value in array.shape]
    downsampled = False
    if array.shape[0] > max_tokens:
        array = array[-max_tokens:, -max_tokens:]
        downsampled = True
    payload = _array_payload(array, max_elements)
    payload.update(
        {
            "original_shape": original_shape,
            "downsampled": downsampled,
            "row_sums": [float(value) for value in array.sum(axis=-1)],
            "entropy": float(
                np.mean(
                    -np.sum(
                        array * np.log(np.clip(array, 1e-12, 1.0)),
                        axis=-1,
                    )
                )
            ),
        }
    )
    return payload


def _logit_lens(
    model: Any,
    hidden_states: Sequence[Any],
    layers: Sequence[int],
    top_k: int,
    tokenizer: Any,
) -> List[Dict[str, Any]]:
    torch, _ = _require_optional()
    lm_head = model.get_output_embeddings()
    if lm_head is None:
        return []
    norm = _final_norm(model)
    result: List[Dict[str, Any]] = []
    with torch.no_grad():
        for layer in layers:
            vector = hidden_states[layer + 1][0, -1]
            if norm is not None:
                vector = norm(vector)
            logits = lm_head(vector)
            logits = logits.reshape(-1)
            values, indices = torch.topk(logits, k=max(1, min(int(top_k), int(logits.shape[-1]))))
            result.append(
                {
                    "layer": int(layer),
                    "top_k": [
                        {
                            "index": int(index),
                            "label": _decode(tokenizer, int(index)),
                            "logit": float(value),
                        }
                        for value, index in zip(values.tolist(), indices.tolist())
                    ],
                }
            )
    return result


def _parse_head_ablations(
    values: Any,
    n_layers: int,
    n_heads: int,
) -> List[Tuple[str, int, int]]:
    if values in (None, "", []):
        return []
    specs = [values] if isinstance(values, str) else list(values) if isinstance(values, (list, tuple)) else []
    if not specs:
        raise WspError("ablations must be a list or a single spec string")
    parsed: List[Tuple[str, int, int]] = []
    for raw in specs:
        text = str(raw).strip()
        parts = [part.strip() for part in text.split(":")]
        if len(parts) != 3 or parts[0].lower() != "head":
            raise WspError(f"unsupported transformer ablation {text!r}; use head:LAYER:HEAD")
        try:
            layer = int(parts[1])
            head = int(parts[2])
        except ValueError as exc:
            raise WspError("head ablation indices must be integers") from exc
        if layer < 0 or layer >= n_layers:
            raise WspError(f"head ablation layer {layer} out of range (0..{n_layers - 1})")
        if head < 0 or head >= n_heads:
            raise WspError(f"head ablation head {head} out of range (0..{n_heads - 1})")
        parsed.append((text, layer, head))
    return parsed


def _with_head_zeroed(
    model: Any,
    layer_index: int,
    head: int,
    n_heads: int,
    callback: Any,
) -> Any:
    layers = _find_layers(model)
    if layer_index >= len(layers):
        raise WspError(f"layer {layer_index} not found in model")
    attention = _find_attention(layers[layer_index])
    if attention is None:
        raise WspError(f"layer {layer_index}: attention module not found")
    projection = _find_output_projection(attention)
    if projection is None:
        raise WspError(f"layer {layer_index}: attention output projection not found")
    weight = projection.weight
    if weight.shape[0] != weight.shape[1] or weight.shape[0] % n_heads != 0:
        raise WspError(
            f"layer {layer_index}: output projection shape {tuple(weight.shape)} is not "
            "compatible with head ablation"
        )
    head_dim = weight.shape[0] // n_heads
    start = head * head_dim
    end = start + head_dim
    original = weight.data[:, start:end].clone()
    try:
        weight.data[:, start:end].zero_()
        return callback()
    finally:
        weight.data[:, start:end].copy_(original)


def _parse_direction_ablations(
    values: Any,
    n_layers: int,
) -> List[Tuple[str, int, str, np.ndarray, float]]:
    """Parse ``direction:LAYER:MODULE:VECTOR[:STRENGTH]`` ablation specs."""

    if values in (None, "", []):
        return []
    specs = [values] if isinstance(values, str) else list(values) if isinstance(values, (list, tuple)) else []
    parsed: List[Tuple[str, int, str, np.ndarray, float]] = []
    for raw in specs:
        text = str(raw).strip()
        parts = [part.strip() for part in text.split(":")]
        if len(parts) not in (4, 5) or parts[0].lower() != "direction":
            continue  # not a direction spec (head specs are parsed separately)
        try:
            layer = int(parts[1])
        except ValueError as exc:
            raise WspError(f"direction ablation layer must be an integer: {text!r}") from exc
        if layer < 0 or layer >= n_layers:
            raise WspError(f"direction ablation layer {layer} out of range (0..{n_layers - 1})")
        module = parts[2]
        if not module:
            raise WspError(f"direction ablation module is required: {text!r}")
        try:
            vector = np.asarray([float(item) for item in parts[3].split(",") if item.strip()], dtype=np.float64)
        except ValueError as exc:
            raise WspError(f"direction ablation vector must be comma-separated numbers: {text!r}") from exc
        if vector.size == 0 or not np.all(np.isfinite(vector)):
            raise WspError(f"direction ablation vector must be finite and non-empty: {text!r}")
        strength = 1.0
        if len(parts) == 5:
            try:
                strength = float(parts[4])
            except ValueError as exc:
                raise WspError(f"direction ablation strength must be a number: {text!r}") from exc
            if not np.isfinite(strength):
                raise WspError(f"direction ablation strength must be finite: {text!r}")
        parsed.append((text, layer, module, vector, strength))
    return parsed


def _find_projection(module: Any, pattern: str) -> Tuple[Any, Any]:
    """Find a 2-D weight module whose name contains *pattern*."""

    for name, child in module.named_modules():
        if pattern not in name:
            continue
        weight = getattr(child, "weight", None)
        if weight is None or not hasattr(weight, "data"):
            continue
        if len(weight.shape) == 2:
            return child, weight
    raise WspError(f"module containing {pattern!r} with a 2-D weight not found")


def _with_direction_removed(
    model: Any,
    layer: int,
    module_pattern: str,
    vector: np.ndarray,
    strength: float,
    callback: Any,
    torch: Any,
) -> Any:
    """Temporarily remove a direction from a module's output space."""

    layers = _find_layers(model)
    if layer >= len(layers):
        raise WspError(f"direction ablation layer {layer} not found in model")
    projection, weight = _find_projection(layers[layer], module_pattern)
    rows = int(weight.shape[0])
    cols = int(weight.shape[1])
    matrix = np.asarray(weight.detach().float().cpu().numpy())
    if vector.size == rows:
        direction = vector / max(1e-12, float(np.linalg.norm(vector)))
        delta_np = -float(strength) * np.outer(direction, direction @ matrix)
    elif vector.size == cols:
        direction = vector / max(1e-12, float(np.linalg.norm(vector)))
        delta_np = -float(strength) * np.outer(matrix @ direction, direction)
    else:
        raise WspError(
            f"direction ablation vector has {vector.size} elements; "
            f"{module_pattern} expects {rows} (rows) or {cols} (columns)"
        )
    original = weight.data.clone()
    try:
        weight.data.add_(torch.as_tensor(delta_np, dtype=weight.dtype, device=weight.device))
        return callback()
    finally:
        weight.data.copy_(original)


def probe_hf_model(
    model: Any,
    input_ids: Any,
    *,
    layers: Any = None,
    heads: Any = None,
    capture: Any = None,
    top_k: int = 5,
    labels: Optional[Sequence[str]] = None,
    ablations: Any = None,
    max_capture_elements: int = DEFAULT_MAX_CAPTURE_ELEMENTS,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_passes: Optional[int] = None,
    tokenizer: Any = None,
) -> ProbeResult:
    """Run one transformer forward pass with activations, attention and logit lens.

    ``input_ids`` may be a list or comma-separated string. The adapter supports
    causal LMs with standard ``hidden_states``/``attentions`` outputs. ``labels``
    is an optional vocabulary-sized label list and takes precedence over tokenizer
    decoding when both are provided.
    """

    torch, _ = _require_optional()
    ids = _parse_ids(input_ids, max_tokens=max_tokens)
    if int(top_k) < 1:
        raise WspError("top_k must be at least 1")
    if int(max_capture_elements) < 1:
        raise WspError("max_capture_elements must be at least 1")
    budget = ForwardBudget(max_passes=max_passes, max_tokens=max_tokens)
    raw_ablations = [ablations] if isinstance(ablations, str) else list(ablations or [])
    head_specs = [item for item in raw_ablations if not str(item).strip().lower().startswith("direction:")]
    direction_specs = [item for item in raw_ablations if str(item).strip().lower().startswith("direction:")]
    capture_kinds = _parse_capture(capture)
    need_attention = "attention" in capture_kinds
    if need_attention and hasattr(model, "set_attn_implementation"):
        try:
            model.set_attn_implementation("eager")
        except Exception:
            # The model may already be configured in a way that cannot be changed.
            pass

    budget.consume(passes=1 + len(head_specs) + len(direction_specs), tokens=len(ids) * (1 + len(head_specs) + len(direction_specs)))
    token_tensor = torch.tensor([ids], dtype=torch.long, device=_model_device(model))
    outputs = _forward(model, token_tensor, need_attention)
    hidden_states = getattr(outputs, "hidden_states", None)
    if hidden_states is None:
        raise WspError("model did not return hidden states; probe-hf requires a transformer LM")
    n_layers = len(hidden_states) - 1
    if n_layers < 1:
        raise WspError("model returned no transformer layers")

    config = getattr(model, "config", None)
    n_heads = _config_int(config, ("n_head", "num_attention_heads", "num_heads"))
    attentions = getattr(outputs, "attentions", None)
    if n_heads <= 0 and attentions:
        usable_attention = next(
            (tensor for tensor in attentions if tensor is not None), None
        )
        if usable_attention is not None:
            n_heads = int(usable_attention.shape[1])
    if n_heads <= 0:
        raise WspError("could not determine the number of attention heads")

    selected_layers = _parse_indices(layers, n_layers, "layers")
    selected_heads = _parse_indices(heads, n_heads, "heads")
    if (
        "attention" in capture_kinds
        and len(selected_layers) * len(selected_heads) > MAX_ATTENTION_CAPTURES
    ):
        raise WspError(
            f"attention capture would produce {len(selected_layers) * len(selected_heads)} "
            f"layer-head maps; limit is {MAX_ATTENTION_CAPTURES}. Select fewer layers or heads."
        )
    if labels is not None and len(labels) != int(outputs.logits.shape[-1]):
        raise WspError(
            f"labels has {len(labels)} entries; model has {int(outputs.logits.shape[-1])} outputs"
        )

    final_logits = outputs.logits[0, -1].detach().float().cpu().numpy()
    behavior = _behavior_with_tokenizer(final_logits, int(top_k), tokenizer, labels)

    layer_modules = _find_layers(model)
    layer_payload = []
    for index in range(n_layers):
        module = layer_modules[index] if index < len(layer_modules) else None
        layer_payload.append(
            {
                "index": index,
                "name": f"layer{index}",
                "module": type(module).__name__ if module is not None else "unknown",
                "hidden_dim": int(hidden_states[index + 1].shape[-1]),
                "heads": n_heads,
                "tensors": [name for name, _ in (module.named_parameters() if module is not None else [])],
                "parameters": int(sum(p.numel() for p in module.parameters()))
                if module is not None
                else None,
            }
        )

    activation_payload: List[Dict[str, Any]] = []
    if "activations" in capture_kinds:
        for layer in selected_layers:
            vector = hidden_states[layer + 1][0, -1]
            activation_payload.append(
                {
                    "layer": int(layer),
                    "name": f"layer{layer}",
                    "pre_activation": _array_payload(vector, int(max_capture_elements)),
                    "post_activation": _array_payload(vector, int(max_capture_elements)),
                    "summary": _summary(vector.detach().float().cpu().numpy()),
                }
            )

    attention_payload: List[Dict[str, Any]] = []
    notes: List[str] = []
    if "attention" in capture_kinds:
        if not attentions:
            notes.append("model did not return attention tensors")
        else:
            for layer in selected_layers:
                if layer >= len(attentions) or attentions[layer] is None:
                    notes.append(f"attention layer {layer} is unavailable")
                    continue
                for head in selected_heads:
                    attention_payload.append(
                        {
                            "layer": int(layer),
                            "head": int(head),
                            **_attention_payload(
                                attentions[layer][0, head],
                                max_tokens=max_tokens,
                                max_elements=int(max_capture_elements),
                            ),
                        }
                    )

    logit_lens_payload: List[Dict[str, Any]] = []
    if "logit_lens" in capture_kinds:
        try:
            logit_lens_payload = _logit_lens(
                model, hidden_states, selected_layers, int(top_k), tokenizer
            )
        except Exception as exc:
            notes.append(f"logit lens unavailable: {exc}")

    ablation_payload: List[Dict[str, Any]] = []
    for raw, layer, head in _parse_head_ablations(head_specs, n_layers, n_heads):

        def _run() -> np.ndarray:
            ablated = _forward(model, token_tensor, False)
            return ablated.logits[0, -1].detach().float().cpu().numpy()

        ablated_logits = _with_head_zeroed(model, layer, head, n_heads, _run)
        delta = ablated_logits - final_logits
        ablated_behavior = _behavior_with_tokenizer(
            ablated_logits, int(top_k), tokenizer, labels
        )
        ablation_payload.append(
            {
                "spec": raw,
                "kind": "head",
                "layer": int(layer),
                "head": int(head),
                "delta_logits": to_jsonable(delta),
                "delta_norm": float(np.linalg.norm(delta)),
                "max_abs_delta": float(np.max(np.abs(delta))) if delta.size else 0.0,
                "prediction": ablated_behavior["predicted"],
                "prediction_label": ablated_behavior["predicted_label"],
                "prediction_changed": bool(
                    ablated_behavior["predicted"] != behavior["predicted"]
                ),
                "top_k": ablated_behavior["top_k"],
            }
        )

    for raw, layer, module, vector, strength in _parse_direction_ablations(direction_specs, n_layers):

        def _run() -> np.ndarray:
            ablated = _forward(model, token_tensor, False)
            return ablated.logits[0, -1].detach().float().cpu().numpy()

        ablated_logits = _with_direction_removed(
            model, layer, module, vector, strength, _run, torch
        )
        delta = ablated_logits - final_logits
        ablated_behavior = _behavior_with_tokenizer(
            ablated_logits, int(top_k), tokenizer, labels
        )
        ablation_payload.append(
            {
                "spec": raw,
                "kind": "direction",
                "layer": int(layer),
                "module": module,
                "strength": float(strength),
                "delta_logits": to_jsonable(delta),
                "delta_norm": float(np.linalg.norm(delta)),
                "max_abs_delta": float(np.max(np.abs(delta))) if delta.size else 0.0,
                "prediction": ablated_behavior["predicted"],
                "prediction_label": ablated_behavior.get("predicted_label"),
                "prediction_changed": bool(
                    ablated_behavior["predicted"] != behavior["predicted"]
                ),
                "top_k": ablated_behavior["top_k"],
            }
        )

    architecture = {
        "type": "transformer",
        "model_type": getattr(config, "model_type", None),
        "layer_count": n_layers,
        "hidden_layers": n_layers,
        "hidden_dim": int(hidden_states[-1].shape[-1]),
        "heads": n_heads,
        "vocab_size": int(outputs.logits.shape[-1]),
        "input_tokens": len(ids),
    }
    return ProbeResult(
        model_fingerprint=_fingerprint(model),
        architecture=architecture,
        input=[int(token) for token in ids],
        layers=layer_payload,
        activations=activation_payload,
        attention=attention_payload,
        logit_lens=logit_lens_payload,
        logits=[float(value) for value in final_logits],
        probabilities=[float(value) for value in _softmax(final_logits)],
        behavior=behavior,
        ablations=ablation_payload,
        notes=notes,
        cache={"enabled": False, "hit": False, "key": None},
        budget_used=budget.to_dict(),
        created_utc=utc_now(),
    )
