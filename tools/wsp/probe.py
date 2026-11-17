"""Forward-pass probes for Weight-Space Programming.

This is the first implemented slice of Phase 3 (see ``docs/12-probe.md``):
a NumPy-only adapter for sequential MLPs that captures pre/post activations,
logits, softmax behavior, and simple ablation effects. It deliberately does not
train, backpropagate, or execute user code.

The adapter infers layers from a bundle with ``<prefix>N.weight`` and
``<prefix>N.bias`` tensors. Hidden layers use one configurable activation
(``relu`` by default); the final linear layer produces logits.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from . import __version__
from .errors import WspError
from .io import TensorBundle
from .util import to_jsonable, utc_now, write_json

DEFAULT_ACTIVATION = "relu"
ACTIVATIONS = ("relu", "tanh", "gelu", "sigmoid", "identity")
CAPTURE_KINDS = ("activations", "logits", "behavior", "jacobian")
DEFAULT_CAPTURE = ("activations", "logits")
DEFAULT_TOP_K = 5
DEFAULT_MAX_CAPTURE_ELEMENTS = 200_000
MAX_INPUT_ELEMENTS = 1_000_000


@dataclass(frozen=True)
class MLPLayer:
    """One affine layer inferred from a tensor bundle."""

    name: str
    weight_name: str
    bias_name: Optional[str]
    weight: np.ndarray
    bias: np.ndarray

    @property
    def input_dim(self) -> int:
        return int(self.weight.shape[1])

    @property
    def output_dim(self) -> int:
        return int(self.weight.shape[0])


@dataclass(frozen=True)
class Ablation:
    """A single activation-space intervention."""

    raw: str
    kind: str
    layer: int
    neuron: Optional[int] = None
    direction: Optional[np.ndarray] = None


@dataclass
class ForwardBudget:
    """Explicit budget for bounded forward passes.

    A *pass* is one forward invocation of the model. *tokens* counts the input
    elements consumed by those passes. The budget is a hard limit: exceeding it
    raises ``WspError`` instead of silently running more computation.
    """

    max_passes: Optional[int] = None
    max_tokens: Optional[int] = None
    passes: int = 0
    tokens: int = 0

    def consume(self, *, passes: int = 1, tokens: int = 0) -> None:
        if passes < 0 or tokens < 0:
            raise WspError("budget consumption must be non-negative")
        new_passes = self.passes + passes
        new_tokens = self.tokens + tokens
        if self.max_passes is not None and new_passes > int(self.max_passes):
            raise WspError(
                f"forward-pass budget exceeded: {new_passes} > {self.max_passes}"
            )
        if self.max_tokens is not None and new_tokens > int(self.max_tokens):
            raise WspError(
                f"token budget exceeded: {new_tokens} > {self.max_tokens}"
            )
        self.passes = new_passes
        self.tokens = new_tokens

    def to_dict(self) -> Dict[str, Any]:
        return to_jsonable(
            {
                "max_passes": self.max_passes,
                "max_tokens": self.max_tokens,
                "passes": self.passes,
                "tokens": self.tokens,
                "remaining_passes": None
                if self.max_passes is None
                else max(0, int(self.max_passes) - self.passes),
            }
        )


@dataclass
class ProbeResult:
    """Serializable result of one forward pass (plus optional ablations)."""

    model_fingerprint: str
    architecture: Dict[str, Any]
    input: List[float]
    layers: List[Dict[str, Any]]
    activations: List[Dict[str, Any]]
    logits: List[float]
    probabilities: List[float]
    behavior: Dict[str, Any]
    ablations: List[Dict[str, Any]] = field(default_factory=list)
    attention: List[Dict[str, Any]] = field(default_factory=list)
    logit_lens: List[Dict[str, Any]] = field(default_factory=list)
    jacobian: Dict[str, Any] = field(default_factory=dict)
    jacobians: List[Dict[str, Any]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    cache: Dict[str, Any] = field(default_factory=dict)
    budget_used: Dict[str, Any] = field(default_factory=dict)
    created_utc: str = field(default_factory=utc_now)

    def to_dict(self) -> Dict[str, Any]:
        return to_jsonable(
            {
                "tool": "wsp-probe",
                "version": __version__,
                "created_utc": self.created_utc,
                "model_fingerprint": self.model_fingerprint,
                "architecture": self.architecture,
                "input": self.input,
                "layers": self.layers,
                "activations": self.activations,
                "attention": self.attention,
                "logit_lens": self.logit_lens,
                "jacobian": self.jacobian,
                "jacobians": self.jacobians,
                "logits": self.logits,
                "probabilities": self.probabilities,
                "behavior": self.behavior,
                "ablations": self.ablations,
                "notes": self.notes,
                "cache": self.cache,
                "budget_used": self.budget_used,
            }
        )


def _natural_key(text: str) -> Tuple[Tuple[int, Any], ...]:
    """Sort ``layer2`` before ``layer10`` without mixing incompatible types."""

    parts = re.split(r"(\d+)", text)
    return tuple((0, int(part)) if part.isdigit() else (1, part.lower()) for part in parts)


def _layer_group(name: str) -> Optional[Tuple[str, int]]:
    match = re.match(r"^(.*?)(\d+)$", name)
    if match is None:
        return None
    return match.group(1), int(match.group(2))


def infer_mlp_layers(bundle: TensorBundle) -> Tuple[List[MLPLayer], List[str]]:
    """Infer a sequential MLP from ``*.weight``/``*.bias`` tensor names.

    Returns the longest valid chain and notes about ignored tensors. Ambiguous or
    broken chains are rejected instead of guessed.
    """

    notes: List[str] = []
    candidates: List[MLPLayer] = []
    for name in bundle.names():
        if not name.endswith(".weight"):
            continue
        weight = bundle.tensors[name]
        if weight.ndim != 2:
            notes.append(f"{name}: ignored (weight is not 2-D)")
            continue
        base = name[: -len(".weight")]
        bias_name = base + ".bias"
        bias = bundle.tensors.get(bias_name)
        if bias is None:
            notes.append(f"{name}: no matching {bias_name}; using a zero bias")
            bias = np.zeros(weight.shape[0], dtype=weight.dtype)
            bias_name = None
        if bias.ndim != 1 or bias.shape[0] != weight.shape[0]:
            notes.append(
                f"{name}: ignored (bias shape {tuple(bias.shape)} does not match "
                f"output dimension {weight.shape[0]})"
            )
            continue
        candidates.append(
            MLPLayer(
                name=base,
                weight_name=name,
                bias_name=bias_name,
                weight=np.asarray(weight, dtype=np.float64),
                bias=np.asarray(bias, dtype=np.float64),
            )
        )

    if not candidates:
        raise WspError(
            "could not infer an MLP: expected 2-D *.weight tensors with matching *.bias "
            "vectors (for example layer1.weight/layer1.bias)"
        )

    # Group numbered layers (``layer1``, ``layer2`` or ``layers.0``, ``layers.1``)
    # and keep the longest chain whose dimensions agree.
    groups: Dict[str, List[MLPLayer]] = {}
    ungrouped: List[MLPLayer] = []
    for layer in candidates:
        group = _layer_group(layer.name)
        if group is None:
            ungrouped.append(layer)
        else:
            groups.setdefault(group[0], []).append(layer)

    chains: List[List[MLPLayer]] = []
    for group_name, group_layers in groups.items():
        ordered = sorted(group_layers, key=lambda item: _layer_group(item.name)[1])  # type: ignore[index]
        chain = _valid_chain(ordered)
        if chain:
            chains.append(chain)
        else:
            notes.append(f"layer group {group_name!r}: ignored (incompatible shapes)")
    if ungrouped:
        chain = _valid_chain(sorted(ungrouped, key=lambda item: _natural_key(item.name)))
        if chain:
            chains.append(chain)
        else:
            notes.append("unnumbered weight tensors: ignored (incompatible shapes)")

    if not chains:
        shapes = ", ".join(f"{layer.name}={tuple(layer.weight.shape)}" for layer in candidates)
        raise WspError(f"could not infer a sequential MLP from {shapes}")

    layers = max(chains, key=len)
    used = {layer.weight_name for layer in layers}
    ignored = [layer.weight_name for layer in candidates if layer.weight_name not in used]
    if ignored:
        notes.append("ignored tensors outside the selected MLP chain: " + ", ".join(ignored[:8]))
    return layers, notes


def _valid_chain(layers: Sequence[MLPLayer]) -> List[MLPLayer]:
    if not layers:
        return []
    chain: List[MLPLayer] = [layers[0]]
    for layer in layers[1:]:
        if layer.input_dim != chain[-1].output_dim:
            return []
        chain.append(layer)
    return chain


def parse_input(value: Any) -> np.ndarray:
    """Parse a numeric input vector from JSON, a list, or comma/space text."""

    if isinstance(value, np.ndarray):
        array = np.asarray(value, dtype=np.float64)
    elif isinstance(value, (list, tuple)):
        array = np.asarray(value, dtype=np.float64)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise WspError("input is empty")
        if text.startswith("["):
            try:
                decoded = json.loads(text)
            except json.JSONDecodeError as exc:
                raise WspError(f"invalid JSON input: {exc}") from exc
            array = np.asarray(decoded, dtype=np.float64)
        else:
            try:
                array = np.asarray(
                    [float(token) for token in text.replace(",", " ").split()],
                    dtype=np.float64,
                )
            except ValueError as exc:
                raise WspError("input must be numbers separated by commas or spaces") from exc
    else:
        raise WspError("input must be a list of numbers or a numeric string")

    flat = array.ravel()
    if flat.size == 0:
        raise WspError("input is empty")
    if flat.size > MAX_INPUT_ELEMENTS:
        raise WspError(f"input has {flat.size} elements; limit is {MAX_INPUT_ELEMENTS}")
    if not np.all(np.isfinite(flat)):
        raise WspError("input must contain only finite numbers")
    return flat


def parse_layers(value: Any, hidden_count: int) -> List[int]:
    """Parse an optional layer selection into validated hidden-layer indices."""

    if value in (None, "", []):
        return list(range(hidden_count))
    if isinstance(value, str):
        raw = [part.strip() for part in value.split(",") if part.strip()]
        try:
            requested = [int(part) for part in raw]
        except ValueError as exc:
            raise WspError("layers must be comma-separated integers") from exc
    elif isinstance(value, (list, tuple)):
        try:
            requested = [int(part) for part in value]
        except (TypeError, ValueError) as exc:
            raise WspError("layers must contain integers") from exc
    else:
        raise WspError("layers must be a list or comma-separated string")

    selected: List[int] = []
    for index in requested:
        if index < 0:
            index += hidden_count
        if index < 0 or index >= hidden_count:
            raise WspError(
                f"layer index {index} out of range; capture supports hidden layers "
                f"0..{hidden_count - 1} (the final layer produces logits)"
            )
        if index not in selected:
            selected.append(index)
    if not selected:
        raise WspError("no layers selected")
    return selected


def parse_capture(value: Any) -> Tuple[str, ...]:
    if value in (None, "", []):
        return DEFAULT_CAPTURE
    if isinstance(value, str):
        items = [part.strip().lower() for part in value.split(",") if part.strip()]
    elif isinstance(value, (list, tuple)):
        items = [str(part).strip().lower() for part in value]
    else:
        raise WspError("capture must be a list or comma-separated string")
    unknown = [item for item in items if item not in CAPTURE_KINDS]
    if unknown:
        raise WspError(
            f"unknown capture kind(s): {', '.join(unknown)}; "
            f"choose from {', '.join(CAPTURE_KINDS)}"
        )
    return tuple(dict.fromkeys(items))


def parse_ablations(
    values: Any,
    layers: Sequence[MLPLayer],
    direction: Optional[Any] = None,
) -> List[Ablation]:
    """Parse intervention specs.

    Supported forms: ``neuron:LAYER:NEURON``, ``layer:LAYER``, and
    ``direction:LAYER`` (the latter requires a direction vector).
    """

    if values in (None, "", []):
        return []
    if isinstance(values, str):
        specs = [values]
    elif isinstance(values, (list, tuple)):
        specs = [str(item) for item in values]
    else:
        raise WspError("ablations must be a list or a single spec string")

    hidden_count = max(0, len(layers) - 1)
    direction_vector = None
    if direction is not None:
        direction_vector = parse_input(direction)

    parsed: List[Ablation] = []
    for raw in specs:
        if not raw.strip():
            continue
        parts = [part.strip() for part in raw.split(":")]
        kind = parts[0].lower()
        if kind == "head":
            raise WspError(
                "attention-head ablation requires a transformer adapter, which is not "
                "implemented in the NumPy MLP probe"
            )
        if kind == "neuron":
            if len(parts) != 3:
                raise WspError("neuron ablation must be neuron:LAYER:NEURON")
            try:
                layer_index = int(parts[1])
                neuron_index = int(parts[2])
            except ValueError as exc:
                raise WspError("neuron ablation indices must be integers") from exc
            if layer_index < 0 or layer_index >= hidden_count:
                raise WspError(
                    f"neuron ablation layer {layer_index} out of range; "
                    f"hidden layers are 0..{hidden_count - 1}"
                )
            output_dim = layers[layer_index].output_dim
            if neuron_index < 0:
                neuron_index += output_dim
            if neuron_index < 0 or neuron_index >= output_dim:
                raise WspError(
                    f"neuron index {neuron_index} out of range for layer "
                    f"{layer_index} ({output_dim} units)"
                )
            parsed.append(Ablation(raw, "neuron", layer_index, neuron=neuron_index))
        elif kind == "layer":
            if len(parts) != 2:
                raise WspError("layer ablation must be layer:LAYER")
            try:
                layer_index = int(parts[1])
            except ValueError as exc:
                raise WspError("layer ablation index must be an integer") from exc
            if layer_index < 0 or layer_index >= hidden_count:
                raise WspError(
                    f"layer ablation index {layer_index} out of range; "
                    f"hidden layers are 0..{hidden_count - 1}"
                )
            parsed.append(Ablation(raw, "layer", layer_index))
        elif kind == "direction":
            if len(parts) != 2:
                raise WspError("direction ablation must be direction:LAYER")
            try:
                layer_index = int(parts[1])
            except ValueError as exc:
                raise WspError("direction ablation index must be an integer") from exc
            if layer_index < 0 or layer_index >= hidden_count:
                raise WspError(
                    f"direction ablation layer {layer_index} out of range; "
                    f"hidden layers are 0..{hidden_count - 1}"
                )
            if direction_vector is None:
                raise WspError("direction ablation requires a direction vector")
            expected = layers[layer_index].output_dim
            if direction_vector.size != expected:
                raise WspError(
                    f"direction has size {direction_vector.size}, expected {expected} "
                    f"for layer {layer_index}"
                )
            norm = float(np.linalg.norm(direction_vector))
            if not np.isfinite(norm) or norm <= 0.0:
                raise WspError("direction must have a finite, non-zero norm")
            parsed.append(
                Ablation(raw, "direction", layer_index, direction=direction_vector / norm)
            )
        else:
            raise WspError(
                f"unknown ablation {raw!r}; use neuron:LAYER:NEURON, layer:LAYER, "
                "or direction:LAYER"
            )
    return parsed


def _activate(values: np.ndarray, activation: str) -> np.ndarray:
    if activation == "relu":
        return np.maximum(values, 0.0)
    if activation == "tanh":
        return np.tanh(values)
    if activation == "gelu":
        # Tanh approximation used by many transformer implementations.
        return 0.5 * values * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (values + 0.044715 * values**3)))
    if activation == "sigmoid":
        return 1.0 / (1.0 + np.exp(-values))
    if activation == "identity":
        return values
    raise WspError(f"unknown activation {activation!r}; choose from {', '.join(ACTIVATIONS)}")


def _activation_derivative(values: np.ndarray, activation: str) -> np.ndarray:
    """First derivative of the activation at the given pre-activation values."""

    if activation == "relu":
        return (values > 0.0).astype(np.float64)
    if activation == "tanh":
        return 1.0 - np.tanh(values) ** 2
    if activation == "sigmoid":
        sigmoid = 1.0 / (1.0 + np.exp(-values))
        return sigmoid * (1.0 - sigmoid)
    if activation == "gelu":
        # Derivative of the tanh approximation used by _activate.
        c = np.sqrt(2.0 / np.pi)
        inner = c * (values + 0.044715 * values**3)
        t = np.tanh(inner)
        d_inner = c * (1.0 + 3.0 * 0.044715 * values**2)
        return 0.5 * (1.0 + t) + 0.5 * values * (1.0 - t**2) * d_inner
    if activation == "identity":
        return np.ones_like(values, dtype=np.float64)
    raise WspError(f"unknown activation {activation!r}; choose from {', '.join(ACTIVATIONS)}")


def _matrix_payload(
    matrix: np.ndarray,
    max_elements: int,
    top_k: int,
    *,
    label: str = "",
) -> Dict[str, Any]:
    """Serializable Jacobian summary: values, spectrum, norms and conditioning."""

    array = np.asarray(matrix, dtype=np.float64)
    payload = _array_payload(array, int(max_elements))
    result: Dict[str, Any] = {"label": label, **payload}
    result["norm_fro"] = float(np.linalg.norm(array))
    result["max_abs"] = float(np.max(np.abs(array))) if array.size else 0.0
    result["mean_abs"] = float(np.mean(np.abs(array))) if array.size else 0.0

    singular: List[float] = []
    if 0 < array.size and max(array.shape) <= 256:
        try:
            singular = np.linalg.svd(array, compute_uv=False).tolist()
        except np.linalg.LinAlgError:
            singular = []
    result["singular_values"] = [float(value) for value in singular[: int(top_k)]]
    if singular:
        total = float(sum(value for value in singular))
        positive = float(sum(value for value in singular if value > 1e-12))
        result["effective_rank"] = float(total**2 / positive**2) if positive > 0 else 0.0
        result["condition_number"] = float(singular[0] / max(singular[-1], 1e-12))
        result["stable_rank"] = float(result["norm_fro"] ** 2 / max(singular[0] ** 2, 1e-12))
    else:
        result["effective_rank"] = None
        result["condition_number"] = None
        result["stable_rank"] = None
    return to_jsonable(result)


def _intervene(values: np.ndarray, layer_index: int, ablation: Ablation) -> np.ndarray:
    if ablation.kind == "neuron":
        result = values.copy()
        result[int(ablation.neuron)] = 0.0
        return result
    if ablation.kind == "layer":
        return np.zeros_like(values)
    if ablation.kind == "direction":
        direction = ablation.direction
        assert direction is not None
        return values - float(values @ direction) * direction
    raise WspError(f"unknown ablation kind {ablation.kind!r}")


def _forward(
    layers: Sequence[MLPLayer],
    input_vector: np.ndarray,
    activation: str,
    ablation: Optional[Ablation] = None,
    capture_layers: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Run one forward pass, optionally applying one ablation to one layer."""

    selected = set(range(len(layers) - 1)) if capture_layers is None else set(capture_layers)
    hidden = input_vector
    captures: List[Dict[str, Any]] = []
    for index, layer in enumerate(layers):
        pre = layer.weight @ hidden + layer.bias
        if index == len(layers) - 1:
            return pre, captures
        post = _activate(pre, activation)
        if ablation is not None and ablation.layer == index:
            post = _intervene(post, index, ablation)
        if index in selected:
            captures.append(
                {
                    "layer": index,
                    "name": layer.name,
                    "pre_activation": pre,
                    "post_activation": post,
                }
            )
        hidden = post
    raise WspError("the inferred model has no output layer")


def _array_payload(values: np.ndarray, max_elements: int) -> Dict[str, Any]:
    array = np.asarray(values)
    flat = array.astype(np.float64, copy=False).ravel()
    total = int(flat.size)
    if total > max_elements:
        indices = np.linspace(0, total - 1, max_elements).astype(np.int64)
        sampled = flat[indices]
        return {
            "shape": [int(value) for value in array.shape],
            "values": to_jsonable(sampled),
            "sampled": True,
            "total": total,
        }
    return {
        "shape": [int(value) for value in array.shape],
        "values": to_jsonable(flat),
        "sampled": False,
        "total": total,
    }


def _summary(values: np.ndarray) -> Dict[str, Any]:
    flat = np.asarray(values, dtype=np.float64).ravel()
    finite = flat[np.isfinite(flat)]
    if finite.size == 0:
        return {"finite": 0, "total": int(flat.size)}
    return {
        "total": int(flat.size),
        "finite": int(finite.size),
        "norm": float(np.linalg.norm(finite)),
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite)),
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
        "nonzero": int(np.count_nonzero(finite)),
    }


def _softmax(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    if values.size == 0:
        return values
    shifted = values - float(np.max(values))
    exponent = np.exp(shifted)
    total = float(np.sum(exponent))
    if not np.isfinite(total) or total <= 0.0:
        return np.full(values.shape, 1.0 / values.size, dtype=np.float64)
    return exponent / total


def _behavior(
    logits: np.ndarray,
    top_k: int,
    labels: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    values = np.asarray(logits, dtype=np.float64).ravel()
    if values.size == 0:
        raise WspError("model produced no logits")
    probabilities = _softmax(values)
    k = max(1, min(int(top_k), int(values.size)))
    order = np.argsort(values)[::-1][:k]
    if labels is not None and len(labels) != values.size:
        raise WspError(f"labels has {len(labels)} entries, expected {values.size}")
    top = []
    for index in order:
        position = int(index)
        top.append(
            {
                "index": position,
                "label": str(labels[position]) if labels is not None else str(position),
                "logit": float(values[position]),
                "probability": float(probabilities[position]),
            }
        )
    entropy = float(-np.sum(probabilities * np.log(np.clip(probabilities, 1e-12, 1.0))))
    normalized_entropy = (
        float(entropy / np.log(values.size)) if values.size > 1 else 0.0
    )
    predicted = int(np.argmax(values))
    margin = float(values[order[0]] - values[order[1]]) if values.size > 1 else 0.0
    return {
        "predicted": predicted,
        "predicted_label": str(labels[predicted]) if labels is not None else str(predicted),
        "top_k": top,
        "entropy": entropy,
        "normalized_entropy": normalized_entropy,
        "margin": margin,
        "logit_norm": float(np.linalg.norm(values)),
        "probability_sum": float(np.sum(probabilities)),
    }


def _cache_key(
    fingerprint: str,
    input_vector: np.ndarray,
    activation: str,
    capture: Sequence[str],
    layers: Sequence[int],
    top_k: int,
    labels: Optional[Sequence[str]],
    ablations: Sequence[Ablation],
    max_capture_elements: int,
    max_passes: Optional[int] = None,
    max_tokens: Optional[int] = None,
) -> str:
    payload = {
        "fingerprint": fingerprint,
        "input": [float(value) for value in input_vector],
        "activation": activation,
        "capture": list(capture),
        "layers": list(layers),
        "top_k": int(top_k),
        "labels": list(labels) if labels is not None else None,
        "ablations": [
            {
                "raw": item.raw,
                "kind": item.kind,
                "layer": item.layer,
                "neuron": item.neuron,
                "direction": to_jsonable(item.direction) if item.direction is not None else None,
            }
            for item in ablations
        ],
        "max_capture_elements": int(max_capture_elements),
        "max_passes": max_passes,
        "max_tokens": max_tokens,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def _default_cache_dir() -> Path:
    override = os.environ.get("WSP_PROBE_CACHE")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "wsp" / "probe"


def _cache_lookup(cache_dir: Path, key: str) -> Optional[Dict[str, Any]]:
    path = cache_dir / (key.split(":", 1)[-1] + ".json")
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _cache_store(cache_dir: Path, key: str, payload: Dict[str, Any]) -> Path:
    path = cache_dir / (key.split(":", 1)[-1] + ".json")
    write_json(path, payload)
    return path


def probe_bundle(
    bundle: TensorBundle,
    input_value: Any,
    *,
    layers: Any = None,
    capture: Any = None,
    activation: str = DEFAULT_ACTIVATION,
    top_k: int = DEFAULT_TOP_K,
    labels: Optional[Sequence[str]] = None,
    ablations: Any = None,
    direction: Any = None,
    max_capture_elements: int = DEFAULT_MAX_CAPTURE_ELEMENTS,
    cache_dir: Optional[Path | str] = None,
    use_cache: bool = True,
    max_passes: Optional[int] = None,
    max_tokens: Optional[int] = None,
) -> ProbeResult:
    """Run a forward pass over an inferred NumPy MLP.

    The result includes hidden pre/post activations, logits, softmax behavior, and
    one-at-a-time ablation effects. The model is never mutated.
    """

    model_layers, notes = infer_mlp_layers(bundle)
    input_vector = parse_input(input_value)
    expected = model_layers[0].input_dim
    if input_vector.size != expected:
        raise WspError(
            f"input has {input_vector.size} elements; model expects {expected} "
            f"({model_layers[0].weight_name})"
        )
    if activation not in ACTIVATIONS:
        raise WspError(f"unknown activation {activation!r}; choose from {', '.join(ACTIVATIONS)}")
    if int(top_k) < 1:
        raise WspError("top_k must be at least 1")
    if int(max_capture_elements) < 1:
        raise WspError("max_capture_elements must be at least 1")
    budget = ForwardBudget(max_passes=max_passes, max_tokens=max_tokens)
    if labels is not None:
        labels = [str(item) for item in labels]
        if len(labels) != model_layers[-1].output_dim:
            raise WspError(
                f"labels has {len(labels)} entries; model has "
                f"{model_layers[-1].output_dim} outputs"
            )

    selected_layers = parse_layers(layers, max(0, len(model_layers) - 1))
    capture_kinds = parse_capture(capture)
    needs_jacobian = "jacobian" in capture_kinds
    parsed_ablations = parse_ablations(ablations, model_layers, direction=direction)

    cache_dir_path = Path(cache_dir).expanduser() if cache_dir else _default_cache_dir()
    cache_key = _cache_key(
        bundle.fingerprint(),
        input_vector,
        activation,
        capture_kinds,
        selected_layers,
        int(top_k),
        labels,
        parsed_ablations,
        int(max_capture_elements),
        max_passes,
        max_tokens,
    )
    cache_info: Dict[str, Any] = {
        "enabled": bool(use_cache),
        "key": cache_key,
        "hit": False,
        "path": str(cache_dir_path / (cache_key.split(":", 1)[-1] + ".json")),
    }
    if use_cache:
        cached = _cache_lookup(cache_dir_path, cache_key)
        if cached is not None:
            cached["cache"] = dict(cache_info, hit=True)
            return ProbeResult(**{key: value for key, value in cached.items() if key in ProbeResult.__dataclass_fields__})

    total_passes = 1 + len(parsed_ablations) + (1 if needs_jacobian else 0)
    budget.consume(passes=total_passes, tokens=int(input_vector.size) * total_passes)
    logits, captures = _forward(
        model_layers,
        input_vector,
        activation,
        capture_layers=selected_layers,
    )

    architecture = {
        "type": "mlp",
        "layer_count": len(model_layers),
        "hidden_layers": len(model_layers) - 1,
        "input_dim": model_layers[0].input_dim,
        "output_dim": model_layers[-1].output_dim,
        "activation": activation,
    }
    layer_payload = []
    for index, layer in enumerate(model_layers):
        layer_payload.append(
            {
                "index": index,
                "name": layer.name,
                "weight": layer.weight_name,
                "bias": layer.bias_name,
                "tensors": [name for name in (layer.weight_name, layer.bias_name) if name],
                "shape": [int(value) for value in layer.weight.shape],
                "input_dim": layer.input_dim,
                "output_dim": layer.output_dim,
                "activation": activation if index < len(model_layers) - 1 else "linear",
                "parameters": int(layer.weight.size + layer.bias.size),
                "weight_matrix": _array_payload(layer.weight, 4096),
            }
        )

    activation_payload = []
    if "activations" in capture_kinds:
        for item in captures:
            activation_payload.append(
                {
                    "layer": int(item["layer"]),
                    "name": item["name"],
                    "pre_activation": _array_payload(
                        item["pre_activation"], int(max_capture_elements)
                    ),
                    "post_activation": _array_payload(
                        item["post_activation"], int(max_capture_elements)
                    ),
                    "summary": _summary(item["post_activation"]),
                }
            )

    jacobian_payload: Dict[str, Any] = {}
    jacobians_payload: List[Dict[str, Any]] = []
    if needs_jacobian:
        _, all_captures = _forward(
            model_layers,
            input_vector,
            activation,
            capture_layers=list(range(max(0, len(model_layers) - 1))),
        )
        pre_by_layer = {int(item["layer"]): item["pre_activation"] for item in all_captures}
        jac = np.eye(model_layers[0].input_dim, dtype=np.float64)
        for layer_index, layer in enumerate(model_layers):
            local = np.asarray(layer.weight, dtype=np.float64)
            if layer_index > 0:
                # D_{i-1} = diag(f'(z_{i-1})) multiplies W_i from the right.
                derivative = _activation_derivative(pre_by_layer[layer_index - 1], activation)
                local = local * derivative[None, :]
            jac = local @ jac
            jacobians_payload.append(
                _matrix_payload(jac, int(max_capture_elements), int(top_k), label=layer.name)
            )
        jacobian_payload = {
            "input_dim": int(model_layers[0].input_dim),
            "output_dim": int(model_layers[-1].output_dim),
            "chain": len(model_layers),
            "input_sensitivity": _array_payload(
                np.abs(jac).sum(axis=0), int(max_capture_elements)
            ),
            **_matrix_payload(jac, int(max_capture_elements), int(top_k), label="full"),
        }

    behavior = _behavior(logits, int(top_k), labels)
    ablation_payload: List[Dict[str, Any]] = []
    for ablation in parsed_ablations:
        ablated_logits, _ = _forward(
            model_layers,
            input_vector,
            activation,
            ablation=ablation,
            capture_layers=[],
        )
        delta = ablated_logits - logits
        ablated_behavior = _behavior(ablated_logits, int(top_k), labels)
        ablation_payload.append(
            {
                "spec": ablation.raw,
                "kind": ablation.kind,
                "layer": ablation.layer,
                "neuron": ablation.neuron,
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

    result = ProbeResult(
        model_fingerprint=bundle.fingerprint(),
        architecture=architecture,
        input=[float(value) for value in input_vector],
        layers=layer_payload,
        activations=activation_payload,
        jacobian=jacobian_payload,
        jacobians=jacobians_payload,
        logits=[float(value) for value in logits],
        probabilities=[float(value) for value in _softmax(logits)],
        behavior=behavior,
        ablations=ablation_payload,
        notes=notes,
        cache=cache_info,
        budget_used=budget.to_dict(),
    )
    if use_cache:
        try:
            _cache_store(cache_dir_path, cache_key, result.to_dict())
        except OSError as exc:  # cache is an optimization, not a failure mode
            result.notes.append(f"cache write failed: {exc}")
    return result


def format_probe_text(result: ProbeResult) -> str:
    """Human-readable summary that keeps the JSON path as the source of truth."""

    data = result.to_dict()
    architecture = data["architecture"]
    lines = [
        f"# probe: {architecture['type']} ({architecture['layer_count']} layers)",
        f"# fingerprint: {data['model_fingerprint']}",
        "# budget: "
        + f"{data.get('budget_used', {}).get('passes', 0)} passes / "
        + f"{data.get('budget_used', {}).get('tokens', 0)} tokens",
        "# input: [" + ", ".join(f"{value:.6g}" for value in data["input"]) + "]",
        "",
        "## layers",
    ]
    for layer in data["layers"]:
        if "weight" in layer:
            lines.append(
                "layer {index} {name}: {input_dim} -> {output_dim} ({activation}); "
                "weight={weight} bias={bias}".format(**layer)
            )
        else:
            lines.append(
                "layer {index} {name}: hidden_dim={hidden_dim} heads={heads} "
                "({module})".format(**layer)
            )
    if data["activations"]:
        lines.append("")
        lines.append("## activations")
        for item in data["activations"]:
            pre = item["pre_activation"]
            post = item["post_activation"]
            lines.append(
                f"layer {item['layer']} {item['name']}: "
                f"pre={_format_values(pre['values'])} -> post={_format_values(post['values'])}"
                + (" [sampled]" if pre.get("sampled") or post.get("sampled") else "")
            )
    if data.get("attention"):
        lines.append("")
        lines.append("## attention")
        for item in data["attention"]:
            lines.append(
                f"layer {item['layer']} head {item['head']}: "
                f"shape={item['original_shape']} downsampled={item['downsampled']} "
                f"entropy={item['entropy']:.6g}"
            )
    if data.get("logit_lens"):
        lines.append("")
        lines.append("## logit lens")
        for item in data["logit_lens"]:
            top = ", ".join(
                f"{entry['label']}({entry['logit']:.4g})" for entry in item["top_k"]
            )
            lines.append(f"layer {item['layer']}: {top}")
    lines.extend(
        [
            "",
            "## logits",
            "[" + ", ".join(f"{value:.6g}" for value in data["logits"]) + "]",
            "",
            "## behavior",
            f"predicted: {data['behavior']['predicted_label']} "
            f"(index {data['behavior']['predicted']})",
            f"entropy: {data['behavior']['entropy']:.6g} "
            f"(normalized {data['behavior']['normalized_entropy']:.6g})",
            f"margin: {data['behavior']['margin']:.6g}",
            "top-k:",
        ]
    )
    for item in data["behavior"]["top_k"]:
        lines.append(
            f"  {item['label']} (index {item['index']}): "
            f"logit={item['logit']:.6g} probability={item['probability']:.6g}"
        )
    if data["ablations"]:
        lines.append("")
        lines.append("## ablations")
        for item in data["ablations"]:
            lines.append(
                f"{item['spec']}: delta_norm={item['delta_norm']:.6g} "
                f"max_abs_delta={item['max_abs_delta']:.6g} "
                f"prediction={item['prediction_label']} "
                f"changed={item['prediction_changed']}"
            )
    if data["notes"]:
        lines.append("")
        lines.append("## notes")
        lines.extend(f"- {note}" for note in data["notes"])
    return "\n".join(lines)


def _format_values(values: Iterable[Any]) -> str:
    return "[" + ", ".join(
        "n/a" if value is None else f"{float(value):.6g}" for value in values
    ) + "]"
