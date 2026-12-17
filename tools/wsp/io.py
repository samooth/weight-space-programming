"""Loading and saving weight bundles.

A ``TensorBundle`` is the common format used by every tool: an ordered mapping
from tensor names to numpy arrays, plus optional metadata and a source path.

Supported input formats
-----------------------
``.npz``          NumPy archive (recommended for tiny models)
``.safetensors``  safetensors (recommended for real checkpoints)
``.json``         nested lists or ``{"metadata": ..., "tensors": {...}}``
``.pt/.pth/.bin`` PyTorch checkpoint (optional dependency)
``.npy``          a single tensor
``.gguf``         GGUF v2/v3 (optionally dequantized on load)
directory         a tree of ``.npy`` files, named by relative path,
                  a Hugging Face checkpoint (config.json + safetensors shards)
                  or a directory of GGUF shards
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, Mapping, Optional

import numpy as np

from .errors import WspError
from .util import read_json, to_jsonable, write_json


@dataclass
class TensorBundle:
    """An ordered collection of named tensors."""

    tensors: "OrderedDict[str, np.ndarray]"
    metadata: Dict[str, Any] = field(default_factory=dict)
    source: Optional[str] = None

    def __post_init__(self) -> None:
        normalized: "OrderedDict[str, np.ndarray]" = OrderedDict()
        for name, value in self.tensors.items():
            arr = np.asarray(value)
            if arr.dtype.kind not in "fiubc":
                raise WspError(
                    f"tensor {name!r} has unsupported dtype {arr.dtype}; "
                    "tensors must be numeric (float, int, uint, bool, or complex)"
                )
            normalized[str(name)] = arr
        self.tensors = normalized

    @property
    def total_parameters(self) -> int:
        return int(sum(int(arr.size) for arr in self.tensors.values()))

    @property
    def total_bytes(self) -> int:
        return int(sum(int(arr.nbytes) for arr in self.tensors.values()))

    def names(self) -> list:
        return list(self.tensors.keys())

    def get(self, name: str) -> np.ndarray:
        try:
            return self.tensors[name]
        except KeyError as exc:
            available = ", ".join(self.names()[:8])
            if len(self.tensors) > 8:
                available += ", ..."
            raise WspError(f"tensor {name!r} not found; available: {available}") from exc

    def subset(self, names: Iterable[str]) -> "TensorBundle":
        selected: "OrderedDict[str, np.ndarray]" = OrderedDict()
        for name in names:
            selected[name] = self.get(name)
        return TensorBundle(selected, dict(self.metadata), self.source)

    def fingerprint(self) -> str:
        """Deterministic hash over names, shapes, dtypes, and raw bytes."""

        digest = hashlib.sha256()
        for name, arr in self.tensors.items():
            contiguous = np.ascontiguousarray(arr)
            digest.update(name.encode("utf-8"))
            digest.update(b"\0")
            digest.update(str(contiguous.shape).encode("ascii"))
            digest.update(b"\0")
            digest.update(str(contiguous.dtype).encode("ascii"))
            digest.update(b"\0")
            digest.update(contiguous.tobytes(order="C"))
        return "sha256:" + digest.hexdigest()

    def manifest(self, include_fingerprint: bool = True) -> Dict[str, Any]:
        tensors = []
        for name, arr in self.tensors.items():
            tensors.append(
                {
                    "name": name,
                    "shape": list(arr.shape),
                    "dtype": str(arr.dtype),
                    "numel": int(arr.size),
                    "nbytes": int(arr.nbytes),
                }
            )
        result: Dict[str, Any] = {
            "source": self.source,
            "tensor_count": len(self.tensors),
            "total_parameters": self.total_parameters,
            "total_bytes": self.total_bytes,
            "tensors": tensors,
            "metadata": dict(self.metadata),
        }
        if include_fingerprint:
            result["fingerprint"] = self.fingerprint()
        return result


def load_bundle(path: Path | str, unsafe_torch_load: bool = False) -> TensorBundle:
    """Load a weight bundle from a file or directory."""

    p = Path(path).expanduser()
    if not p.exists():
        raise WspError(f"path not found: {p}")
    if p.is_dir():
        if is_hf_checkpoint_dir(p):
            return _load_hf_checkpoint(p)
        from .gguf import is_gguf_path

        if is_gguf_path(p):
            return _load_gguf(p)
        return _load_directory(p)
    suffix = p.suffix.lower()
    if suffix == ".gguf":
        return _load_gguf(p)
    if suffix == ".npz":
        return _load_npz(p)
    if suffix == ".safetensors":
        return _load_safetensors(p)
    if suffix == ".json":
        return _load_json(p)
    if suffix in {".pt", ".pth", ".bin"}:
        return _load_torch(p, unsafe=unsafe_torch_load)
    if suffix == ".npy":
        return TensorBundle(OrderedDict([("tensor", np.load(p, allow_pickle=False))]), source=str(p))
    raise WspError(
        f"unsupported format {suffix!r}; use .npz, .safetensors, .json, .pt, .pth, .bin, .npy, or a directory of .npy files"
    )


def save_bundle(bundle: TensorBundle, path: Path | str, compress: bool = False) -> None:
    """Save a bundle, choosing the format from the output suffix."""

    p = Path(path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    suffix = p.suffix.lower()
    if suffix == ".npz":
        payload = {name: np.ascontiguousarray(arr) for name, arr in bundle.tensors.items()}
        if bundle.metadata:
            payload["__wsp_metadata__"] = np.asarray(
                json.dumps(to_jsonable(bundle.metadata))
            )
        if compress:
            np.savez_compressed(p, **payload)
        else:
            np.savez(p, **payload)
        return
    if suffix == ".safetensors":
        try:
            from safetensors.numpy import save_file
        except ImportError as exc:
            raise WspError(
                "saving .safetensors requires the optional dependency; install with "
                "`pip install -e '.[safetensors]'` from the tools directory"
            ) from exc
        payload = {name: np.ascontiguousarray(arr) for name, arr in bundle.tensors.items()}
        metadata = {str(k): str(v) for k, v in bundle.metadata.items()}
        save_file(payload, str(p), metadata=metadata or None)
        return
    if suffix == ".json":
        write_json(p, _bundle_to_json(bundle))
        return
    if p.is_dir() or suffix == "":
        _save_directory(bundle, p)
        return
    if suffix == ".npy":
        if len(bundle.tensors) != 1:
            raise WspError("cannot save a multi-tensor bundle as a single .npy file")
        np.save(p, next(iter(bundle.tensors.values())))
        return
    raise WspError(
        f"unsupported output format {suffix!r}; use .npz, .safetensors, .json, .npy, or a directory"
    )


def _load_gguf(path: Path) -> TensorBundle:
    from .gguf import load_gguf_bundle

    return load_gguf_bundle(path)


def _load_npz(path: Path) -> TensorBundle:
    try:
        data = np.load(path, allow_pickle=False)
    except Exception as exc:  # numpy raises several unrelated exception types
        raise WspError(f"could not read {path}: {exc}") from exc
    metadata: Dict[str, Any] = {}
    tensors: "OrderedDict[str, np.ndarray]" = OrderedDict()
    with data:
        for name in data.files:
            if name == "__wsp_metadata__":
                try:
                    metadata = dict(json.loads(str(data[name].item())))
                except Exception as exc:
                    raise WspError(f"{path}: invalid embedded metadata: {exc}") from exc
                continue
            tensors[name] = np.asarray(data[name])
    return TensorBundle(tensors, metadata=metadata, source=str(path))


def _load_safetensors(path: Path) -> TensorBundle:
    try:
        from safetensors import safe_open
    except ImportError as exc:
        # The raw NumPy reader covers the common dtypes (including BF16).
        try:
            return _load_safetensors_raw(path)
        except (WspError, ValueError, KeyError, OSError):
            raise WspError(
                "reading .safetensors requires the optional dependency; install with "
                "`pip install -e '.[safetensors]'` from the tools directory"
            ) from exc

    metadata: Dict[str, Any] = {}
    tensors: "OrderedDict[str, np.ndarray]" = OrderedDict()
    try:
        with safe_open(str(path), framework="numpy") as handle:
            metadata = dict(handle.metadata() or {})
            for name in handle.keys():
                tensors[name] = np.asarray(handle.get_tensor(name))
        return TensorBundle(tensors, metadata=metadata, source=str(path))
    except Exception as numpy_error:
        # Some dtypes (notably bfloat16) are not supported by the numpy backend.
        # Decode them with pure NumPy before falling back to torch.
        try:
            return _load_safetensors_raw(path)
        except (WspError, ValueError, KeyError, OSError):
            pass
        try:
            from safetensors.torch import load_file

            raw = load_file(str(path), device="cpu")
        except ImportError as exc:
            raise WspError(
                f"could not read {path} with the numpy backend ({numpy_error}); "
                "install torch for bfloat16 support: `pip install -e '.[torch]'`"
            ) from exc
        try:
            tensors = OrderedDict((name, _torch_to_numpy(tensor)) for name, tensor in raw.items())
        except Exception as torch_error:
            raise WspError(
                f"could not read {path}: unsafe or unsupported dtype ({torch_error})"
            ) from torch_error
        return TensorBundle(tensors, metadata=metadata, source=str(path))


# Safetensors dtype codes decodable with NumPy alone.
_SAFETENSORS_DTYPES = {
    "F64": ("<f8", None),
    "F32": ("<f4", None),
    "F16": ("<f2", None),
    "BF16": ("<u2", "bf16"),
    "I64": ("<i8", None),
    "I32": ("<i4", None),
    "I16": ("<i2", None),
    "I8": ("<i1", None),
    "U8": ("<u1", None),
    "BOOL": ("|b1", None),
}


def _load_safetensors_raw(path: Path) -> TensorBundle:
    """Read safetensors directly (header + raw data), including BF16.

    This avoids the torch dependency for bfloat16 checkpoints, which the
    safetensors NumPy backend cannot decode.
    """

    blob = path.read_bytes()
    if len(blob) < 8:
        raise WspError(f"{path}: truncated safetensors header")
    header_len = int.from_bytes(blob[:8], "little")
    if header_len <= 0 or 8 + header_len > len(blob):
        raise WspError(f"{path}: invalid safetensors header length {header_len}")
    try:
        header = json.loads(blob[8 : 8 + header_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise WspError(f"{path}: invalid safetensors header: {exc}") from exc
    if not isinstance(header, dict):
        raise WspError(f"{path}: safetensors header must be an object")

    metadata = header.pop("__metadata__", {}) or {}
    data = memoryview(blob)[8 + header_len :]
    tensors: "OrderedDict[str, np.ndarray]" = OrderedDict()
    for name, spec in header.items():
        if not isinstance(spec, dict):
            raise WspError(f"{path}: invalid tensor entry {name!r}")
        dtype = str(spec.get("dtype", ""))
        if dtype not in _SAFETENSORS_DTYPES:
            raise WspError(f"{path}: unsupported safetensors dtype {dtype!r} for {name!r}")
        np_dtype, special = _SAFETENSORS_DTYPES[dtype]
        shape = tuple(int(v) for v in spec.get("shape", []))
        start, end = (int(v) for v in spec.get("data_offsets", (0, 0)))
        if end < start or end > len(data):
            raise WspError(f"{path}: invalid data offsets for {name!r}")
        arr = np.frombuffer(data[start:end], dtype=np_dtype)
        if special == "bf16":
            arr = (arr.astype(np.uint32) << 16).view(np.float32)
        tensors[name] = arr.reshape(shape).copy()

    if not tensors:
        raise WspError(f"{path}: safetensors file contains no tensors")
    return TensorBundle(tensors, metadata=dict(metadata), source=str(path))


# --- Hugging Face checkpoint resolution -------------------------------------

HF_SAFETENSORS_INDEX = "model.safetensors.index.json"
HF_TORCH_INDEX = "pytorch_model.bin.index.json"
HF_SAFETENSORS_FILE = "model.safetensors"
HF_TORCH_FILE = "pytorch_model.bin"


def is_hf_checkpoint_dir(path: Path | str) -> bool:
    """Return True if *path* looks like a local Hugging Face checkpoint.

    A checkpoint directory has a ``config.json`` and at least one weight file
    (a single safetensors/torch file or a sharded index with its shards).
    """

    p = Path(path).expanduser()
    if not p.is_dir() or not (p / "config.json").is_file():
        return False
    for index_name in (HF_SAFETENSORS_INDEX, HF_TORCH_INDEX):
        if (p / index_name).is_file():
            return True
    return any(
        (p / name).is_file()
        for name in (HF_SAFETENSORS_FILE, HF_TORCH_FILE)
    )


def _resolve_shard(root: Path, relative: str) -> Path:
    """Resolve a shard path relative to *root*, rejecting path traversal."""

    candidate = (root / relative).resolve()
    root_resolved = root.resolve()
    if candidate != root_resolved and root_resolved not in candidate.parents:
        raise WspError(f"checkpoint shard escapes the model directory: {relative!r}")
    return candidate


def _read_hf_index(path: Path) -> Dict[str, str]:
    """Read a Hugging Face weight map, preserving the declared tensor order."""

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise WspError(f"could not read checkpoint index {path}: {exc}") from exc
    mapping = raw.get("weight_map") if isinstance(raw, dict) else None
    if not isinstance(mapping, dict):
        raise WspError(f"{path}: missing 'weight_map' object")
    result: Dict[str, str] = OrderedDict()
    for name, shard in mapping.items():
        if not isinstance(shard, str) or not shard:
            raise WspError(f"{path}: invalid shard for tensor {name!r}")
        result[str(name)] = shard
    return result


def _load_hf_checkpoint(path: Path) -> TensorBundle:
    """Load a local HF checkpoint, including sharded safetensors/torch weights.

    No remote access is performed and no user code is executed. Shard paths are
    resolved relative to the checkpoint directory and path traversal is rejected.
    """

    root = Path(path).expanduser()
    metadata: Dict[str, Any] = {"format": "hf-checkpoint"}
    config_path = root / "config.json"
    if config_path.is_file():
        try:
            metadata["hf_config"] = to_jsonable(json.loads(config_path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            metadata["hf_config"] = None

    weight_map: Dict[str, str] = OrderedDict()
    index_file: Optional[Path] = None
    for index_name in (HF_SAFETENSORS_INDEX, HF_TORCH_INDEX):
        candidate = root / index_name
        if candidate.is_file():
            weight_map = _read_hf_index(candidate)
            index_file = candidate
            break

    tensors: "OrderedDict[str, np.ndarray]" = OrderedDict()

    if index_file is not None:
        metadata["hf_index"] = index_file.name
        # Group tensor names by shard so each shard file is opened once.
        shards: "OrderedDict[str, list]" = OrderedDict()
        for name, shard in weight_map.items():
            shards.setdefault(shard, []).append(name)
        for shard_name, names in shards.items():
            shard_path = _resolve_shard(root, shard_name)
            if not shard_path.is_file():
                raise WspError(f"checkpoint shard not found: {shard_path}")
            if shard_path.suffix.lower() == ".safetensors":
                part = _load_safetensors(shard_path)
                for name in names:
                    if name not in part.tensors:
                        raise WspError(f"{shard_name}: tensor {name!r} referenced by the index is missing")
                    tensors[name] = part.tensors[name]
                if part.metadata and "shard_metadata" not in metadata:
                    metadata["shard_metadata"] = to_jsonable(part.metadata)
            elif shard_path.suffix.lower() in {".bin", ".pt", ".pth"}:
                part = _load_torch(shard_path, unsafe=False)
                for name in names:
                    if name not in part.tensors:
                        raise WspError(f"{shard_name}: tensor {name!r} referenced by the index is missing")
                    tensors[name] = part.tensors[name]
            else:
                raise WspError(f"unsupported checkpoint shard format: {shard_path}")
        # Preserve the exact order declared by the index, not shard grouping order.
        tensors = OrderedDict((name, tensors[name]) for name in weight_map)
    else:
        single = None
        for name in (HF_SAFETENSORS_FILE, HF_TORCH_FILE):
            candidate = root / name
            if candidate.is_file():
                single = candidate
                break
        if single is None:
            raise WspError(f"{root}: no Hugging Face weight file found")
        if single.suffix.lower() == ".safetensors":
            part = _load_safetensors(single)
        else:
            part = _load_torch(single, unsafe=False)
        tensors = part.tensors
        if part.metadata:
            metadata["shard_metadata"] = to_jsonable(part.metadata)

    if not tensors:
        raise WspError(f"{root}: checkpoint contains no tensors")
    return TensorBundle(tensors, metadata=metadata, source=str(root))


def _load_json(path: Path) -> TensorBundle:
    raw = read_json(path)
    metadata: Dict[str, Any] = {}
    if isinstance(raw, dict) and "tensors" in raw:
        metadata = dict(raw.get("metadata") or {})
        payload = raw["tensors"]
    else:
        payload = raw

    if isinstance(payload, list):
        payload = {"tensor": payload}
    if not isinstance(payload, Mapping):
        raise WspError(f"{path}: expected a JSON object of tensor names to arrays")

    tensors: "OrderedDict[str, np.ndarray]" = OrderedDict()
    for name, value in payload.items():
        if isinstance(value, Mapping) and "data" in value:
            data = value["data"]
            arr = np.asarray(data)
            shape = value.get("shape")
            if shape is not None:
                try:
                    arr = arr.reshape(tuple(int(x) for x in shape))
                except Exception as exc:
                    raise WspError(f"{path}: tensor {name!r} has invalid shape {shape!r}") from exc
            dtype = value.get("dtype")
            if dtype is not None:
                try:
                    arr = arr.astype(dtype)
                except Exception as exc:
                    raise WspError(f"{path}: tensor {name!r} has invalid dtype {dtype!r}") from exc
        else:
            arr = np.asarray(value)
        if arr.dtype == object:
            raise WspError(f"{path}: tensor {name!r} is ragged or non-numeric")
        tensors[str(name)] = arr
    return TensorBundle(tensors, metadata=metadata, source=str(path))


def _load_torch(path: Path, unsafe: bool = False) -> TensorBundle:
    try:
        import torch
    except ImportError as exc:
        raise WspError(
            "reading .pt/.pth/.bin requires the optional dependency; install with "
            "`pip install -e '.[torch]'` from the tools directory"
        ) from exc

    obj: Any
    try:
        obj = torch.load(str(path), map_location="cpu", weights_only=True)
    except TypeError:
        # Older PyTorch versions do not support weights_only.
        if not unsafe:
            raise WspError(
                "this PyTorch version cannot load with weights_only=True; "
                "re-run with --unsafe-torch-load if you trust the file"
            )
        obj = torch.load(str(path), map_location="cpu")
    except Exception as exc:
        if not unsafe:
            raise WspError(
                f"safe PyTorch load failed for {path} ({exc}); "
                "re-run with --unsafe-torch-load only if you trust the file"
            ) from exc
        obj = torch.load(str(path), map_location="cpu")

    tensors: "OrderedDict[str, np.ndarray]" = OrderedDict()
    for name, tensor in _walk_torch(obj):
        tensors[name] = _torch_to_numpy(tensor)
    if not tensors:
        raise WspError(f"{path}: no tensors found in the checkpoint")
    return TensorBundle(tensors, metadata={"format": "torch"}, source=str(path))


def _walk_torch(obj: Any, prefix: str = "") -> Iterator[tuple]:
    import torch

    if isinstance(obj, torch.Tensor):
        yield prefix or "tensor", obj
        return
    if isinstance(obj, Mapping):
        keys = list(obj.keys())
        # Unwrap the usual checkpoint wrappers.
        if len(keys) == 1 and str(keys[0]) in {"state_dict", "model_state_dict", "model", "net"}:
            yield from _walk_torch(obj[keys[0]], prefix)
            return
        for key, value in obj.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, torch.Tensor):
                yield name, value
            elif isinstance(value, Mapping):
                yield from _walk_torch(value, name)
        return


def _torch_to_numpy(tensor: Any) -> np.ndarray:
    import torch

    if not isinstance(tensor, torch.Tensor):
        return np.asarray(tensor)
    tensor = tensor.detach().cpu()
    if tensor.dtype == torch.bfloat16:
        return tensor.float().numpy()
    return tensor.numpy()


def _load_directory(path: Path) -> TensorBundle:
    files = sorted(path.rglob("*.npy"))
    if not files:
        raise WspError(f"{path}: no .npy files found")

    # ``wsp`` writes an index so that tensor names containing slashes and the
    # original tensor order survive a directory round-trip. Directories from
    # other tools fall back to dotted relative paths in sorted order.
    indexed: Dict[str, str] = {}
    order: List[str] = []
    index_path = path / "tensor_index.json"
    if index_path.exists():
        raw_index = read_json(index_path)
        if isinstance(raw_index, list):
            for entry in raw_index:
                if (
                    isinstance(entry, Mapping)
                    and isinstance(entry.get("file"), str)
                    and isinstance(entry.get("name"), str)
                ):
                    indexed[entry["file"]] = entry["name"]
                    order.append(entry["file"])

    files_by_relative = {str(file.relative_to(path)): file for file in files}
    ordered_files = [files_by_relative.pop(relative) for relative in order if relative in files_by_relative]
    ordered_files.extend(files_by_relative[relative] for relative in sorted(files_by_relative))

    tensors: "OrderedDict[str, np.ndarray]" = OrderedDict()
    for file_path in ordered_files:
        relative = str(file_path.relative_to(path))
        if relative in indexed:
            name = indexed[relative]
        else:
            stem = file_path.relative_to(path).with_suffix("")
            name = ".".join(stem.parts)
        if name in tensors:
            raise WspError(f"{path}: duplicate tensor name {name!r} from {relative}")
        tensors[name] = np.load(file_path, allow_pickle=False)

    metadata: Dict[str, Any] = {}
    metadata_path = path / "metadata.json"
    if metadata_path.exists():
        loaded = read_json(metadata_path)
        if isinstance(loaded, dict):
            metadata = loaded
    return TensorBundle(tensors, metadata=metadata, source=str(path))


def _save_directory(bundle: TensorBundle, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    used = set()
    index: List[Dict[str, str]] = []
    for name, arr in bundle.tensors.items():
        filename = name.replace("/", "__").replace("\\", "__") + ".npy"
        if filename in used:
            raise WspError(f"duplicate filename after sanitizing tensor name {name!r}")
        used.add(filename)
        np.save(path / filename, arr)
        index.append({"file": filename, "name": str(name)})
    write_json(path / "tensor_index.json", index)
    if bundle.metadata:
        write_json(path / "metadata.json", bundle.metadata)


def _bundle_to_json(bundle: TensorBundle) -> Dict[str, Any]:
    tensors: Dict[str, Any] = {}
    for name, arr in bundle.tensors.items():
        tensors[name] = {
            "dtype": str(arr.dtype),
            "shape": list(arr.shape),
            "data": to_jsonable(arr),
        }
    return {"metadata": to_jsonable(bundle.metadata), "tensors": tensors}
