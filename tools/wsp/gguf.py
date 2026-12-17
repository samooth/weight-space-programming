"""GGUF v2/v3 reader with bit-exact NumPy dequantization.

Ported from CORTEX's ``cortex_lab/gguf_xray.py`` (MIT, James Jackson),
restricted to local files: no HTTP range requests, no remote downloads.
It parses headers, metadata and the tensor table with seeks (never loading
the whole file), and decodes tensors on demand.

Supported GGML types: F32, F16, BF16, I8/I16/I32, Q4_0, Q4_1, Q5_0, Q5_1,
Q8_0, Q8_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL and MXFP4.
"""

from __future__ import annotations

import math
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .errors import WspError

GGUF_MAGIC = b"GGUF"
GGUF_DEFAULT_ALIGNMENT = 32

# type_id: (name, block_size, bytes_per_block)
GGML_TYPES: Dict[int, Tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
}

SUPPORTED_DEQUANT_TYPES = {0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 20, 24, 25, 26, 30, 39}

_IQ4_NL_LUT = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)

_MXFP4_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def ggml_type_info(type_id: int) -> Tuple[str, int, int]:
    return GGML_TYPES.get(int(type_id), (f"UNKNOWN_{type_id}", 1, 1))


def ggml_tensor_nbytes(dims: Tuple[int, ...], type_id: int) -> int:
    """Exact byte length of a GGML tensor given GGUF dims (innermost first)."""

    _, block_size, type_size = ggml_type_info(type_id)
    n_elems = 1
    for dim in dims:
        n_elems *= int(dim)
    if n_elems == 0:
        return 0
    if block_size == 1:
        return n_elems * type_size
    if n_elems % block_size != 0:
        raise WspError(
            f"element count {n_elems} not divisible by GGML block_size {block_size} (type={type_id})"
        )
    return (n_elems // block_size) * type_size


def _unpack_k4_scales_mins(scales_bytes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized ``get_scale_min_k4`` for Q4_K / Q5_K (``[N, 12]`` uint8)."""

    q = scales_bytes.astype(np.uint16)
    sc = np.empty((q.shape[0], 8), dtype=np.float32)
    mn = np.empty((q.shape[0], 8), dtype=np.float32)
    sc[:, 0:4] = (q[:, 0:4] & 63).astype(np.float32)
    mn[:, 0:4] = (q[:, 4:8] & 63).astype(np.float32)
    sc[:, 4:8] = ((q[:, 8:12] & 0x0F) | ((q[:, 0:4] >> 6) << 4)).astype(np.float32)
    mn[:, 4:8] = ((q[:, 8:12] >> 4) | ((q[:, 4:8] >> 6) << 4)).astype(np.float32)
    return sc, mn


def dequantize_ggml_blocks(raw: bytes, dims_gguf: Tuple[int, ...], type_id: int) -> np.ndarray:
    """Bit-exact NumPy dequantization of raw GGML bytes into float32.

    GGUF stores ``dims_gguf = (ne0, ne1, ...)`` with ``ne0`` innermost; the
    returned array uses NumPy order ``tuple(reversed(dims_gguf))``.
    """

    np_shape = tuple(int(d) for d in reversed(dims_gguf))
    n_elems = int(math.prod(np_shape)) if np_shape else 0
    if n_elems == 0:
        return np.empty(np_shape, dtype=np.float32)

    tname, block_size, type_size = ggml_type_info(type_id)
    expected_bytes = ggml_tensor_nbytes(dims_gguf, type_id)
    if len(raw) < expected_bytes:
        raise WspError(f"short read for {tname}: got {len(raw)} bytes, need {expected_bytes}")
    buf = memoryview(raw)[:expected_bytes]

    if type_id == 0:  # F32
        return np.frombuffer(buf, dtype="<f4").reshape(np_shape).copy()
    if type_id == 1:  # F16
        return np.frombuffer(buf, dtype="<f2").astype(np.float32).reshape(np_shape)
    if type_id == 30:  # BF16
        u16 = np.frombuffer(buf, dtype="<u2")
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32).reshape(np_shape).copy()
    if type_id == 24:  # I8
        return np.frombuffer(buf, dtype="<i1").astype(np.float32).reshape(np_shape)
    if type_id == 25:  # I16
        return np.frombuffer(buf, dtype="<i2").astype(np.float32).reshape(np_shape)
    if type_id == 26:  # I32
        return np.frombuffer(buf, dtype="<i4").astype(np.float32).reshape(np_shape)

    n_blocks = n_elems // block_size
    b = np.frombuffer(buf, dtype=np.uint8).reshape(n_blocks, type_size)

    if type_id == 2:  # Q4_0
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)
        qs = b[:, 2:18]
        lo = (qs & 0x0F).astype(np.int16) - 8
        hi = (qs >> 4).astype(np.int16) - 8
        return (np.concatenate([lo, hi], axis=1).astype(np.float32) * d).reshape(np_shape)

    if type_id == 3:  # Q4_1
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)
        m = b[:, 2:4].copy().view("<f2").astype(np.float32)
        qs = b[:, 4:20]
        lo = (qs & 0x0F).astype(np.float32)
        hi = (qs >> 4).astype(np.float32)
        return (np.concatenate([lo, hi], axis=1) * d + m).reshape(np_shape)

    if type_id == 6:  # Q5_0
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)
        qh = b[:, 2:6].copy().view("<u4")
        qs = b[:, 6:22]
        shifts_lo = np.arange(16, dtype=np.uint32)[None, :]
        shifts_hi = np.arange(16, 32, dtype=np.uint32)[None, :]
        xh0 = ((qh >> shifts_lo) & 1).astype(np.int16) << 4
        xh1 = ((qh >> shifts_hi) & 1).astype(np.int16) << 4
        x0 = ((qs & 0x0F).astype(np.int16) | xh0) - 16
        x1 = ((qs >> 4).astype(np.int16) | xh1) - 16
        return (np.concatenate([x0, x1], axis=1).astype(np.float32) * d).reshape(np_shape)

    if type_id == 7:  # Q5_1
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)
        m = b[:, 2:4].copy().view("<f2").astype(np.float32)
        qh = b[:, 4:8].copy().view("<u4")
        qs = b[:, 8:24]
        shifts_lo = np.arange(16, dtype=np.uint32)[None, :]
        shifts_hi = np.arange(16, 32, dtype=np.uint32)[None, :]
        xh0 = ((qh >> shifts_lo) & 1).astype(np.int16) << 4
        xh1 = ((qh >> shifts_hi) & 1).astype(np.int16) << 4
        x0 = (qs & 0x0F).astype(np.int16) | xh0
        x1 = (qs >> 4).astype(np.int16) | xh1
        return (np.concatenate([x0, x1], axis=1).astype(np.float32) * d + m).reshape(np_shape)

    if type_id == 8:  # Q8_0
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)
        qs = b[:, 2:34].copy().view(np.int8).astype(np.float32)
        return (qs * d).reshape(np_shape)

    if type_id == 9:  # Q8_1
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)
        qs = b[:, 4:36].copy().view(np.int8).astype(np.float32)
        return (qs * d).reshape(np_shape)

    if type_id == 20:  # IQ4_NL
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)
        qs = b[:, 2:18]
        lo = _IQ4_NL_LUT[qs & 0x0F]
        hi = _IQ4_NL_LUT[qs >> 4]
        return (np.concatenate([lo, hi], axis=1) * d).reshape(np_shape)

    if type_id == 39:  # MXFP4
        e = b[:, 0:1].astype(np.float32)
        sc = np.exp2(e - np.float32(127.0))
        qs = b[:, 1:17]
        lo = _MXFP4_E2M1_LUT[qs & 0x0F]
        hi = _MXFP4_E2M1_LUT[qs >> 4]
        return (np.concatenate([lo, hi], axis=1) * sc).reshape(np_shape)

    if type_id == 10:  # Q2_K
        scales, qs = b[:, 0:16], b[:, 16:80]
        d = b[:, 80:82].copy().view("<f2").astype(np.float32)
        dmin = b[:, 82:84].copy().view("<f2").astype(np.float32)
        dl = d * (scales & 0x0F).astype(np.float32)
        ml = dmin * (scales >> 4).astype(np.float32)
        out = np.empty((n_blocks, 256), dtype=np.float32)
        is_idx = 0
        for half in range(2):
            q = qs[:, half * 32 : (half + 1) * 32]
            base = half * 128
            for step, shift in enumerate((0, 2, 4, 6)):
                y_off = base + step * 32
                out[:, y_off : y_off + 16] = dl[:, is_idx : is_idx + 1] * ((q[:, 0:16] >> shift) & 3).astype(np.float32) - ml[:, is_idx : is_idx + 1]
                is_idx += 1
                out[:, y_off + 16 : y_off + 32] = dl[:, is_idx : is_idx + 1] * ((q[:, 16:32] >> shift) & 3).astype(np.float32) - ml[:, is_idx : is_idx + 1]
                is_idx += 1
        return out.reshape(np_shape)

    if type_id == 11:  # Q3_K
        hmask, qs = b[:, 0:32], b[:, 32:96]
        sc_raw = b[:, 96:108].copy().view("<u4")
        d = b[:, 108:110].copy().view("<f2").astype(np.float32)
        km1, km2 = np.uint32(0x03030303), np.uint32(0x0F0F0F0F)
        a0, a1, tmp = sc_raw[:, 0], sc_raw[:, 1], sc_raw[:, 2]
        aux = np.empty((n_blocks, 4), dtype=np.uint32)
        aux[:, 0] = (a0 & km2) | (((tmp >> 0) & km1) << 4)
        aux[:, 1] = (a1 & km2) | (((tmp >> 2) & km1) << 4)
        aux[:, 2] = ((a0 >> 4) & km2) | (((tmp >> 4) & km1) << 4)
        aux[:, 3] = ((a1 >> 4) & km2) | (((tmp >> 6) & km1) << 4)
        scales16 = aux.view(np.uint8).astype(np.int16) - 32
        dl = d * scales16.astype(np.float32)
        out = np.empty((n_blocks, 256), dtype=np.float32)
        is_idx = 0
        m_bit = 1
        for half in range(2):
            q = qs[:, half * 32 : (half + 1) * 32]
            base = half * 128
            for step, shift in enumerate((0, 2, 4, 6)):
                y_off = base + step * 32
                q_lo = ((q[:, 0:16] >> shift) & 3).astype(np.int16) - np.where((hmask[:, 0:16] & m_bit) != 0, 0, 4)
                out[:, y_off : y_off + 16] = dl[:, is_idx : is_idx + 1] * q_lo.astype(np.float32)
                is_idx += 1
                q_hi = ((q[:, 16:32] >> shift) & 3).astype(np.int16) - np.where((hmask[:, 16:32] & m_bit) != 0, 0, 4)
                out[:, y_off + 16 : y_off + 32] = dl[:, is_idx : is_idx + 1] * q_hi.astype(np.float32)
                is_idx += 1
                m_bit <<= 1
        return out.reshape(np_shape)

    if type_id == 12:  # Q4_K
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)
        dmin = b[:, 2:4].copy().view("<f2").astype(np.float32)
        sc, mn = _unpack_k4_scales_mins(b[:, 4:16])
        qs = b[:, 16:144]
        out = np.empty((n_blocks, 256), dtype=np.float32)
        for g in range(4):
            q = qs[:, g * 32 : (g + 1) * 32]
            d1, m1 = d * sc[:, 2 * g : 2 * g + 1], dmin * mn[:, 2 * g : 2 * g + 1]
            d2, m2 = d * sc[:, 2 * g + 1 : 2 * g + 2], dmin * mn[:, 2 * g + 1 : 2 * g + 2]
            out[:, g * 64 : g * 64 + 32] = d1 * (q & 0x0F).astype(np.float32) - m1
            out[:, g * 64 + 32 : (g + 1) * 64] = d2 * (q >> 4).astype(np.float32) - m2
        return out.reshape(np_shape)

    if type_id == 13:  # Q5_K
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)
        dmin = b[:, 2:4].copy().view("<f2").astype(np.float32)
        sc, mn = _unpack_k4_scales_mins(b[:, 4:16])
        qh, qs = b[:, 16:48], b[:, 48:176]
        out = np.empty((n_blocks, 256), dtype=np.float32)
        for g in range(4):
            q = qs[:, g * 32 : (g + 1) * 32]
            u1, u2 = 1 << (2 * g), 1 << (2 * g + 1)
            q1 = (q & 0x0F).astype(np.float32) + np.where((qh & u1) != 0, 16.0, 0.0).astype(np.float32)
            q2 = (q >> 4).astype(np.float32) + np.where((qh & u2) != 0, 16.0, 0.0).astype(np.float32)
            d1, m1 = d * sc[:, 2 * g : 2 * g + 1], dmin * mn[:, 2 * g : 2 * g + 1]
            d2, m2 = d * sc[:, 2 * g + 1 : 2 * g + 2], dmin * mn[:, 2 * g + 1 : 2 * g + 2]
            out[:, g * 64 : g * 64 + 32] = d1 * q1 - m1
            out[:, g * 64 + 32 : (g + 1) * 64] = d2 * q2 - m2
        return out.reshape(np_shape)

    if type_id == 14:  # Q6_K
        ql, qh = b[:, 0:128], b[:, 128:192]
        sc = b[:, 192:208].view(np.int8).astype(np.float32)
        d = b[:, 208:210].copy().view("<f2").astype(np.float32)
        out = np.empty((n_blocks, 256), dtype=np.float32)
        is_l = np.arange(32) // 16
        for half in range(2):
            ql_h = ql[:, half * 64 : (half + 1) * 64]
            qh_h = qh[:, half * 32 : (half + 1) * 32]
            sc_h = sc[:, half * 8 : (half + 1) * 8]
            base = half * 128
            q1 = ((ql_h[:, 0:32] & 0x0F) | (((qh_h >> 0) & 3) << 4)).astype(np.int16) - 32
            q2 = ((ql_h[:, 32:64] & 0x0F) | (((qh_h >> 2) & 3) << 4)).astype(np.int16) - 32
            q3 = ((ql_h[:, 0:32] >> 4) | (((qh_h >> 4) & 3) << 4)).astype(np.int16) - 32
            q4 = ((ql_h[:, 32:64] >> 4) | (((qh_h >> 6) & 3) << 4)).astype(np.int16) - 32
            out[:, base + 0 : base + 32] = d * sc_h[:, is_l + 0] * q1.astype(np.float32)
            out[:, base + 32 : base + 64] = d * sc_h[:, is_l + 2] * q2.astype(np.float32)
            out[:, base + 64 : base + 96] = d * sc_h[:, is_l + 4] * q3.astype(np.float32)
            out[:, base + 96 : base + 128] = d * sc_h[:, is_l + 6] * q4.astype(np.float32)
        return out.reshape(np_shape)

    raise WspError(f"GGML dequantizer not implemented for type {type_id} ({tname})")


_SCALAR_FMT: Dict[int, Tuple[str, int]] = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<?", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}


class _ByteReader:
    """Seekable local-file byte reader with a small forward buffer."""

    def __init__(self, path: Path, chunk_bytes: int = 1024 * 1024):
        self.path = path
        self._file = path.open("rb")
        self.chunk_bytes = int(chunk_bytes)
        self._buf = bytearray()
        self.file_size = path.stat().st_size
        self.pos = 0

    def close(self) -> None:
        self._file.close()

    def _ensure(self, end_pos: int) -> None:
        if end_pos <= len(self._buf):
            return
        self._file.seek(len(self._buf))
        need = max(end_pos - len(self._buf), self.chunk_bytes)
        self._buf.extend(self._file.read(need))
        if end_pos > len(self._buf):
            raise WspError(f"{self.path}: unexpected EOF at byte {end_pos}")

    def read(self, n: int) -> bytes:
        end = self.pos + n
        self._ensure(end)
        out = bytes(self._buf[self.pos : end])
        self.pos = end
        return out

    def skip(self, n: int) -> None:
        end = self.pos + n
        self._ensure(end)
        self.pos = end

    def read_range(self, offset: int, length: int) -> bytes:
        if length <= 0:
            return b""
        self._file.seek(offset)
        return self._file.read(length)


@dataclass
class GGUFTensorInfo:
    name: str
    dims: Tuple[int, ...]
    np_shape: Tuple[int, ...]
    type_id: int
    type_name: str
    offset: int
    nbytes: int
    n_elements: int
    shard_source: str
    shard_index: int
    data_start: int

    @property
    def absolute_offset(self) -> int:
        return self.data_start + self.offset


@dataclass
class GGUFIndex:
    source: str
    version: int
    alignment: int
    metadata: Dict[str, Any]
    tensors: Dict[str, GGUFTensorInfo] = field(default_factory=dict)
    shards: List[str] = field(default_factory=list)

    def read_tensor_raw(self, name: str) -> bytes:
        info = self.tensors[name]
        with Path(info.shard_source).open("rb") as handle:
            handle.seek(info.absolute_offset)
            raw = handle.read(info.nbytes)
        if len(raw) != info.nbytes:
            raise WspError(f"{info.shard_source}: short read for tensor {name!r}")
        return raw

    def decode_tensor(self, name: str) -> Tuple[np.ndarray, Dict[str, Any]]:
        info = self.tensors[name]
        raw = self.read_tensor_raw(name)
        weights = dequantize_ggml_blocks(raw, info.dims, info.type_id)
        meta = {
            "format": "gguf",
            "tensor": name,
            "ggml_type": info.type_name,
            "ggml_type_id": info.type_id,
            "dtype": info.type_name,
            "shape": list(info.np_shape),
            "gguf_dims": list(info.dims),
            "raw_bytes": len(raw),
            "shard": Path(info.shard_source).name,
            "absolute_offset": info.absolute_offset,
            "bits_per_weight": round((len(raw) * 8.0) / max(info.n_elements, 1), 4),
        }
        return weights, meta

    def summary(self) -> Dict[str, Any]:
        quant_bytes: Dict[str, int] = {}
        quant_params: Dict[str, int] = {}
        quant_counts: Dict[str, int] = {}
        total_bytes = 0
        total_params = 0
        for tensor in self.tensors.values():
            quant_bytes[tensor.type_name] = quant_bytes.get(tensor.type_name, 0) + tensor.nbytes
            quant_params[tensor.type_name] = quant_params.get(tensor.type_name, 0) + tensor.n_elements
            quant_counts[tensor.type_name] = quant_counts.get(tensor.type_name, 0) + 1
            total_bytes += tensor.nbytes
            total_params += tensor.n_elements
        breakdown = {
            quant: {
                "tensors": quant_counts[quant],
                "params": quant_params[quant],
                "param_share_pct": round(100.0 * quant_params[quant] / max(total_params, 1), 2),
                "bytes": quant_bytes[quant],
                "mib": round(quant_bytes[quant] / (1024**2), 2),
                "effective_bpw": round((quant_bytes[quant] * 8.0) / max(quant_params[quant], 1), 3),
            }
            for quant in sorted(quant_bytes, key=lambda k: quant_bytes[k], reverse=True)
        }
        arch = str(self.metadata.get("general.architecture", "unknown"))
        return {
            "format": "gguf",
            "source": self.source,
            "n_shards": len(self.shards),
            "gguf_version": self.version,
            "architecture": arch,
            "model_name": self.metadata.get("general.name"),
            "block_count": self.metadata.get(f"{arch}.block_count"),
            "embedding_length": self.metadata.get(f"{arch}.embedding_length"),
            "head_count": self.metadata.get(f"{arch}.attention.head_count"),
            "expert_count": self.metadata.get(f"{arch}.expert_count"),
            "n_tensors": len(self.tensors),
            "total_params": total_params,
            "total_tensor_mib": round(total_bytes / (1024**2), 3),
            "effective_bpw": round((total_bytes * 8.0) / max(total_params, 1), 4),
            "quant_breakdown": breakdown,
            "metadata_keys": len(self.metadata),
        }


_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def _parse_single_shard(
    path: Path,
    shard_index: int,
    metadata_out: Dict[str, Any],
    tensors_out: Dict[str, GGUFTensorInfo],
) -> Tuple[int, int]:
    reader = _ByteReader(path)
    try:
        magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", reader.read(24))
        if magic != GGUF_MAGIC:
            raise WspError(f"not a GGUF file: {path} (magic={magic!r})")
        if version not in (2, 3):
            raise WspError(f"unsupported GGUF version {version} in {path}")

        def _read_str() -> str:
            length = struct.unpack("<Q", reader.read(8))[0]
            return reader.read(length).decode("utf-8", errors="replace")

        def _skip_str() -> None:
            reader.skip(struct.unpack("<Q", reader.read(8))[0])

        def _read_val(vtype: int, key_name: str = "") -> Any:
            if vtype in _SCALAR_FMT:
                fmt, size = _SCALAR_FMT[vtype]
                return struct.unpack(fmt, reader.read(size))[0]
            if vtype == 8:
                return _read_str()
            if vtype == 9:  # ARRAY
                etype, count = struct.unpack("<IQ", reader.read(12))
                keep_tokens = key_name in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges") and etype == 8
                if keep_tokens:
                    return [_read_str() for _ in range(count)]
                if count <= 32 and etype in _SCALAR_FMT:
                    fmt, size = _SCALAR_FMT[etype]
                    raw = reader.read(count * size)
                    return list(struct.unpack(f"<{count}{fmt[1:]}", raw))
                if count <= 16 and etype == 8:
                    return [_read_str() for _ in range(count)]
                if etype in _SCALAR_FMT:
                    _, size = _SCALAR_FMT[etype]
                    reader.skip(count * size)
                elif etype == 8:
                    for _ in range(count):
                        _skip_str()
                else:
                    for _ in range(count):
                        _read_val(etype)
                return {"__array_len__": int(count), "__elem_type__": int(etype)}
            raise WspError(f"unknown GGUF metadata value type {vtype} for key {key_name!r}")

        for _ in range(n_kv):
            key = _read_str()
            vtype = struct.unpack("<I", reader.read(4))[0]
            value = _read_val(vtype, key_name=key)
            if isinstance(value, dict) and "__array_len__" in value:
                metadata_out[f"{key}.__len__"] = value["__array_len__"]
            else:
                metadata_out[key] = value

        alignment = int(metadata_out.get("general.alignment", GGUF_DEFAULT_ALIGNMENT) or GGUF_DEFAULT_ALIGNMENT)
        raw_tensors: List[Tuple[str, Tuple[int, ...], int, int]] = []
        for _ in range(n_tensors):
            name = _read_str()
            n_dims = struct.unpack("<I", reader.read(4))[0]
            dims = struct.unpack(f"<{n_dims}Q", reader.read(8 * n_dims))
            type_id, offset = struct.unpack("<IQ", reader.read(12))
            raw_tensors.append((name, tuple(int(d) for d in dims), int(type_id), int(offset)))

        pad = (alignment - (reader.pos % alignment)) % alignment
        data_start = reader.pos + pad

        for name, dims, type_id, offset in raw_tensors:
            if name in tensors_out:
                raise WspError(f"duplicate tensor {name!r} across GGUF shards")
            type_name, _, _ = ggml_type_info(type_id)
            n_elems = int(math.prod(dims)) if dims else 0
            tensors_out[name] = GGUFTensorInfo(
                name=name,
                dims=dims,
                np_shape=tuple(reversed(dims)),
                type_id=type_id,
                type_name=type_name,
                offset=offset,
                nbytes=ggml_tensor_nbytes(dims, type_id),
                n_elements=n_elems,
                shard_source=str(path),
                shard_index=shard_index,
                data_start=data_start,
            )
        return version, alignment
    finally:
        reader.close()


def is_gguf_path(path: Path) -> bool:
    """True for a ``.gguf`` file or a directory containing GGUF shards."""

    p = Path(path)
    if p.is_file() and p.suffix.lower() == ".gguf":
        return True
    return p.is_dir() and any(p.glob("*.gguf"))


def open_gguf(path: str | Path) -> GGUFIndex:
    """Parse GGUF headers and tensor tables without loading tensor data."""

    p = Path(path).expanduser()
    if p.is_file():
        shard_files = [p]
    elif p.is_dir():
        shard_files = sorted(p.glob("*.gguf"))
        if not shard_files:
            raise WspError(f"{p}: no .gguf files found")
    else:
        raise WspError(f"path not found: {p}")

    def sort_key(item: Path) -> Tuple[int, str]:
        match = _SHARD_RE.match(item.name)
        return (int(match.group(2)) if match else 0, item.name)

    shard_files.sort(key=sort_key)
    metadata: Dict[str, Any] = {}
    tensors: Dict[str, GGUFTensorInfo] = {}
    version = 0
    alignment = GGUF_DEFAULT_ALIGNMENT
    for index, shard in enumerate(shard_files):
        version, alignment = _parse_single_shard(shard, index, metadata, tensors)

    if not tensors:
        raise WspError(f"{p}: GGUF contains no tensors")
    return GGUFIndex(
        source=str(p),
        version=version,
        alignment=alignment,
        metadata=metadata,
        tensors=tensors,
        shards=[shard.name for shard in shard_files],
    )


def load_gguf_bundle(path: str | Path):
    """Decode every GGUF tensor into a :class:`wsp.io.TensorBundle`."""

    from collections import OrderedDict

    from .io import TensorBundle

    index = open_gguf(path)
    tensors: "OrderedDict[str, np.ndarray]" = OrderedDict()
    tensor_meta: Dict[str, Any] = {}
    for name in index.tensors:
        weights, meta = index.decode_tensor(name)
        tensors[name] = weights
        tensor_meta[name] = meta
    metadata = index.summary()
    metadata["tensor_meta"] = tensor_meta
    return TensorBundle(tensors, metadata=metadata, source=index.source)
