"""Tests for the GGUF reader and NumPy-only safetensors decoding."""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))

from wsp.errors import WspError  # noqa: E402
from wsp.gguf import (  # noqa: E402
    dequantize_ggml_blocks,
    ggml_tensor_nbytes,
    open_gguf,
)
from wsp.io import TensorBundle, load_bundle, save_bundle  # noqa: E402


def _str(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def write_gguf(path: Path, tensors, *, architecture: str = "tiny", alignment: int = 32) -> None:
    """Write a minimal GGUF v3 file.

    ``tensors`` is a list of ``(name, dims, type_id, raw_bytes)`` with GGUF dim
    order (innermost first).
    """

    out = bytearray(b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors)) + struct.pack("<Q", 2))
    out += _str("general.alignment") + struct.pack("<I", 4) + struct.pack("<I", alignment)
    out += _str("general.architecture") + struct.pack("<I", 8) + _str(architecture)
    offset = 0
    for name, dims, type_id, raw in tensors:
        out += _str(name) + struct.pack("<I", len(dims))
        for dim in dims:
            out += struct.pack("<Q", dim)
        out += struct.pack("<I", type_id) + struct.pack("<Q", offset)
        offset += len(raw)
    while len(out) % alignment:
        out += b"\x00"
    for _, _, _, raw in tensors:
        out += raw
    path.write_bytes(out)


def q8_block(values: np.ndarray, scale: float = 0.5) -> bytes:
    return np.float16(scale).tobytes() + values.astype(np.int8).tobytes()


def q4_0_block(low: np.ndarray, high: np.ndarray, scale: float = 0.25) -> bytes:
    packed = ((high.astype(np.uint8) + 8) << 4) | (low.astype(np.uint8) + 8)
    return np.float16(scale).tobytes() + packed.tobytes()


class DequantTests(unittest.TestCase):
    def test_f32_f16_bf16(self) -> None:
        raw = np.arange(6, dtype="<f4").tobytes()
        out = dequantize_ggml_blocks(raw, (2, 3), 0)
        self.assertEqual(out.shape, (3, 2))  # reversed GGUF dims
        np.testing.assert_allclose(out, np.arange(6, dtype=np.float32).reshape(3, 2))

        raw = np.array([1.5, 2.5], dtype="<f2").tobytes()
        np.testing.assert_allclose(dequantize_ggml_blocks(raw, (2,), 1), [1.5, 2.5])

        values = np.array([1.5, 2.5], dtype=np.float32)
        raw = (values.view(np.uint32) >> 16).astype(np.uint16).tobytes()
        np.testing.assert_allclose(dequantize_ggml_blocks(raw, (2,), 30), values)

    def test_q8_0(self) -> None:
        values = np.arange(-16, 16, dtype=np.int8)
        out = dequantize_ggml_blocks(q8_block(values), (32,), 8)
        np.testing.assert_allclose(out, values.astype(np.float32) * 0.5)

    def test_q4_0(self) -> None:
        low = np.arange(16, dtype=np.int8) - 8
        high = np.arange(16, dtype=np.int8) - 8
        out = dequantize_ggml_blocks(q4_0_block(low, high), (32,), 2)
        np.testing.assert_allclose(out, np.concatenate([low, high]).astype(np.float32) * 0.25)

    def test_q4_k(self) -> None:
        # d=1, dmin=0, all scales 1 and mins 0, qs = 0x21 -> low nibble 1, high nibble 2.
        block = bytearray()
        block += np.float16(1.0).tobytes() + np.float16(0.0).tobytes()
        block += bytes([1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1])
        block += bytes([0x21] * 128)
        out = dequantize_ggml_blocks(bytes(block), (256,), 12)
        expected = np.empty(256, dtype=np.float32)
        for group in range(4):
            expected[group * 64 : group * 64 + 32] = 1.0
            expected[group * 64 + 32 : (group + 1) * 64] = 2.0
        np.testing.assert_allclose(out, expected)

    def test_q6_k(self) -> None:
        # ql=0, qh=0 -> quant = -32; scales all 1; d=1.
        block = bytearray(210)
        block[192:208] = bytes([1] * 16)
        block[208:210] = np.float16(1.0).tobytes()
        out = dequantize_ggml_blocks(bytes(block), (256,), 14)
        np.testing.assert_allclose(out, np.full(256, -32.0, dtype=np.float32))

    def test_unsupported_type(self) -> None:
        with self.assertRaises(WspError):
            dequantize_ggml_blocks(b"\x00" * 10, (10,), 16)  # IQ2_XXS

    def test_nbytes_validation(self) -> None:
        self.assertEqual(ggml_tensor_nbytes((32,), 8), 34)
        with self.assertRaises(WspError):
            ggml_tensor_nbytes((10,), 8)  # not divisible by block size
        with self.assertRaises(WspError):
            dequantize_ggml_blocks(b"\x00", (32,), 8)  # short read


class GgufBundleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_load_single_file(self) -> None:
        path = self.root / "tiny.gguf"
        values = np.arange(-16, 16, dtype=np.int8)
        write_gguf(
            path,
            [
                ("w_f32", (3, 2), 0, np.arange(6, dtype="<f4").tobytes()),
                ("w_q8", (32,), 8, q8_block(values)),
            ],
        )
        bundle = load_bundle(path)
        self.assertEqual(list(bundle.tensors), ["w_f32", "w_q8"])
        np.testing.assert_allclose(bundle.tensors["w_q8"], values.astype(np.float32) * 0.5)
        self.assertEqual(bundle.metadata["format"], "gguf")
        self.assertEqual(bundle.metadata["architecture"], "tiny")
        self.assertEqual(bundle.metadata["n_tensors"], 2)
        self.assertGreater(bundle.metadata["effective_bpw"], 0)
        self.assertEqual(bundle.source, str(path))

    def test_load_sharded_directory(self) -> None:
        root = self.root / "sharded"
        root.mkdir()
        write_gguf(
            root / "model-00001-of-00002.gguf",
            [("a", (2,), 0, np.array([1.0, 2.0], dtype="<f4").tobytes())],
        )
        write_gguf(
            root / "model-00002-of-00002.gguf",
            [("b", (2,), 0, np.array([3.0, 4.0], dtype="<f4").tobytes())],
        )
        bundle = load_bundle(root)
        self.assertEqual(list(bundle.tensors), ["a", "b"])
        self.assertEqual(bundle.metadata["n_shards"], 2)
        np.testing.assert_allclose(bundle.tensors["b"], [3.0, 4.0])

    def test_index_summary(self) -> None:
        path = self.root / "tiny.gguf"
        write_gguf(path, [("w", (32,), 8, q8_block(np.zeros(32, dtype=np.int8)))])
        index = open_gguf(path)
        summary = index.summary()
        self.assertEqual(summary["gguf_version"], 3)
        self.assertEqual(summary["n_tensors"], 1)
        self.assertIn("Q8_0", summary["quant_breakdown"])
        info = index.tensors["w"]
        self.assertEqual(info.n_elements, 32)
        self.assertEqual(info.np_shape, (32,))
        weights, meta = index.decode_tensor("w")
        self.assertEqual(weights.shape, (32,))
        self.assertEqual(meta["ggml_type"], "Q8_0")

    def test_gguf_save_roundtrip_via_npz(self) -> None:
        path = self.root / "tiny.gguf"
        write_gguf(path, [("w", (2,), 0, np.array([1.0, 2.0], dtype="<f4").tobytes())])
        bundle = load_bundle(path)
        npz = self.root / "copy.npz"
        save_bundle(bundle, npz)
        again = load_bundle(npz)
        np.testing.assert_allclose(again.tensors["w"], bundle.tensors["w"])

    def test_not_a_gguf(self) -> None:
        path = self.root / "bad.gguf"
        path.write_bytes(b"NOPE" + b"\x00" * 20)
        with self.assertRaises(WspError):
            load_bundle(path)


class NumpySafetensorsTests(unittest.TestCase):
    def test_bf16_without_torch(self) -> None:
        values = np.array([[1.5, -2.25], [0.0, 3.5]], dtype=np.float32)
        raw = (values.view(np.uint32) >> 16).astype(np.uint16).tobytes()
        header = {
            "w": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, len(raw)]},
            "__metadata__": {"note": "bf16"},
        }
        encoded = json.dumps(header).encode()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bf16.safetensors"
            path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + raw)
            bundle = load_bundle(path)
            np.testing.assert_allclose(bundle.tensors["w"], values)
            self.assertEqual(bundle.metadata["note"], "bf16")

    def test_unsupported_safetensors_dtype(self) -> None:
        header = {"w": {"dtype": "F8_E4M3", "shape": [1], "data_offsets": [0, 1]}}
        encoded = json.dumps(header).encode()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "fp8.safetensors"
            path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"\x00")
            with self.assertRaises(WspError):
                load_bundle(path)


if __name__ == "__main__":
    unittest.main()
