"""Finds and reads the weights of the models Ollama has already downloaded.

Ollama keeps the models in ~/.ollama/models:
  manifests/<registry>/<namespace>/<name>/<tag>   JSON listing the pieces
  blobs/sha256-...                                the pieces; the big one is a GGUF file

A GGUF is: header, metadata (key -> value), tensor list, data.
Here it is only read (read-only mmap), never modified.
"""
from __future__ import annotations

import json
import mmap
import os
import struct
from pathlib import Path

import numpy as np

from . import tx

MODELS_DIR = Path(os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama" / "models")


def pieces(name: str) -> list[dict]:
    """'qwen3:0.6b' -> the pieces listed in the manifest, empty list if the model is missing."""
    base, _, tag = name.rpartition(":")
    if not base or "/" in tag:
        base, tag = name, "latest"
    parts = base.split("/")
    if ".." in parts or tag == "..":
        return []
    if len(parts) == 1:
        parts = ["registry.ollama.ai", "library", *parts]
    elif len(parts) == 2:
        parts = ["registry.ollama.ai", *parts]
    try:
        return json.loads(MODELS_DIR.joinpath("manifests", *parts, tag).read_text("utf-8")).get("layers", [])
    except (OSError, ValueError):
        return []


def file_of(piece: dict) -> Path:
    return MODELS_DIR / "blobs" / piece["digest"].replace(":", "-")


def find_gguf(name: str) -> Path | None:
    """'qwen3:0.6b' -> path of the GGUF file, None if the model is not in that format."""
    p = next((file_of(x) for x in pieces(name) if x.get("mediaType") == "application/vnd.ollama.image.model"), None)
    return p if p and p.exists() else None


# type code -> struct format, for the GGUF metadata
_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


class GGUF:
    def __init__(self, path, meta_only: bool = False):
        with open(path, "rb") as f:
            self.mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        if self.mm[:4] != b"GGUF":
            raise ValueError(tx("Il file non e' un GGUF", "The file is not a GGUF"))
        self._p = 4
        version = self._num("I")
        if version < 2:
            raise ValueError(tx(f"GGUF versione {version} non supportata", f"GGUF version {version} not supported"))
        n_tensori, n_meta = self._num("Q"), self._num("Q")
        self.meta = {}
        for _ in range(n_meta):
            key = self._str()
            self.meta[key] = self._value(self._num("I"))
            if meta_only and key.startswith("tokenizer."):
                break  # the vocabulary is long: the model card alone does not need it
        self.tensors = {}
        if meta_only:
            return
        for _ in range(n_tensori):
            name = self._str()
            dims = [self._num("Q") for _ in range(self._num("I"))]
            kind, offset = self._num("I"), self._num("Q")
            self.tensors[name] = (tuple(reversed(dims)), kind, offset)
        a = self.meta.get("general.alignment", 32)
        self._data = (self._p + a - 1) // a * a

    def _num(self, f):
        v = struct.unpack_from("<" + f, self.mm, self._p)[0]
        self._p += struct.calcsize("<" + f)
        return v

    def _str(self):
        n = self._num("Q")
        s = self.mm[self._p:self._p + n]
        self._p += n
        return s.decode("utf-8", "replace")

    def _value(self, t):
        if t == 8:
            return self._str()
        if t == 9:
            inner, n = self._num("I"), self._num("Q")
            if inner in (8, 9):
                return [self._value(inner) for _ in range(n)]
            f = f"<{n}{_SCALARS[inner]}"
            v = list(struct.unpack_from(f, self.mm, self._p))
            self._p += struct.calcsize(f)
            return v
        return self._num(_SCALARS[t])

    def tensor(self, name: str) -> np.ndarray:
        """Reads a tensor and converts it back to float32.

        Weights on disk are usually quantized (Q8_0, Q4_K_M...): a few bits per number
        and a scaling factor for each small block. Dequantizing = multiplying by the scale again.
        """
        from gguf import GGMLQuantizationType as T
        from gguf import quants

        shape, kind, offset = self.tensors[name]
        start = self._data + offset
        n = int(np.prod(shape))
        if kind == 0:
            return np.frombuffer(self.mm, "<f4", n, start).reshape(shape).copy()
        if kind == 1:
            return np.frombuffer(self.mm, "<f2", n, start).reshape(shape).astype(np.float32)
        qt = T(kind)
        byte_shape = quants.quant_shape_to_byte_shape(shape, qt)
        raw = np.frombuffer(self.mm, np.uint8, int(np.prod(byte_shape)), start).reshape(byte_shape)
        return quants.dequantize(raw, qt).astype(np.float32, copy=False).reshape(shape)

    def quantization(self) -> str:
        from gguf import GGMLQuantizationType as T
        largest = max(self.tensors.values(), key=lambda t: int(np.prod(t[0])))
        try:
            return T(largest[1]).name
        except ValueError:
            return tx(f"tipo {largest[1]}", f"type {largest[1]}")
