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

CARTELLA = Path(os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama" / "models")


def pezzi(nome: str) -> list[dict]:
    """'qwen3:0.6b' -> the pieces listed in the manifest, empty list if the model is missing."""
    base, _, tag = nome.rpartition(":")
    if not base or "/" in tag:
        base, tag = nome, "latest"
    parti = base.split("/")
    if ".." in parti or tag == "..":
        return []
    if len(parti) == 1:
        parti = ["registry.ollama.ai", "library", *parti]
    elif len(parti) == 2:
        parti = ["registry.ollama.ai", *parti]
    try:
        return json.loads(CARTELLA.joinpath("manifests", *parti, tag).read_text()).get("layers", [])
    except (OSError, ValueError):
        return []


def file_di(pezzo: dict) -> Path:
    return CARTELLA / "blobs" / pezzo["digest"].replace(":", "-")


def trova_gguf(nome: str) -> Path | None:
    """'qwen3:0.6b' -> path of the GGUF file, None if the model is not in that format."""
    p = next((file_di(x) for x in pezzi(nome) if x.get("mediaType") == "application/vnd.ollama.image.model"), None)
    return p if p and p.exists() else None


# type code -> struct format, for the GGUF metadata
_SCALARI = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


class GGUF:
    def __init__(self, percorso, solo_meta: bool = False):
        with open(percorso, "rb") as f:
            self.mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        if self.mm[:4] != b"GGUF":
            raise ValueError(tx("Il file non e' un GGUF", "The file is not a GGUF"))
        self._p = 4
        versione = self._num("I")
        if versione < 2:
            raise ValueError(tx(f"GGUF versione {versione} non supportata", f"GGUF version {versione} not supported"))
        n_tensori, n_meta = self._num("Q"), self._num("Q")
        self.meta = {}
        for _ in range(n_meta):
            chiave = self._str()
            self.meta[chiave] = self._valore(self._num("I"))
            if solo_meta and chiave.startswith("tokenizer."):
                break  # the vocabulary is long: the model card alone does not need it
        self.tensori = {}
        if solo_meta:
            return
        for _ in range(n_tensori):
            nome = self._str()
            dims = [self._num("Q") for _ in range(self._num("I"))]
            tipo, offset = self._num("I"), self._num("Q")
            self.tensori[nome] = (tuple(reversed(dims)), tipo, offset)
        a = self.meta.get("general.alignment", 32)
        self._dati = (self._p + a - 1) // a * a

    def _num(self, f):
        v = struct.unpack_from("<" + f, self.mm, self._p)[0]
        self._p += struct.calcsize("<" + f)
        return v

    def _str(self):
        n = self._num("Q")
        s = self.mm[self._p:self._p + n]
        self._p += n
        return s.decode("utf-8", "replace")

    def _valore(self, t):
        if t == 8:
            return self._str()
        if t == 9:
            sotto, n = self._num("I"), self._num("Q")
            if sotto in (8, 9):
                return [self._valore(sotto) for _ in range(n)]
            f = f"<{n}{_SCALARI[sotto]}"
            v = list(struct.unpack_from(f, self.mm, self._p))
            self._p += struct.calcsize(f)
            return v
        return self._num(_SCALARI[t])

    def tensore(self, nome: str) -> np.ndarray:
        """Reads a tensor and converts it back to float32.

        Weights on disk are usually quantized (Q8_0, Q4_K_M...): a few bits per number
        and a scaling factor for each small block. Dequantizing = multiplying by the scale again.
        """
        from gguf import GGMLQuantizationType as T
        from gguf import quants

        forma, tipo, offset = self.tensori[nome]
        inizio = self._dati + offset
        n = int(np.prod(forma))
        if tipo == 0:
            return np.frombuffer(self.mm, "<f4", n, inizio).reshape(forma).copy()
        if tipo == 1:
            return np.frombuffer(self.mm, "<f2", n, inizio).reshape(forma).astype(np.float32)
        qt = T(tipo)
        forma_b = quants.quant_shape_to_byte_shape(forma, qt)
        grezzo = np.frombuffer(self.mm, np.uint8, int(np.prod(forma_b)), inizio).reshape(forma_b)
        return quants.dequantize(grezzo, qt).astype(np.float32, copy=False).reshape(forma)

    def quantizzazione(self) -> str:
        from gguf import GGMLQuantizationType as T
        grande = max(self.tensori.values(), key=lambda t: int(np.prod(t[0])))
        try:
            return T(grande[1]).name
        except ValueError:
            return tx(f"tipo {grande[1]}", f"type {grande[1]}")
