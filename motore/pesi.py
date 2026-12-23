"""Trova e legge i pesi dei modelli che Ollama ha gia' scaricato.

Ollama tiene i modelli in ~/.ollama/models:
  manifests/<registro>/<spazio>/<nome>/<tag>   JSON con l'elenco dei pezzi
  blobs/sha256-...                             i pezzi; quello grande e' un file GGUF

Un GGUF e': intestazione, metadati (chiave -> valore), elenco dei tensori, dati.
Qui viene solo letto (mmap in sola lettura), mai modificato.
"""
from __future__ import annotations

import json
import mmap
import os
import struct
from pathlib import Path

import numpy as np

CARTELLA = Path(os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama" / "models")


def pezzi(nome: str) -> list[dict]:
    """'qwen3:0.6b' -> i pezzi elencati nel manifesto, lista vuota se il modello non c'e'."""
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
    """'qwen3:0.6b' -> percorso del file GGUF, None se il modello non e' in quel formato."""
    p = next((file_di(x) for x in pezzi(nome) if x.get("mediaType") == "application/vnd.ollama.image.model"), None)
    return p if p and p.exists() else None


# codice del tipo -> formato struct, per i metadati GGUF
_SCALARI = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


class GGUF:
    def __init__(self, percorso, solo_meta: bool = False):
        with open(percorso, "rb") as f:
            self.mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        if self.mm[:4] != b"GGUF":
            raise ValueError("Il file non e' un GGUF")
        self._p = 4
        versione = self._num("I")
        if versione < 2:
            raise ValueError(f"GGUF versione {versione} non supportata")
        n_tensori, n_meta = self._num("Q"), self._num("Q")
        self.meta = {}
        for _ in range(n_meta):
            chiave = self._str()
            self.meta[chiave] = self._valore(self._num("I"))
            if solo_meta and chiave.startswith("tokenizer."):
                break  # il vocabolario e' lungo: per la sola scheda del modello non serve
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
        """Legge un tensore e lo riporta in float32.

        I pesi su disco sono di solito quantizzati (Q8_0, Q4_K_M...): pochi bit per numero
        e un fattore di scala per ogni blocchetto. Dequantizzare = rimoltiplicare per la scala.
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
            return f"tipo {grande[1]}"
