"""Dal testo ai numeri (token) e ritorno, col vocabolario contenuto nel GGUF.

Due famiglie:
  "gpt2"   BPE a livello di byte (Qwen, Llama 3): si parte dai byte e si fondono le coppie
           nell'ordine imparato in addestramento (lista merges)
  "llama"  SentencePiece (Gemma, Llama 2): si parte dai caratteri e si fonde ogni volta la
           coppia col punteggio piu' alto
"""
from __future__ import annotations

import heapq

import regex

_CONTR = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
_MODERNO = (_CONTR + r"|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}%s| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
_GPT2 = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}%s| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
DIVISORI = {
    "qwen2": _MODERNO % "",
    "llama-bpe": _MODERNO % "{1,3}",
    "llama3": _MODERNO % "{1,3}",
    "smollm": _GPT2 % "",
    "refact": r"\p{N}|'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?[^\s\p{L}\p{N}]+|\s+(?=\p{N})|\s+(?!\S)|\s+",  # una cifra per volta, senza spazio
    "gpt-2": _GPT2 % "+",
}


def _byte_unicode():
    """GPT-2 scrive ogni byte come un carattere visibile: lo spazio diventa 'Ġ', ecc."""
    ok = [*range(33, 127), *range(161, 173), *range(174, 256)]
    mappa = {b: chr(b) for b in ok}
    n = 0
    for b in range(256):
        if b not in mappa:
            mappa[b] = chr(256 + n)
            n += 1
    return mappa


B2U = _byte_unicode()
U2B = {u: b for b, u in B2U.items()}


def fondi(simboli: list[str], costo) -> list[str]:
    """Fonde coppie vicine finche' si puo'. costo(a, b) -> priorita' (minore = prima) o None."""
    s = list(simboli)
    n = len(s)
    succ, prec = list(range(1, n + 1)), list(range(-1, n - 1))
    coda = []

    def prova(i):
        j = succ[i]
        if j < n and (c := costo(s[i], s[j])) is not None:
            heapq.heappush(coda, (c, i, s[i], s[j]))

    for i in range(n):
        prova(i)
    while coda:
        _, i, a, b = heapq.heappop(coda)
        j = succ[i] if s[i] is not None else n
        if s[i] != a or j >= n or s[j] != b:
            continue  # voce superata da una fusione precedente
        s[i], s[j] = a + b, None
        succ[i] = succ[j]
        if succ[j] < n:
            prec[succ[j]] = i
        if prec[i] >= 0:
            prova(prec[i])
        prova(i)
    return [x for x in s if x is not None]


class Tokenizzatore:
    def __init__(self, meta: dict):
        self.tokens = meta["tokenizer.ggml.tokens"]
        self.tipo = meta.get("tokenizer.ggml.model", "gpt2")
        self.pre = meta.get("tokenizer.ggml.pre", "gpt-2")
        self.id = {t: i for i, t in enumerate(self.tokens)}
        tipi = meta.get("tokenizer.ggml.token_type") or [1] * len(self.tokens)
        self.speciali = {t for t, k in zip(self.tokens, tipi) if k in (3, 4) and t}
        self._re_spec = (regex.compile("(" + "|".join(
            regex.escape(t) for t in sorted(self.speciali, key=len, reverse=True)) + ")")
            if self.speciali else None)
        self.avviso = None
        if self.tipo == "gpt2":
            if self.pre not in DIVISORI:
                self.avviso = f"Pre-tokenizzatore '{self.pre}' non noto: la divisione in token puo' differire da Ollama."
            self._re = regex.compile(DIVISORI.get(self.pre, DIVISORI["qwen2"]))
            self.rango = {tuple(m.split(" ", 1)): i for i, m in enumerate(meta["tokenizer.ggml.merges"])}
        elif self.tipo == "llama":
            self.punti = meta["tokenizer.ggml.scores"]
            self.spazio_iniziale = meta.get("tokenizer.ggml.add_space_prefix", True)
        else:
            raise ValueError(f"Tokenizzatore '{self.tipo}' non supportato")
        self._cache = {}
        self.bos = meta.get("tokenizer.ggml.bos_token_id")
        self.usa_bos = meta.get("tokenizer.ggml.add_bos_token",
                                self.tipo == "llama" or self.pre in ("llama-bpe", "llama3"))
        fine = {"<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>", "<|eom_id|>",
                "<end_of_turn>", "<eos>", "</s>"}
        self.stop = {self.id[t] for t in fine if t in self.id}
        self.stop.add(meta.get("tokenizer.ggml.eos_token_id", -1))
        self.byte = [self._byte(i, k) for i, k in enumerate(tipi)]

    def _byte(self, i, tipo) -> bytes:
        t = self.tokens[i]
        if t in self.speciali:
            return t.encode()
        if self.tipo == "gpt2":
            try:
                return bytes(U2B[c] for c in t)
            except KeyError:
                return t.encode()
        if tipo == 6 or (len(t) == 6 and t.startswith("<0x")):
            return bytes([int(t[3:5], 16)])
        return t.replace("▁", " ").encode()

    def codifica(self, testo: str, speciali: bool = False) -> list[int]:
        """speciali=True riconosce i marcatori come <|im_start|>; col testo dell'utente resta False."""
        if speciali and self._re_spec:
            ids = []
            for pezzo in self._re_spec.split(testo):
                if pezzo in self.speciali:
                    ids.append(self.id[pezzo])
                elif pezzo:
                    ids += self._testo(pezzo)
            return ids
        return self._testo(testo) if testo else []

    def _testo(self, testo):
        if self.tipo == "llama":
            if self.spazio_iniziale:
                testo = " " + testo
            simboli = fondi(list(testo.replace(" ", "▁")), self._costo_spm)
            ids = []
            for s in simboli:
                if s in self.id:
                    ids.append(self.id[s])
                else:
                    ids += [self.id[f"<0x{b:02X}>"] for b in s.encode() if f"<0x{b:02X}>" in self.id]
            return ids
        ids = []
        for parola in self._re.findall(testo):
            if parola not in self._cache:
                simboli = fondi([B2U[b] for b in parola.encode()], lambda a, b: self.rango.get((a, b)))
                self._cache[parola] = [self.id[s] for s in simboli if s in self.id]
            ids += self._cache[parola]
        return ids

    def _costo_spm(self, a, b):
        i = self.id.get(a + b)
        return None if i is None else -self.punti[i]

    def decodifica(self, ids) -> str:
        return b"".join(self.byte[i] for i in ids).decode("utf-8", "replace")

    # --- formato della chat -------------------------------------------------

    def chat(self, domanda: str, ragiona: bool) -> list[int]:
        """Avvolge la domanda nei marcatori che il modello ha visto in addestramento."""
        sp, tx = lambda s: self.codifica(s, True), self.codifica
        if "<|im_start|>" in self.id:
            ids = sp("<|im_start|>user\n") + tx(domanda) + sp("<|im_end|>\n<|im_start|>assistant\n")
            if "<think>" in self.id and not ragiona:
                ids += sp("<think>\n\n</think>\n\n")  # ragionamento gia' chiuso: risposta diretta
            return ids
        if "<|start_header_id|>" in self.id:
            # da Llama 3.1 (riconoscibile da <|eom_id|>) la chat si apre con questa intestazione di sistema
            sistema = ("<|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\n\n<|eot_id|>"
                       if "<|eom_id|>" in self.id else "")
            return (sp(f"<|begin_of_text|>{sistema}<|start_header_id|>user<|end_header_id|>\n\n") + tx(domanda)
                    + sp("<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"))
        if "<start_of_turn>" in self.id:
            return (sp("<bos><start_of_turn>user\n") + tx(domanda)
                    + sp("<end_of_turn>\n<start_of_turn>model\n"))
        if "<|start_of_role|>" in self.id:  # Granite 3: spazi e a capo come nel modello pubblicato su Ollama
            return (sp("<|start_of_role|>system<|end_of_role|>\nKnowledge Cutoff Date: April 2024.\nYou are Granite, developed by IBM. You are a helpful AI assistant.<|end_of_text|>\n"
                       "<|start_of_role|>user<|end_of_role|>") + tx(domanda)
                    + sp("<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>"))
        if "[INST]" in self.id:
            return sp("<s>[INST]") + tx(domanda) + sp("[/INST]")
        return self.libero(domanda + "\n")

    def libero(self, testo: str) -> list[int]:
        ids = self.codifica(testo, True)
        if self.usa_bos and self.bos is not None and ids[:1] != [self.bos]:
            ids = [self.bos] + ids
        return ids
