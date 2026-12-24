"""From text to numbers (tokens) and back, with the vocabulary stored in the GGUF.

Two families:
  "gpt2"   byte-level BPE (Qwen, Llama 3): starts from the bytes and merges pairs
           in the order learned during training (merges list)
  "llama"  SentencePiece (Gemma, Llama 2): starts from the characters and each time merges
           the pair with the highest score
"""
from __future__ import annotations

import heapq

import regex

from . import tx

_CONTRACTIONS = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
_MODERN = (_CONTRACTIONS + r"|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}%s| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
_GPT2 = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}%s| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
SPLITTERS = {
    "qwen2": _MODERN % "",
    "llama-bpe": _MODERN % "{1,3}",
    "llama3": _MODERN % "{1,3}",
    "smollm": _GPT2 % "",
    "refact": r"\p{N}|'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?[^\s\p{L}\p{N}]+|\s+(?=\p{N})|\s+(?!\S)|\s+",  # one digit at a time, without the space
    "gpt-2": _GPT2 % "+",
}


def _byte_unicode():
    """GPT-2 writes every byte as a visible character: the space becomes 'Ġ', etc."""
    ok = [*range(33, 127), *range(161, 173), *range(174, 256)]
    mapping = {b: chr(b) for b in ok}
    n = 0
    for b in range(256):
        if b not in mapping:
            mapping[b] = chr(256 + n)
            n += 1
    return mapping


B2U = _byte_unicode()
U2B = {u: b for b, u in B2U.items()}


def merge(symbols: list[str], cost) -> list[str]:
    """Merges neighboring pairs as long as possible. cost(a, b) -> priority (lower = sooner) or None."""
    s = list(symbols)
    n = len(s)
    succ, prev = list(range(1, n + 1)), list(range(-1, n - 1))
    pending = []

    def try_merge(i):
        j = succ[i]
        if j < n and (c := cost(s[i], s[j])) is not None:
            heapq.heappush(pending, (c, i, s[i], s[j]))

    for i in range(n):
        try_merge(i)
    while pending:
        _, i, a, b = heapq.heappop(pending)
        j = succ[i] if s[i] is not None else n
        if s[i] != a or j >= n or s[j] != b:
            continue  # entry outdated by an earlier merge
        s[i], s[j] = a + b, None
        succ[i] = succ[j]
        if succ[j] < n:
            prev[succ[j]] = i
        if prev[i] >= 0:
            try_merge(prev[i])
        try_merge(i)
    return [x for x in s if x is not None]


class Tokenizer:
    def __init__(self, meta: dict):
        self.tokens = meta["tokenizer.ggml.tokens"]
        self.kind = meta.get("tokenizer.ggml.model", "gpt2")
        self.pre = meta.get("tokenizer.ggml.pre", "gpt-2")
        self.id = {t: i for i, t in enumerate(self.tokens)}
        kinds = meta.get("tokenizer.ggml.token_type") or [1] * len(self.tokens)
        self.special = {t for t, k in zip(self.tokens, kinds) if k in (3, 4) and t}
        self._re_spec = (regex.compile("(" + "|".join(
            regex.escape(t) for t in sorted(self.special, key=len, reverse=True)) + ")")
            if self.special else None)
        self.warning = None
        if self.kind == "gpt2":
            if self.pre not in SPLITTERS:
                self.warning = (f"Pre-tokenizzatore '{self.pre}' non noto: la divisione in token puo' differire da Ollama.",
                                f"Unknown pre-tokenizer '{self.pre}': the split into tokens may differ from Ollama.")
            self._re = regex.compile(SPLITTERS.get(self.pre, SPLITTERS["qwen2"]))
            self.rank = {tuple(m.split(" ", 1)): i for i, m in enumerate(meta["tokenizer.ggml.merges"])}
        elif self.kind == "llama":
            self.scores = meta["tokenizer.ggml.scores"]
            self.leading_space = meta.get("tokenizer.ggml.add_space_prefix", True)
        else:
            raise ValueError(tx(f"Tokenizzatore '{self.kind}' non supportato", f"Tokenizer '{self.kind}' not supported"))
        self._cache = {}
        self.bos = meta.get("tokenizer.ggml.bos_token_id")
        self.use_bos = meta.get("tokenizer.ggml.add_bos_token",
                                self.kind == "llama" or self.pre in ("llama-bpe", "llama3"))
        ending = {"<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>", "<|eom_id|>",
                  "<end_of_turn>", "<eos>", "</s>"}
        self.stop = {self.id[t] for t in ending if t in self.id}
        self.stop.add(meta.get("tokenizer.ggml.eos_token_id", -1))
        self.byte = [self._byte(i, k) for i, k in enumerate(kinds)]

    def _byte(self, i, kind) -> bytes:
        t = self.tokens[i]
        if t in self.special:
            return t.encode()
        if self.kind == "gpt2":
            try:
                return bytes(U2B[c] for c in t)
            except KeyError:
                return t.encode()
        if kind == 6 or (len(t) == 6 and t.startswith("<0x")):
            return bytes([int(t[3:5], 16)])
        return t.replace("▁", " ").encode()

    def encode(self, text: str, special: bool = False) -> list[int]:
        """special=True recognizes markers such as <|im_start|>; it stays False for the user's text."""
        if special and self._re_spec:
            ids = []
            for piece in self._re_spec.split(text):
                if piece in self.special:
                    ids.append(self.id[piece])
                elif piece:
                    ids += self._encode_text(piece)
            return ids
        return self._encode_text(text) if text else []

    def _encode_text(self, text):
        if self.kind == "llama":
            if self.leading_space:
                text = " " + text
            symbols = merge(list(text.replace(" ", "▁")), self._spm_cost)
            ids = []
            for s in symbols:
                if s in self.id:
                    ids.append(self.id[s])
                else:
                    ids += [self.id[f"<0x{b:02X}>"] for b in s.encode() if f"<0x{b:02X}>" in self.id]
            return ids
        ids = []
        for word in self._re.findall(text):
            if word not in self._cache:
                symbols = merge([B2U[b] for b in word.encode()], lambda a, b: self.rank.get((a, b)))
                self._cache[word] = [self.id[s] for s in symbols if s in self.id]
            ids += self._cache[word]
        return ids

    def _spm_cost(self, a, b):
        i = self.id.get(a + b)
        return None if i is None else -self.scores[i]

    def decode(self, ids) -> str:
        return b"".join(self.byte[i] for i in ids).decode("utf-8", "replace")

    # --- chat format --------------------------------------------------------

    def chat(self, question: str, think: bool) -> list[int]:
        """Wraps the question in the markers the model saw during training."""
        sp, enc = lambda s: self.encode(s, True), self.encode
        if "<|im_start|>" in self.id:
            ids = sp("<|im_start|>user\n") + enc(question) + sp("<|im_end|>\n<|im_start|>assistant\n")
            if "<think>" in self.id and not think:
                ids += sp("<think>\n\n</think>\n\n")  # reasoning already closed: direct answer
            return ids
        if "<|start_header_id|>" in self.id:
            # from Llama 3.1 on (recognizable by <|eom_id|>) the chat opens with this system header
            system = ("<|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\n\n<|eot_id|>"
                      if "<|eom_id|>" in self.id else "")
            return (sp(f"<|begin_of_text|>{system}<|start_header_id|>user<|end_header_id|>\n\n") + enc(question)
                    + sp("<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"))
        if "<start_of_turn>" in self.id:
            return (sp("<bos><start_of_turn>user\n") + enc(question)
                    + sp("<end_of_turn>\n<start_of_turn>model\n"))
        if "<|start_of_role|>" in self.id:  # Granite 3: spaces and newlines as in the model published on Ollama
            return (sp("<|start_of_role|>system<|end_of_role|>\nKnowledge Cutoff Date: April 2024.\nYou are Granite, developed by IBM. You are a helpful AI assistant.<|end_of_text|>\n"
                       "<|start_of_role|>user<|end_of_role|>") + enc(question)
                    + sp("<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>"))
        if "[INST]" in self.id:
            return sp("<s>[INST]") + enc(question) + sp("[/INST]")
        return self.free(question + "\n")

    def free(self, text: str) -> list[int]:
        ids = self.encode(text, True)
        if self.use_bos and self.bos is not None and ids[:1] != [self.bos]:
            ids = [self.bos] + ids
        return ids
