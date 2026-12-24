"""A transformer written to be read: just NumPy, no black boxes.

T = tokens in the context, d = model width, H = number of heads, hd = width of one head.
Architectures: llama (Llama, Mistral, SmolLM), qwen2, qwen3, gemma3, granitemoe (Granite MoE).
"""
from __future__ import annotations

import os
import re

import numpy as np

from . import tx
from .weights import GGUF

SUPPORTATE = ("llama", "qwen2", "qwen3", "gemma3", "granitemoe")
# On Apple Silicon the BLAS reports false "divide by zero" warnings in matrix products.
np.seterr(all="ignore")


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def silu(x):
    return x / (1 + np.exp(-x))


def gelu(x):
    return 0.5 * x * (1 + np.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))


def compatibile(meta: dict) -> str | None:
    """None if the engine can open the model, otherwise the reason."""
    a = meta.get("general.architecture", "?")
    if a not in SUPPORTATE:
        return tx(f"architettura '{a}' non supportata dal motore a raggi X", f"architecture '{a}' not supported by the X-ray engine")
    if meta.get(f"{a}.expert_count") and a != "granitemoe":
        return tx("modello a esperti (MoE), non supportato dal motore a raggi X", "mixture-of-experts (MoE) model, not supported by the X-ray engine")
    if (r := meta.get(f"{a}.rope.scaling.type", "none")) not in ("none", "linear"):
        return tx(f"posizioni di tipo '{r}', non supportate dal motore a raggi X", f"'{r}' positions, not supported by the X-ray engine")
    return None


NOTI = re.compile(r"^(v|mm)\.|^(token_embd|output|output_norm|rope_freqs)\.|^blk\.\d+\.(attn_(norm|q|k|v|output|q_norm|k_norm)"
                  r"|ffn_(norm|gate|up|down|gate_inp|(gate|up|down)_exps)|post_attention_norm|post_ffw_norm|ffn_post_norm)\.(weight|bias)$")


class Modello:
    def __init__(self, g: GGUF):
        if motivo := compatibile(g.meta):
            raise ValueError(motivo)
        # a part silently ignored would give wrong results that look right
        if strani := sorted({re.sub(r"\d+", "N", n) for n in g.tensori if not NOTI.search(n)}):
            raise ValueError(tx("Il motore a raggi X non conosce questi pezzi del modello: ", "The X-ray engine does not know these parts of the model: ") + ", ".join(strani[:5]))
        self.g = g
        a = self.arch = g.meta["general.architecture"]
        m = lambda k, base=None: g.meta.get(f"{a}.{k}", base)
        self.L = m("block_count")
        self.d = m("embedding_length")
        self.H = m("attention.head_count")
        self.Hkv = m("attention.head_count_kv") or self.H
        self.hd = m("attention.key_length") or (256 if a == "gemma3" else self.d // self.H)
        self.eps = m("attention.layer_norm_rms_epsilon", 1e-6)
        self.ctx = m("context_length", 0)
        self.gemma = a == "gemma3"
        # float() matters: an np.float64 scalar would turn all the computation into double precision
        self.scala = float(1 / np.sqrt(self.d // self.H if self.gemma and self.L == 62 else self.hd))
        # Granite's fixed factors; they are 1 in the other models
        self.scala = m("attention.scale") or self.scala
        self.scala_emb = m("embedding_scale") or (float(np.sqrt(self.d)) if self.gemma else 1.0)
        self.scala_res, self.scala_logit = m("residual_scale") or 1.0, m("logit_scale") or 1.0
        self.esperti, self.attivi = m("expert_count") or 0, m("expert_used_count") or 0
        self.base = m("rope.freq_base") or m("rope.global.freq_base") or (1e6 if self.gemma else 1e4)
        self.base_locale = m("rope.local.freq_base") or m("rope.freq_base_swa") or 1e4
        self.finestra = m("attention.sliding_window") if self.gemma else None
        self.rope_div = m("rope.scaling.factor") if m("rope.scaling.type", "linear") == "linear" else None
        if self.gemma and self.rope_div is None and self.L >= 34:
            self.rope_div = 8.0
        self._w = {}
        self.tieni = os.environ.get("LLM_ANATOMY_CACHE", "1") != "0"
        self.V, _ = g.tensori["token_embd.weight"][0]
        self.legato = "output.weight" not in g.tensori  # same matrix at input and output
        self.d_ff = g.tensori["blk.0.ffn_gate_exps.weight" if self.esperti else "blk.0.ffn_gate.weight"][0][-2]
        self.n_par = sum(int(np.prod(t[0])) for n, t in g.tensori.items() if not n.startswith(("v.", "mm.")))

    def parti(self):
        """How many parameters each part of the architecture has."""
        p = dict.fromkeys(("embedding", "attention", "mlp", "norm", "uscita"), 0)
        for n, t in self.g.tensori.items():
            k = ("norm" if "norm" in n else "embedding" if n.startswith("token_embd") else "uscita" if n.startswith("output.")
                 else "attention" if ".attn_" in n else "mlp" if ".ffn_" in n else None)
            if k and not n.startswith(("v.", "mm.")):
                p[k] += int(np.prod(t[0]))
        return p

    # --- weights ------------------------------------------------------------

    def w(self, nome):
        """A float32 tensor, dequantized the first time and then kept in RAM."""
        if nome in self._w:
            return self._w[nome]
        t = self.g.tensore(nome)
        if self.tieni or not nome.startswith("blk."):
            self._w[nome] = t
        return t

    def ha(self, nome):
        return nome in self.g.tensori

    def primo(self, *nomi):
        return next((n for n in nomi if self.ha(n)), None)

    @property
    def U(self):
        """Unembedding: one row for each vocabulary token."""
        return self.w("token_embd.weight" if self.legato else "output.weight")

    # --- parts --------------------------------------------------------------

    def norma(self, x, nome):
        """RMSNorm: brings every vector back to a standard length, then scales each dimension."""
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + self.eps) * self.w(nome)

    def globale(self, l):
        """Gemma alternates 5 short-window layers with 1 that sees the whole context."""
        return not self.gemma or (l + 1) % 6 == 0

    def rope(self, x, pos, l):
        """Encodes the position by rotating pairs of dimensions of x [H, T, hd].

        Each pair turns at a different speed. The product q.k of two rotated vectors
        depends on the distance between the two tokens, not on their absolute position.
        """
        meta = self.hd // 2
        base = self.base if self.globale(l) else self.base_locale
        freq = base ** (-np.arange(meta, dtype=np.float64) / meta)
        if self.ha("rope_freqs.weight"):
            freq = freq / self.w("rope_freqs.weight")
        elif self.rope_div and self.globale(l):
            freq = freq / self.rope_div
        ang = np.outer(pos, freq)
        c, s = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
        if self.arch in ("llama", "granitemoe"):  # adjacent pairs: (0,1), (2,3)...
            a, b = x[..., 0::2], x[..., 1::2]
            return np.stack([a * c - b * s, a * s + b * c], -1).reshape(x.shape)
        a, b = x[..., :meta], x[..., meta:]  # distant pairs: (0, hd/2), (1, hd/2+1)...
        return np.concatenate([a * c - b * s, a * s + b * c], -1)

    def _lin(self, x, nome):
        y = x @ self.w(nome + ".weight").T
        return y + self.w(nome + ".bias") if self.ha(nome + ".bias") else y

    def smista(self, h, b):
        """Router and experts (MoE): each token goes only through the few MLPs chosen for it.

        h [T, d] -> output [T, d], quote [T, experts] (0 = not chosen), neuroni {expert: (tokens, activations)}.
        """
        punti = h @ self.w(b + "ffn_gate_inp.weight").T                     # one score per expert
        scelti = np.argsort(-punti, -1, kind="stable")[:, :self.attivi]     # the best ones, token by token
        quote = np.zeros_like(punti)
        np.put_along_axis(quote, scelti, softmax(np.take_along_axis(punti, scelti, -1)), -1)  # they sum to 1
        gate, up, down = (self.w(f"{b}ffn_{n}_exps.weight") for n in ("gate", "up", "down"))
        fuori, neuroni = np.zeros_like(h), {}
        for e in np.flatnonzero(quote.any(0)):
            t = np.flatnonzero(quote[:, e])                                 # the tokens sent to this expert
            a = silu(h[t] @ gate[e].T) * (h[t] @ up[e].T)
            fuori[t] += quote[t, e, None] * (a @ down[e].T)
            neuroni[int(e)] = (t, a)
        return fuori, quote, neuroni

    # --- one layer ----------------------------------------------------------

    def layer(self, l, x, kv=None, spenti=frozenset(), traccia=None):
        """x [T, d] goes in, x [T, d] comes out. kv = [K, V] of the tokens already seen (cache)."""
        b, T = f"blk.{l}.", len(x)
        teste = lambda y, n: y.reshape(T, n, self.hd).transpose(1, 0, 2)  # -> [head, T, hd]

        # 1. ATTENTION: tokens exchange information
        h = self.norma(x, b + "attn_norm.weight")
        q = teste(self._lin(h, b + "attn_q"), self.H)    # what I look for
        k = teste(self._lin(h, b + "attn_k"), self.Hkv)  # the label I offer
        v = teste(self._lin(h, b + "attn_v"), self.Hkv)  # what I deliver if chosen
        if self.ha(b + "attn_q_norm.weight"):
            q, k = self.norma(q, b + "attn_q_norm.weight"), self.norma(k, b + "attn_k_norm.weight")

        prima = kv[0].shape[1] if kv else 0
        pos = np.arange(prima, prima + T)
        q_r, k_r = self.rope(q, pos, l), self.rope(k, pos, l)
        if kv is not None:
            if kv:
                k_r, v = np.concatenate([kv[0], k_r], 1), np.concatenate([kv[1], v], 1)
            kv[:] = [k_r, v]

        gruppo = self.H // self.Hkv  # several Qs share the same K,V (grouped-query attention)
        kk, vv = np.repeat(k_r, gruppo, 0), np.repeat(v, gruppo, 0)
        punteggi = q_r @ kk.transpose(0, 2, 1) * self.scala       # [H, T, T_tot]
        colonne = np.arange(prima + T)
        vietati = colonne[None] > pos[:, None]                    # causal mask: no future
        if not self.globale(l) and self.finestra:
            vietati |= pos[:, None] - colonne[None] >= self.finestra
        pesi = softmax(np.where(vietati, -np.inf, punteggi))      # each row sums to 1
        z = pesi @ vv                                             # weighted average of the Vs
        for i in range(self.H):
            if f"{l}.h{i}" in spenti:
                z[i] = 0
        attn = z.transpose(1, 0, 2).reshape(T, -1) @ self.w(b + "attn_output.weight").T
        post = self.primo(b + "post_attention_norm.weight") if self.gemma else None
        if post:
            attn = self.norma(attn, post)
        attn = attn * self.scala_res
        if f"{l}.attn" in spenti:
            attn = np.zeros_like(attn)
        meta = x + attn                                           # sum onto the residual

        # 2. MLP (or router and experts): each token processes on its own what it has gathered
        h2 = self.norma(meta, b + "ffn_norm.weight")
        quote = None
        if self.esperti:
            mlp, quote, neuroni = self.smista(h2, b)
        else:
            attiva = gelu if self.gemma else silu
            neuroni = attiva(self._lin(h2, b + "ffn_gate")) * self._lin(h2, b + "ffn_up")
            mlp = self._lin(neuroni, b + "ffn_down")
        post2 = self.primo(b + "post_ffw_norm.weight", b + "ffn_post_norm.weight") if self.gemma else None
        if post2:
            mlp = self.norma(mlp, post2)
        mlp = mlp * self.scala_res
        if f"{l}.mlp" in spenti:
            mlp = np.zeros_like(mlp)
        fuori = meta + mlp

        if traccia is not None:
            traccia.update(x=x, h=h, q=q, k=k, q_r=q_r, k_r=kk, v=vv, punteggi=punteggi, pesi=pesi, z=z,
                           attn=attn, meta=meta, h2=h2, neuroni=neuroni, quote=quote, mlp=mlp, fuori=fuori,
                           post=post, post2=post2)
        return fuori

    # --- the full pass ------------------------------------------------------

    def embedding(self, ids):
        x = self.w("token_embd.weight")[np.asarray(ids)]
        return x * np.float32(self.scala_emb) if self.scala_emb != 1 else x

    def logit(self, x):
        """Compares the final vector with every token's row: one score per token."""
        return self.norma(x, "output_norm.weight") @ self.U.T / self.scala_logit

    def avanti(self, ids, cache=None, spenti=frozenset(), residui=None, misure=None, quote=None):
        """ids -> logits of the last token. This loop is the whole model."""
        x = self.embedding(ids)
        if residui is not None:
            residui.append(x)
        for l in range(self.L):
            tr = {} if misure is not None else None
            x = self.layer(l, x, cache[l] if cache is not None else None, spenti, tr)
            if residui is not None:
                residui.append(x)
            if misure is not None:
                misure.append([float(np.linalg.norm(tr[n][-1])) for n in ("x", "attn", "mlp", "fuori")])
                if quote is not None and tr["quote"] is not None:
                    quote.append(tr["quote"])
        return self.logit(x[-1])

    def nuova_cache(self):
        return [[] for _ in range(self.L)]
