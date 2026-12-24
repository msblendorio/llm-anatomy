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

SUPPORTED = ("llama", "qwen2", "qwen3", "gemma3", "granitemoe")
# On Apple Silicon the BLAS reports false "divide by zero" warnings in matrix products.
np.seterr(all="ignore")


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def silu(x):
    return x / (1 + np.exp(-x))


def gelu(x):
    return 0.5 * x * (1 + np.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))


def compatible(meta: dict) -> str | None:
    """None if the engine can open the model, otherwise the reason."""
    a = meta.get("general.architecture", "?")
    if a not in SUPPORTED:
        return tx(f"architettura '{a}' non supportata dal motore a raggi X", f"architecture '{a}' not supported by the X-ray engine")
    if meta.get(f"{a}.expert_count") and a != "granitemoe":
        return tx("modello a esperti (MoE), non supportato dal motore a raggi X", "mixture-of-experts (MoE) model, not supported by the X-ray engine")
    if (r := meta.get(f"{a}.rope.scaling.type", "none")) not in ("none", "linear"):
        return tx(f"posizioni di tipo '{r}', non supportate dal motore a raggi X", f"'{r}' positions, not supported by the X-ray engine")
    return None


KNOWN = re.compile(r"^(v|mm)\.|^(token_embd|output|output_norm|rope_freqs)\.|^blk\.\d+\.(attn_(norm|q|k|v|output|q_norm|k_norm)"
                   r"|ffn_(norm|gate|up|down|gate_inp|(gate|up|down)_exps)|post_attention_norm|post_ffw_norm|ffn_post_norm)\.(weight|bias)$")


class Model:
    def __init__(self, g: GGUF):
        if reason := compatible(g.meta):
            raise ValueError(reason)
        # a part silently ignored would give wrong results that look right
        if unexpected := sorted({re.sub(r"\d+", "N", n) for n in g.tensors if not KNOWN.search(n)}):
            raise ValueError(tx("Il motore a raggi X non conosce questi pezzi del modello: ", "The X-ray engine does not know these parts of the model: ") + ", ".join(unexpected[:5]))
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
        self.scale = float(1 / np.sqrt(self.d // self.H if self.gemma and self.L == 62 else self.hd))
        # Granite's fixed factors; they are 1 in the other models
        self.scale = m("attention.scale") or self.scale
        self.emb_scale = m("embedding_scale") or (float(np.sqrt(self.d)) if self.gemma else 1.0)
        self.res_scale, self.logit_scale = m("residual_scale") or 1.0, m("logit_scale") or 1.0
        self.experts, self.active = m("expert_count") or 0, m("expert_used_count") or 0
        self.base = m("rope.freq_base") or m("rope.global.freq_base") or (1e6 if self.gemma else 1e4)
        self.local_base = m("rope.local.freq_base") or m("rope.freq_base_swa") or 1e4
        self.window = m("attention.sliding_window") if self.gemma else None
        self.rope_div = m("rope.scaling.factor") if m("rope.scaling.type", "linear") == "linear" else None
        if self.gemma and self.rope_div is None and self.L >= 34:
            self.rope_div = 8.0
        self._w = {}
        self.keep = os.environ.get("LLM_ANATOMY_CACHE", "1") != "0"
        self.V, _ = g.tensors["token_embd.weight"][0]
        self.tied = "output.weight" not in g.tensors  # same matrix at input and output
        self.d_ff = g.tensors["blk.0.ffn_gate_exps.weight" if self.experts else "blk.0.ffn_gate.weight"][0][-2]
        self.n_par = sum(int(np.prod(t[0])) for n, t in g.tensors.items() if not n.startswith(("v.", "mm.")))

    def parts(self):
        """How many parameters each part of the architecture has."""
        p = dict.fromkeys(("embedding", "attention", "mlp", "norm", "output"), 0)
        for n, t in self.g.tensors.items():
            k = ("norm" if "norm" in n else "embedding" if n.startswith("token_embd") else "output" if n.startswith("output.")
                 else "attention" if ".attn_" in n else "mlp" if ".ffn_" in n else None)
            if k and not n.startswith(("v.", "mm.")):
                p[k] += int(np.prod(t[0]))
        return p

    # --- weights ------------------------------------------------------------

    def w(self, name):
        """A float32 tensor, dequantized the first time and then kept in RAM."""
        if name in self._w:
            return self._w[name]
        t = self.g.tensor(name)
        if self.keep or not name.startswith("blk."):
            self._w[name] = t
        return t

    def has(self, name):
        return name in self.g.tensors

    def first(self, *names):
        return next((n for n in names if self.has(n)), None)

    @property
    def U(self):
        """Unembedding: one row for each vocabulary token."""
        return self.w("token_embd.weight" if self.tied else "output.weight")

    # --- parts --------------------------------------------------------------

    def normalize(self, x, name):
        """RMSNorm: brings every vector back to a standard length, then scales each dimension."""
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + self.eps) * self.w(name)

    def is_global(self, l):
        """Gemma alternates 5 short-window layers with 1 that sees the whole context."""
        return not self.gemma or (l + 1) % 6 == 0

    def rope(self, x, pos, l):
        """Encodes the position by rotating pairs of dimensions of x [H, T, hd].

        Each pair turns at a different speed. The product q.k of two rotated vectors
        depends on the distance between the two tokens, not on their absolute position.
        """
        mid = self.hd // 2
        base = self.base if self.is_global(l) else self.local_base
        freq = base ** (-np.arange(mid, dtype=np.float64) / mid)
        if self.has("rope_freqs.weight"):
            freq = freq / self.w("rope_freqs.weight")
        elif self.rope_div and self.is_global(l):
            freq = freq / self.rope_div
        ang = np.outer(pos, freq)
        c, s = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
        if self.arch in ("llama", "granitemoe"):  # adjacent pairs: (0,1), (2,3)...
            a, b = x[..., 0::2], x[..., 1::2]
            return np.stack([a * c - b * s, a * s + b * c], -1).reshape(x.shape)
        a, b = x[..., :mid], x[..., mid:]  # distant pairs: (0, hd/2), (1, hd/2+1)...
        return np.concatenate([a * c - b * s, a * s + b * c], -1)

    def _lin(self, x, name):
        y = x @ self.w(name + ".weight").T
        return y + self.w(name + ".bias") if self.has(name + ".bias") else y

    def dispatch(self, h, b):
        """Router and experts (MoE): each token goes only through the few MLPs chosen for it.

        h [T, d] -> output [T, d], shares [T, experts] (0 = not chosen), neurons {expert: (tokens, activations)}.
        """
        scores = h @ self.w(b + "ffn_gate_inp.weight").T                  # one score per expert
        chosen = np.argsort(-scores, -1, kind="stable")[:, :self.active]  # the best ones, token by token
        shares = np.zeros_like(scores)
        np.put_along_axis(shares, chosen, softmax(np.take_along_axis(scores, chosen, -1)), -1)  # they sum to 1
        gate, up, down = (self.w(f"{b}ffn_{n}_exps.weight") for n in ("gate", "up", "down"))
        out, neurons = np.zeros_like(h), {}
        for e in np.flatnonzero(shares.any(0)):
            t = np.flatnonzero(shares[:, e])  # the tokens sent to this expert
            a = silu(h[t] @ gate[e].T) * (h[t] @ up[e].T)
            out[t] += shares[t, e, None] * (a @ down[e].T)
            neurons[int(e)] = (t, a)
        return out, shares, neurons

    # --- one layer ----------------------------------------------------------

    def layer(self, l, x, kv=None, disabled=frozenset(), trace=None):
        """x [T, d] goes in, x [T, d] comes out. kv = [K, V] of the tokens already seen (cache)."""
        b, T = f"blk.{l}.", len(x)
        heads = lambda y, n: y.reshape(T, n, self.hd).transpose(1, 0, 2)  # -> [head, T, hd]

        # 1. ATTENTION: tokens exchange information
        h = self.normalize(x, b + "attn_norm.weight")
        q = heads(self._lin(h, b + "attn_q"), self.H)    # what I look for
        k = heads(self._lin(h, b + "attn_k"), self.Hkv)  # the label I offer
        v = heads(self._lin(h, b + "attn_v"), self.Hkv)  # what I deliver if chosen
        if self.has(b + "attn_q_norm.weight"):
            q, k = self.normalize(q, b + "attn_q_norm.weight"), self.normalize(k, b + "attn_k_norm.weight")

        before = kv[0].shape[1] if kv else 0
        pos = np.arange(before, before + T)
        q_r, k_r = self.rope(q, pos, l), self.rope(k, pos, l)
        if kv is not None:
            if kv:
                k_r, v = np.concatenate([kv[0], k_r], 1), np.concatenate([kv[1], v], 1)
            kv[:] = [k_r, v]

        group = self.H // self.Hkv  # several Qs share the same K,V (grouped-query attention)
        kk, vv = np.repeat(k_r, group, 0), np.repeat(v, group, 0)
        scores = q_r @ kk.transpose(0, 2, 1) * self.scale        # [H, T, T_tot]
        columns = np.arange(before + T)
        forbidden = columns[None] > pos[:, None]                 # causal mask: no future
        if not self.is_global(l) and self.window:
            forbidden |= pos[:, None] - columns[None] >= self.window
        weights = softmax(np.where(forbidden, -np.inf, scores))  # each row sums to 1
        z = weights @ vv                                         # weighted average of the Vs
        for i in range(self.H):
            if f"{l}.h{i}" in disabled:
                z[i] = 0
        attn = z.transpose(1, 0, 2).reshape(T, -1) @ self.w(b + "attn_output.weight").T
        post = self.first(b + "post_attention_norm.weight") if self.gemma else None
        if post:
            attn = self.normalize(attn, post)
        attn = attn * self.res_scale
        if f"{l}.attn" in disabled:
            attn = np.zeros_like(attn)
        mid = x + attn                                           # sum onto the residual

        # 2. MLP (or router and experts): each token processes on its own what it has gathered
        h2 = self.normalize(mid, b + "ffn_norm.weight")
        shares = None
        if self.experts:
            mlp, shares, neurons = self.dispatch(h2, b)
        else:
            activation_fn = gelu if self.gemma else silu
            neurons = activation_fn(self._lin(h2, b + "ffn_gate")) * self._lin(h2, b + "ffn_up")
            mlp = self._lin(neurons, b + "ffn_down")
        post2 = self.first(b + "post_ffw_norm.weight", b + "ffn_post_norm.weight") if self.gemma else None
        if post2:
            mlp = self.normalize(mlp, post2)
        mlp = mlp * self.res_scale
        if f"{l}.mlp" in disabled:
            mlp = np.zeros_like(mlp)
        out = mid + mlp

        if trace is not None:
            trace.update(x=x, h=h, q=q, k=k, q_r=q_r, k_r=kk, v=vv, scores=scores, weights=weights, z=z,
                         attn=attn, mid=mid, h2=h2, neurons=neurons, shares=shares, mlp=mlp, out=out,
                         post=post, post2=post2)
        return out

    # --- the full pass ------------------------------------------------------

    def embedding(self, ids):
        x = self.w("token_embd.weight")[np.asarray(ids)]
        return x * np.float32(self.emb_scale) if self.emb_scale != 1 else x

    def logit(self, x):
        """Compares the final vector with every token's row: one score per token."""
        return self.normalize(x, "output_norm.weight") @ self.U.T / self.logit_scale

    def forward(self, ids, cache=None, disabled=frozenset(), residuals=None, measures=None, shares=None):
        """ids -> logits of the last token. This loop is the whole model."""
        x = self.embedding(ids)
        if residuals is not None:
            residuals.append(x)
        for l in range(self.L):
            tr = {} if measures is not None else None
            x = self.layer(l, x, cache[l] if cache is not None else None, disabled, tr)
            if residuals is not None:
                residuals.append(x)
            if measures is not None:
                measures.append([float(np.linalg.norm(tr[n][-1])) for n in ("x", "attn", "mlp", "out")])
                if shares is not None and tr["shares"] is not None:
                    shares.append(tr["shares"])
        return self.logit(x[-1])

    def new_cache(self):
        return [[] for _ in range(self.L)]
