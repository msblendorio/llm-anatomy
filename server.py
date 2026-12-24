"""LLM Anatomy: local server. Start it with python server.py, then open http://127.0.0.1:8420"""
from __future__ import annotations

import base64
import codecs
import inspect
import json
import os
import sys
import subprocess
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import psutil

from engine import LANG, ollama, tx
from engine.sampling import draw, apply_filters
from engine.weights import MODELS_DIR, GGUF, find_gguf
from engine.structure import structure
from engine.tokenizer import Tokenizer
from engine.transformer import Model, compatible, softmax

PORT = int(os.environ.get("PORT", 8420))
WEB = Path(__file__).parent / "web"
MAX_T = 1024       # context tokens accepted by the X-ray engine
SENTENCE_MAX = 20  # maximum tokens to complete the sentence in "What it knows"
LENS_POS = 24      # positions shown by the logit lens
SAMPLE = "Il faro stava in cima alla scogliera e la sua luce girava lenta sul mare. Chi passava di notte la contava per non sentirsi solo. "  # about 40 tokens
LENGTHS = (2, 6, 12, 22)  # how many times to repeat it for the prefill chart: about 100 to 900 tokens
SUGGESTED = [("qwen3:0.6b", "523 MB"), ("llama3.2:1b", "1,3 GB"), ("gemma3:1b", "815 MB"), ("granite3.1-moe:1b", "1,4 GB")]


def b64(a):
    a = np.ascontiguousarray(a, np.float32)
    return {"f": list(a.shape), "b": base64.b64encode(a.tobytes()).decode()}


def to_json(x):
    """NaN -> null only among numbers: the letters "NaN" can also appear by chance in base64."""
    return json.dumps(json.loads(json.dumps(x), parse_constant=lambda _: None), ensure_ascii=False).encode()


def continues(piece):
    """Does the piece continue the current word or number, instead of closing it?"""
    return piece[:1].isalnum() or piece[:1] in ("'", "\u2019", "\ufffd")  # \ufffd: character split across several tokens


def words(step, beam=5, rounds=8):
    """The most likely whole words (or numbers), even when made of several tokens: 1, 9, 3, 2 -> 1932.

    step(seq) -> [(id, text, probability)] of the next tokens after the sequence seq.
    A word's probability is the product of its tokens', times the probability that it then ends there.
    ponytail: beam search following the 5 best paths; a word starting with a rare token can be missed.
    """
    alive, finished = [((), "", 1.0)], {}

    def finish(seq, t, p):
        k = t.strip(" ") or t
        v = finished.get(k, (0, 0, seq, t))  # the same word can come from different tokens: add them up
        finished[k] = (v[0] + p, *((p, seq, t) if p > v[1] else v[1:]))

    for loop in range(rounds):
        fresh = []
        for seq, t, p in alive:
            entries = step(seq)
            if t.strip():
                finish(seq, t, p * sum(q for _, z, q in entries if not continues(z)))
                entries = [v for v in entries if continues(v[1])]
            fresh += [((*seq, i), t + z, p * q) for i, z, q in entries]
        fresh.sort(key=lambda x: -x[2])
        threshold = sorted((v[0] for v in finished.values()), reverse=True)[beam - 1:beam] or [0]
        alive = []
        for x in fresh[:beam]:
            start = x[1].lstrip(" ")
            if x[2] <= threshold[0]:
                break
            if start and not continues(start):  # punctuation, newline, end of the text
                finish(*x)
            else:
                alive.append(x)
        if not alive:
            break
    return [(t, p, seq) for p, _, seq, t in sorted(finished.values(), key=lambda v: -v[0])[:beam]]


class Anatomy:
    """The open model and the last analyzed sentence."""

    def __init__(self):
        self.lock = threading.RLock()
        self.name = self.m = self.tk = self.cache_key = None
        self._cards = {}
        self.kv = 0      # bytes of the KV cache in the last generation
        self._disk = {}  # name -> bytes on disk, from Ollama's list
        self._proc = psutil.Process()

    # --- models --------------------------------------------------------------

    def models(self):
        out = []
        for x in ollama.read("/api/tags", timeout=10).get("models", []):
            name, signature = x["name"], (x.get("digest"), LANG.get())
            if (name, signature) not in self._cards:
                reason, emb, moe = None, "embed" in name, False
                p = find_gguf(name)
                if p is None:
                    reason = tx("i pesi non sono in un file GGUF", "the weights are not in a GGUF file")
                else:
                    try:
                        meta = GGUF(p, meta_only=True).meta
                        reason = compatible(meta)
                        moe = bool(meta.get(f"{meta.get('general.architecture')}.expert_count"))
                        emb = emb or "bert" in meta.get("general.architecture", "")
                    except Exception as e:
                        reason = tx(f"file non leggibile ({e})", f"unreadable file ({e})")
                self._cards[name, signature] = (reason, emb, moe)
            self._disk[name] = x["size"]
            reason, emb, moe = self._cards[name, signature]
            out.append({"name": name, "gb": round(x["size"] / 1e9, 1), "xray": reason is None, "experts": moe,
                        "reason": reason, "embedding": emb or "embedding" in (c := x.get("capabilities") or []) and "completion" not in c,
                        "decision": "decision" in (x.get("capabilities") or [])})
        return out

    def unload(self):
        self.name = self.m = self.tk = self.cache_key = self.last = self.trace = None
        self.kv = 0

    def release(self, r):
        """Removes from memory the model the page has just left."""
        if not r.get("xray"):
            ollama.read("/api/generate", {"model": r["model"], "keep_alive": 0}, timeout=30)
        elif self.name == r["model"]:
            self.unload()
        return {}

    def load(self, name):
        if self.name == name:
            return
        p = find_gguf(name)
        if p is None:
            raise ValueError(tx(f"Non trovo un file GGUF per {name}", f"Cannot find a GGUF file for {name}"))
        g = GGUF(p)
        m = Model(g)
        if m.n_par * 4 > psutil.virtual_memory().total * .6 and m.keep:
            raise ValueError(tx(f"{name} occuperebbe {m.n_par * 4 / 1e9:.0f} GB di RAM in float32: scegli un modello piu' piccolo", f"{name} would take {m.n_par * 4 / 1e9:.0f} GB of RAM in float32: choose a smaller model"))
        self.unload()
        self.m, self.tk, self.name = m, Tokenizer(g.meta), name

    def card(self):
        m = self.m
        return {"name": self.name, "arch": m.arch, "L": m.L, "H": m.H, "Hkv": m.Hkv, "d": m.d, "hd": m.hd,
                "d_ff": m.d_ff, "V": m.V, "ctx": m.ctx, "par": m.n_par, "parts": m.parts(), "quant": m.g.quantization(),
                "tied": m.tied, "window": m.window, "warning": self.tk.warning and tx(*self.tk.warning),
                "activation": "GELU" if m.gemma else "SiLU", "experts": m.experts, "active": m.active,
                "think": "<think>" in self.tk.id}

    def resources(self, r):
        """Current resource usage. Does not take the lock: it must answer even while generating."""
        name, v = r["model"], psutil.virtual_memory()
        try:
            free = psutil.disk_usage(str(MODELS_DIR)).free
        except OSError:
            free = None
        d = {"sys_total": v.total, "sys_used": v.total - v.available, "free": free, "disk": self._disk.get(name)}
        if r.get("xray"):  # the model lives inside this process
            m = self.m if self.name == name else None
            weights = sum(t.nbytes for t in list(m._w.values())) if m else 0
            return {**d, "ram": self._proc.memory_info().rss if m else 0, "weights": weights, "kv": self.kv}
        for x in ollama.read("/api/ps", timeout=5).get("models", []):  # the model lives in Ollama
            if name in (x.get("name"), x.get("model")):
                return {**d, "ram": x.get("size"), "gpu": x.get("size_vram")}
        return {**d, "ram": 0}

    # --- sentence analysis ---------------------------------------------------

    def ids(self, r):
        """Builds the tokens: context + answer written so far."""
        mode = r.get("mode", "direct")
        text = r.get("answer", "")
        if mode == "free":
            pre = self.tk.free(r.get("question", ""))
        else:
            pre = self.tk.chat(r.get("question", ""), mode == "think")
        # if the answer was produced token by token, reuse the same ids without tokenizing again
        ans = r.get("answer_ids")
        ans = [int(i) for i in ans if 0 <= int(i) < self.m.V] if ans is not None else self.tk.encode(text)
        ids = pre + ans
        if not ids:
            raise ValueError(tx("Scrivi qualcosa per cominciare", "Write something to begin"))
        if len(ids) > MAX_T:
            raise ValueError(tx(f"Il testo e' di {len(ids)} token: il motore a raggi X arriva a {MAX_T}", f"The text has {len(ids)} tokens: the X-ray engine stops at {MAX_T}"))
        return ids, len(pre)

    def analyze(self, r):
        self.load(r["model"])
        ids, n_pre = self.ids(r)
        disabled = frozenset(r.get("disabled") or [])
        cache_key = (self.name, tuple(ids), disabled)
        if cache_key != self.cache_key:
            residuals, measures, shares = [], [], []
            t = time.perf_counter()
            logit = self.m.forward(ids, residuals=residuals, disabled=disabled, measures=measures, shares=shares)
            ms = (time.perf_counter() - t) * 1000
            base = self.m.forward(ids) if disabled else None
            self.last = dict(ids=ids, disabled=disabled, residuals=residuals, measures=measures, shares=shares, logit=logit, base=base, ms=ms)
            self.cache_key, self.trace = cache_key, (None, None)
        return self.last, n_pre

    def traced(self, r):
        u, _ = self.analyze(r)
        l = min(max(int(r.get("layer", 0)), 0), self.m.L - 1)
        if self.trace[0] != l:
            tr = {}
            self.m.layer(l, u["residuals"][l], disabled=u["disabled"], trace=tr)
            self.trace = (l, tr)
        return u, l, self.trace[1]

    def step(self, r):
        u, n_pre = self.analyze(r)
        d = {"ids": u["ids"], "n_pre": n_pre, "text": self.tk.decode(u["ids"][n_pre:]),
             "logit": b64(u["logit"]), "ms": round(u["ms"]), "measures": u["measures"], "card": self.card()}
        if u["base"] is not None:
            d["base"] = b64(u["base"])
        return d

    def top_tokens(self, logit, n=5):
        p = softmax(logit.astype(np.float64))
        return [[int(i), float(p[i])] for i in np.argsort(-p)[:n]]

    def lens(self, r):
        """Logit lens: at each layer, applies the model's output to the residual at that point."""
        u, _ = self.analyze(r)
        T = len(u["ids"])
        pos = list(range(max(0, T - LENS_POS), T))
        final = int(np.argmax(u["logit"]))
        grid, trail = [], []
        for x in u["residuals"]:
            p = softmax(self.m.logit(x[pos]))
            top = p.argmax(-1)
            grid.append([[int(i), round(float(p[j, i]), 4)] for j, i in enumerate(top)])
            trail.append([float(p[-1, final]), int((p[-1] > p[-1, final]).sum()) + 1])
        return {"pos": pos, "grid": grid, "final": final, "trail": trail}

    def promotes(self, directions, n=5):
        """Which tokens a vector added to the residual pushes up (direct contribution to the logits)."""
        s = (directions * self.m.w("output_norm.weight")) @ self.m.U.T
        return [[int(i) for i in np.argsort(-row)[:n]] for row in np.atleast_2d(s)]

    def attention(self, r):
        u, l, tr = self.traced(r)
        m, T = self.m, len(u["ids"])
        h = min(max(int(r.get("head", 0)), 0), m.H - 1)
        q = min(max(int(r.get("pos", T - 1)), 0), T - 1)
        step = max(1, -(-T // 48))
        n = -(-T // step)
        mini = np.zeros((m.H, n, n), np.float32)
        for i in range(n):
            for j in range(n):
                mini[:, i, j] = tr["weights"][:, i * step:(i + 1) * step, j * step:(j + 1) * step].max((1, 2))
        Wo = m.w(f"blk.{l}.attn_output.weight")
        outputs = np.stack([Wo[:, i * m.hd:(i + 1) * m.hd] @ tr["z"][i, q] for i in range(m.H)]) * m.res_scale
        dir_ = outputs * m.w(tr["post"]) if tr["post"] else outputs
        return {"layer": l, "head": h, "pos": q, "mini": b64(mini), "weights": b64(tr["weights"][h]),
                "scores": b64(np.where(np.arange(T) > q, np.nan, tr["scores"][h, q])),
                "x": b64(tr["h"][q]), "q": b64(tr["q"][h, q]), "q_r": b64(tr["q_r"][h, q]), "k_r": b64(tr["k_r"][h]),
                "v": b64(tr["v"][h]), "z": b64(tr["z"][h, q]), "norms": [float(np.linalg.norm(o)) for o in outputs],
                "promoted": self.promotes(dir_[h])[0], "scale": float(m.scale), "is_global": bool(m.is_global(l))}

    def block(self, r):
        u, l, tr = self.traced(r)
        m, T = self.m, len(u["ids"])
        q = min(max(int(r.get("pos", T - 1)), 0), T - 1)
        if m.experts:  # the neurons of just the experts chosen for this token, side by side
            down, shares = m.w(f"blk.{l}.ffn_down_exps.weight"), tr["shares"][q]
            lit = [int(e) for e in np.flatnonzero(shares)]
            Wd = np.concatenate([down[e] * shares[e] for e in lit], 1)
            n = np.concatenate([a[t.searchsorted(q)] for t, a in (tr["neurons"][e] for e in lit)])
        else:
            Wd, n = m.w(f"blk.{l}.ffn_down.weight"), tr["neurons"][q]
        weight = np.abs(n) * np.linalg.norm(Wd, axis=0)
        chosen = np.argsort(-weight)[:8]
        dir_ = (Wd[:, chosen] * np.sign(n[chosen])).T
        if tr["post2"]:
            dir_ = dir_ * m.w(tr["post2"])
        stages = {k: {"v": b64(tr[k][q]), "length": float(np.linalg.norm(tr[k][q]))}
                  for k in ("x", "h", "attn", "mid", "h2", "mlp", "out")}
        for k in ("x", "mid", "out"):
            stages[k]["top_tokens"] = self.top_tokens(m.logit(tr[k][q]), 3)
        for k in ("attn", "mlp"):
            stages[k]["promoted"] = self.promotes(tr[k][q])[0]
        return {"layer": l, "pos": q, "stages": stages, "lit": float((np.abs(n) > .1 * np.abs(n).max()).mean()),
                "neurons": [{"i": f"{lit[i // m.d_ff]} · {i % m.d_ff}" if m.experts else int(i), "a": float(n[i]), "p": float(weight[i]), "tok": t}
                            for i, t in zip(chosen, self.promotes(dir_))]}

    def router(self, r):
        """How much each expert counts, for every layer and token: [L, T, experts], 0 = not chosen."""
        self.load(r["model"])
        if not self.m.experts:
            raise ValueError(tx("Questo modello non ha esperti", "This model has no experts"))
        return {"shares": b64(np.stack(self.analyze(r)[0]["shares"]))}

    def probe(self, r):
        """The most likely whole words, the completed sentence and, if a continuation is expected, how much the model expects it and from which layer."""
        if not r.get("xray"):
            return self._probe_ollama(r)
        self.load(r["model"])
        pre, att = self.tk.free(r["start"]), self.tk.encode(r["expected"])
        if not pre:
            raise ValueError(tx("Scrivi un inizio", "Write a beginning"))
        if len(pre) + len(att) > MAX_T:
            raise ValueError(tx("Testo troppo lungo", "Text too long"))
        residuals, disabled = [], frozenset(r.get("disabled") or [])
        answer = self._complete(pre, disabled)
        if not att:
            return {**answer, "token": []}
        self.m.forward(pre + att, disabled=disabled, residuals=residuals)
        pos = np.arange(len(att)) + len(pre) - 1
        trail = np.stack([softmax(self.m.logit(x[pos]))[np.arange(len(att)), att] for x in residuals])
        p = softmax(self.m.logit(residuals[-1][pos]))
        return {**answer, "token": [{"t": self.tk.decode([i]), "p": float(p[j, i]), "rank": int((p[j] > p[j, i]).sum()) + 1,
                           "top_tokens": [[self.tk.decode([k]), float(p[j, k])] for k in np.argsort(-p[j])[:5]],
                           "trail": trail[:, j].tolist()} for j, i in enumerate(att)]}

    def _complete(self, pre, disabled):
        m, tk = self.m, self.tk
        cache = m.new_cache()
        states = {(): (cache, m.forward(pre, cache, disabled))}

        def step(seq, n=200):
            if seq not in states:  # restart from the KV cache of the shorter sequence
                cache = [list(x) for x in states[seq[:-1]][0]]
                states[seq] = (cache, m.forward([seq[-1]], cache, disabled))
            return [(i, tk.decode([i]), p) for i, p in self.top_tokens(states[seq][1], n)]

        found = words(step)
        seq, written = found[0][2], []
        while len(written) < SENTENCE_MAX:  # finishes the sentence always choosing the most likely token
            i, z, _ = next((v for v in step(seq) if written or not continues(v[1])), (None, "", 0))
            if i is None or i in tk.stop:
                break
            written.append(i)
            seq = (*seq, i)
            if any(c in z for c in ".!?\n"):
                break
        return {"words": [[tk.decode(s), p] for _, p, s in found], "sentence": tk.decode(written)}

    @staticmethod
    def _complete_ollama(model, start):
        def step(seq):
            e = next(ollama.generate(model, "free", start, "".join(seq), {"temp": 0}, 1), None)
            if e and not e[2]:
                raise RuntimeError(tx("Questo modello non restituisce le probabilita' tramite Ollama", "This model does not return probabilities through Ollama"))
            return [(t, t, float(np.exp(lp))) for t, lp in e[2]] if e else []

        found = words(step)
        if not found:
            return {"words": [], "sentence": ""}
        sentence = ""
        for z, _, _ in ollama.generate(model, "free", start, found[0][0], {"temp": 0}, SENTENCE_MAX):
            if not sentence and continues(z):
                break
            sentence += z
            if any(c in z for c in ".!?\n"):
                break
        return {"words": [[t, p] for t, p, _ in found], "sentence": sentence}

    def _probe_ollama(self, r):
        text, rest, out = r["start"], r["expected"], []
        if not text:
            raise ValueError(tx("Scrivi un inizio", "Write a beginning"))
        answer = self._complete_ollama(r["model"], text)
        while rest and len(out) < 24:
            result = next(ollama.generate(r["model"], "free", text, "", {"temp": 0}, 1), None)
            if not result or not result[2]:
                raise RuntimeError(tx("Questo modello non restituisce le probabilita' tramite Ollama", "This model does not return probabilities through Ollama"))
            top_tokens = result[2]
            correct = next(((i, t, lp) for i, (t, lp) in enumerate(top_tokens) if t and rest.startswith(t)), None)
            row = {"top_tokens": [[t, float(np.exp(lp))] for t, lp in top_tokens[:5]], "trail": None}
            if correct is None:
                out.append({**row, "t": rest, "p": None, "rank": None})
                break
            i, t, lp = correct
            out.append({**row, "t": t, "p": float(np.exp(lp)), "rank": i + 1})
            text, rest = text + t, rest[len(t):]
        return {**answer, "token": out}

    # --- efficiency ----------------------------------------------------------

    def measure(self, r):
        """Reading (prefill) and writing (decode) speed on the same text for every model."""
        n, name = 64, r["model"]
        # the number at the start changes every time: otherwise Ollama reuses the previous reading
        sample = lambda times: f"[{time.time_ns()}] " + SAMPLE * times
        text = sample(10)
        if not r.get("xray"):
            ask = lambda t, k: ollama.read("/api/generate", {
                "model": name, "raw": True, "stream": False, "prompt": t, "options": {"temperature": 0, "num_predict": k}})
            ask("Ciao", 1)  # loads the model: loading is not part of the measurement
            def read(times):
                d = ask(sample(times), 1)
                return d["prompt_eval_count"], d["prompt_eval_duration"] / 1e6

            points = self._points(read)
            d = ask(text, n)
            n_read = d["prompt_eval_count"] - d.get("prompt_eval_cached_count", 0)
            t_read, t_write, written = d["prompt_eval_duration"] / 1e9, d["eval_duration"] / 1e9, d["eval_count"]
            if min(n_read, written, t_read, t_write) <= 0:
                raise RuntimeError(tx("Ollama non ha restituito i tempi per questo modello", "Ollama did not return timings for this model"))
            return {"n_read": n_read, "written": written, "read": n_read / t_read, "write": written / t_write, "wait": t_read * 1000,
                    "points": points}
        self.load(name)
        m, ids = self.m, self.tk.free(text)
        m.forward(ids[:8])  # brings the weights into RAM: loading is excluded here too

        def read(times):
            x, t = self.tk.free(sample(times)), time.perf_counter()
            m.forward(x, m.new_cache())
            return len(x), (time.perf_counter() - t) * 1000

        points = self._points(read)
        cache, t0 = m.new_cache(), time.perf_counter()
        logit = m.forward(ids, cache)
        t1 = time.perf_counter()
        for _ in range(n):
            ids.append(int(np.argmax(logit)))
            logit = m.forward(ids[-1:], cache)
        t2 = time.perf_counter()
        m.forward(ids)  # the same token without KV cache: everything is read again from the start
        t3 = time.perf_counter()
        n_read = len(ids) - n
        return {"n_read": n_read, "written": n, "read": n_read / (t1 - t0), "write": n / (t2 - t1), "wait": (t1 - t0) * 1000,
                "no_cache": 1 / (t3 - t2), "points": points}

    @staticmethod
    def _points(read):
        """[tokens read, ms] for each length: median of three runs."""
        return [sorted((read(v) for _ in range(3)), key=lambda x: x[1])[1] for v in LENGTHS]

    # --- generation ----------------------------------------------------------

    def generate(self, r):
        """Yields events {c: continuation, t: text, ...}."""
        n, total = max(1, min(int(r.get("max", 64)), 1024)), max(1, min(int(r.get("n", 1)), 8))
        conf = r["conf"]
        seed = int(conf.get("seed", 0))
        yield from (self._generate_xray if r.get("xray") else self._generate_ollama)(r, n, total, conf, seed)

    def _generate_xray(self, r, n, total, conf, seed):
        with self.lock:
            self.load(r["model"])
            ids, _ = self.ids(r)
            m, tk, disabled = self.m, self.tk, frozenset(r.get("disabled") or [])
            t0 = time.perf_counter()
            cache0 = m.new_cache()
            logit0 = m.forward(ids, cache0, disabled)  # prefill: the whole context in one go
            prefill = (time.perf_counter() - t0) * 1000
        self.kv = kv = sum(a.nbytes for x in cache0 for a in x)
        yield {"prefill": round(prefill), "n_ctx": len(ids),
               "kv_mb": round(kv / 1e6, 1)}
        for c in range(total):
            rng = np.random.default_rng([seed, c])
            cache, logit, seen = [list(x) for x in cache0], logit0, list(ids)
            dec, ending, ms = codecs.getincrementaldecoder("utf-8")("replace"), tx("limite di token", "token limit"), 0
            for step in range(n):
                recent = seen[-64:]
                p = apply_filters(logit, conf, recent)
                i = draw(p, rng)
                if i in tk.stop:
                    ending = tx("fine naturale", "natural end")
                    break
                yield {"c": c, "id": i, "t": dec.decode(tk.byte[i]), "ms": round(ms, 1),
                       **self._token_card(logit, i, conf, recent, lambda j: tk.decode([j]))}
                seen.append(i)
                self.kv = kv // len(ids) * len(seen)
                if len(seen) >= MAX_T * 2:
                    ending = tx("contesto pieno", "context full")
                    break
                if step + 1 < n:
                    t0 = time.perf_counter()
                    logit = m.forward([i], cache, disabled)  # decode: a single token, the rest is in the cache
                    ms = (time.perf_counter() - t0) * 1000
            yield {"c": c, "ending": ending}

    def _generate_ollama(self, r, n, total, conf, seed):
        for c in range(total):
            k, t0 = 0, time.perf_counter()
            for t, lp, top_tokens in ollama.generate(r["model"], r.get("mode"), r.get("question", ""),
                                                     r.get("answer", ""), {**conf, "seed": seed + c}, n):
                off_list = all(x != t for x, _ in top_tokens)
                entries = top_tokens + ([(t, lp)] if off_list else [])
                if not entries:
                    entries = [(t, lp)]
                names = [x for x, _ in entries]
                model_page = self._token_card(np.array([x for _, x in entries]), names.index(t), conf, (), names.__getitem__)
                if off_list:
                    model_page["rank"] = None  # beyond the 20th: Ollama does not say which
                now = time.perf_counter()
                yield {"c": c, "t": t, "ms": round((now - t0) * 1000, 1), **model_page}
                k, t0 = k + 1, now
            yield {"c": c, "ending": tx("limite di token", "token limit") if k >= n else tx("fine naturale", "natural end")}

    @staticmethod
    def _token_card(logit, i, conf, recent, name):
        """Data for the token popup: rank, probability before the filters, top 5."""
        temp_only = {"temp": conf.get("temp", 1) or 1, "rep": conf.get("rep", 1)}
        p = apply_filters(logit, temp_only, recent)
        top_tokens = np.argpartition(-p, min(5, len(p) - 1))[:5]
        top_tokens = top_tokens[np.argsort(-p[top_tokens])]
        return {"p": float(p[i]), "rank": int((p > p[i]).sum()) + 1, "top_tokens": [[name(int(j)), float(p[j])] for j in top_tokens]}

    def source(self):
        return {"layer": inspect.getsource(Model.layer), "forward": inspect.getsource(Model.forward),
                "rope": inspect.getsource(Model.rope), "dispatch": inspect.getsource(Model.dispatch), "apply_filters": inspect.getsource(apply_filters)}


P = Anatomy()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _allowed(self):
        """Only this page may use the server: blocks other sites open in the browser."""
        local = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}
        o = self.headers.get("Origin")
        return self.headers.get("Host") in local and (o is None or o.split("://")[-1] in local)

    def _set_lang(self):
        LANG.set("en" if self.headers.get("X-Lang") == "en" else "it")

    def _send(self, body, kind="application/json", status=200):
        if not isinstance(body, bytes):
            body = to_json(body)
        self.send_response(status)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._set_lang()
        if not self._allowed():
            return self._send({"error": tx("origine non ammessa", "origin not allowed")}, status=403)
        file = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
                "/style.css": ("style.css", "text/css")}.get(self.path)
        try:
            if file:
                return self._send((WEB / file[0]).read_bytes(), file[1])
            if self.path == "/api/models":
                return self._send({"models": P.models(), "suggested": SUGGESTED})
            if self.path == "/api/vocabulary":
                with P.lock:
                    return self._send({"name": P.name, "token": [b.decode("utf-8", "replace") for b in P.tk.byte]})
            if self.path == "/api/source":
                return self._send(P.source())
            self._send({"error": tx("non trovato", "not found")}, status=404)
        except Exception as e:
            self._send({"error": str(e)}, status=400)

    def do_POST(self):
        self._set_lang()
        np.seterr(all="ignore")  # applies per thread: silences harmless warnings from BLAS and exp
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if not self._allowed() or "application/json" not in self.headers.get("Content-Type", ""):
            return self._send({"error": tx("origine non ammessa", "origin not allowed")}, status=403)
        try:
            r = json.loads(body or b"{}")
        except ValueError:
            return self._send({"error": tx("JSON non valido", "invalid JSON")}, status=400)
        action = self.path[5:]  # strips /api/
        if action in ("generate", "download"):
            stream = P.generate(r) if action == "generate" else self._download(r)
            return self._stream(stream)
        if action == "top20":  # next token via Ollama
            f = lambda: self._top20(r)
        elif action == "structure":  # architecture read from the files: works for any model
            f = lambda: structure(r["model"])
        elif action == "similar":  # embedding models: how alike the texts are
            f = lambda: similar(r)
        elif action == "decide":  # decision models: probability of each option
            f = lambda: decide(r)
        elif action == "resources":
            f = lambda: P.resources(r)
        elif action in ("step", "lens", "attention", "block", "router", "probe", "release", "measure"):
            f = lambda: getattr(P, action)(r)
        else:
            return self._send({"error": tx("non trovato", "not found")}, status=404)
        try:
            if action in ("top20", "resources", "structure", "decide", "similar"):
                return self._send(f())
            with P.lock:
                d = f()
            self._send(d)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            if not isinstance(e, (ValueError, RuntimeError)):
                import traceback
                traceback.print_exc()
            self._send({"error": str(e) or type(e).__name__}, status=400)

    @staticmethod
    def _top20(r):
        t = time.perf_counter()
        e = next(ollama.generate(r["model"], r.get("mode"), r.get("question", ""), r.get("answer", ""), {"temp": 0}, 1), None)
        if e is None:
            return {"top_tokens": [], "ms": 0}
        if not e[2]:
            raise RuntimeError(tx("Questo modello non restituisce le probabilita' tramite Ollama", "This model does not return probabilities through Ollama"))
        return {"top_tokens": e[2], "ms": round((time.perf_counter() - t) * 1000)}

    @staticmethod
    def _download(r):
        if r.get("model") not in dict(SUGGESTED):
            raise ValueError(tx("Modello non in elenco", "Model not in the list"))
        with ollama.call("/api/pull", {"model": r["model"], "stream": True}, 3600) as f:
            for row in f:
                yield json.loads(row)

    def _stream(self, events):
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        try:
            try:
                for e in events:
                    self.wfile.write(json.dumps(e, ensure_ascii=False).encode() + b"\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                raise
            except Exception as e:
                self.wfile.write(json.dumps({"error": str(e) or type(e).__name__}).encode() + b"\n")
        except (BrokenPipeError, ConnectionResetError):
            events.close()  # the user pressed Stop


def decision_question(kind, question, rows):
    """Hand-written lines -> (question for the Ollama API, option names in the given order)."""
    if not question.strip():
        raise ValueError(tx("Scrivi la domanda.", "Write the question."))
    q = {"type": kind, "instructions": question.strip()}
    if kind == "noul":  # true or false
        return q, [tx("Vero", "True"), tx("Falso", "False")]
    rows = [r.strip() for r in rows.splitlines() if r.strip()]
    if not 2 <= len(rows) <= 26:
        raise ValueError(tx("Servono da 2 a 26 opzioni, una per riga.", "Between 2 and 26 options are needed, one per line."))
    if kind == "score":
        return {**q, "criteria": rows}, rows
    pairs = [(n.strip(), d.strip() or None) for n, _, d in (r.partition(":") for r in rows)]
    names = [n for n, _ in pairs]
    if "" in names or len(set(names)) < len(names):
        raise ValueError(tx("Ogni opzione deve avere un nome, diverso dagli altri.", "Every option needs a name, different from the others."))
    return {**q, "criteria": dict(pairs)}, names


def decide(r):
    if not r.get("text", "").strip():
        raise ValueError(tx("Scrivi il testo da giudicare.", "Write the text to judge."))
    q, names = decision_question(r["kind"], r.get("question", ""), r.get("options", ""))
    t = time.perf_counter()
    d = ollama.read("/v1/systemone", {"model": r["model"], "state": r["text"], "questions": {"d": q}})
    a, usage = d["answers"]["d"], d.get("usage", {})
    p = a.get("probabilities", {})
    vals = [a["noul"], 1 - a["noul"]] if r["kind"] == "noul" else [p[str(i) if r["kind"] == "score" else n] for i, n in enumerate(names)]
    return {"options": list(zip(names, vals)), "confidence": a.get("confidence"), "score": a.get("score"),
            "n_read": usage.get("input_tokens"), "written": usage.get("output_tokens"), "ms": round((time.perf_counter() - t) * 1000)}


def cosine(v):
    """Similarity between the first vector and each of the others: 1 = same direction."""
    v = np.asarray(v, dtype=np.float64)
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    return (v[1:] @ v[0]).tolist()


def similar(r):
    others = [x.strip() for x in r.get("others", "").splitlines() if x.strip()]
    if not r.get("text", "").strip() or not others:
        raise ValueError(tx("Servono un testo e almeno un altro da confrontare.", "You need a text and at least one other to compare."))
    if len(others) > 50:
        raise ValueError(tx("Al massimo 50 testi da confrontare.", "At most 50 texts to compare."))
    t = time.perf_counter()
    d = ollama.read("/api/embed", {"model": r["model"], "input": [r["text"].strip(), *others], "truncate": False, "keep_alive": "2m"})
    v = d["embeddings"]
    return {"texts": sorted(zip(others, cosine(v)), key=lambda x: -x[1]), "n_numbers": len(v[0]), "start": v[0][:6],
            "n_read": d.get("prompt_eval_count"), "ms": round((time.perf_counter() - t) * 1000)}


def open_window(url):
    """Dedicated fixed-size Chrome window; without Chrome, a tab in the default browser."""
    size = os.environ.get("WINDOW", "1440x900")
    # the page applies the size: if Chrome is already open, --window-size is ignored
    if sys.platform != "darwin" or subprocess.run(["open", "-na", "Google Chrome", "--args", f"--app={url}/#window={size}"],
                                                  capture_output=True).returncode:
        webbrowser.open(url)


if __name__ == "__main__":
    ThreadingHTTPServer.daemon_threads = True
    ThreadingHTTPServer.allow_reuse_address = os.name != "nt"  # on Windows it would let two copies share the port
    try:
        s = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError:
        retry = "set PORT=8421 && start.bat" if os.name == "nt" else "PORT=8421 ./start.command"
        sys.exit(f"Port {PORT} is in use: LLM Anatomy may already be open. Otherwise: {retry}")
    print(f"LLM Anatomy at http://127.0.0.1:{PORT}  (Ctrl+C to quit)")
    if "--no-browser" not in sys.argv:
        threading.Timer(.6, open_window, [f"http://127.0.0.1:{PORT}"]).start()
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        print("\nClosed.")
