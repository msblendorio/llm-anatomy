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

from motore import LINGUA, ollama, tx
from motore.campionamento import estrai, filtra
from motore.pesi import CARTELLA, GGUF, trova_gguf
from motore.struttura import struttura
from motore.tokenizzatore import Tokenizzatore
from motore.trasformatore import Modello, compatibile, softmax

PORTA = int(os.environ.get("PORTA", 8420))
WEB = Path(__file__).parent / "web"
MAX_T = 1024       # context tokens accepted by the X-ray engine
FRASE = 20         # maximum tokens to complete the sentence in "What it knows"
LENTE_POS = 24     # positions shown by the logit lens
PROVA = "Il faro stava in cima alla scogliera e la sua luce girava lenta sul mare. Chi passava di notte la contava per non sentirsi solo. "  # about 40 tokens
LUNGHEZZE = (2, 6, 12, 22)  # how many times to repeat it for the prefill chart: about 100 to 900 tokens
CONSIGLIATI = [("qwen3:0.6b", "523 MB"), ("llama3.2:1b", "1,3 GB"), ("gemma3:1b", "815 MB"), ("granite3.1-moe:1b", "1,4 GB")]


def b64(a):
    a = np.ascontiguousarray(a, np.float32)
    return {"f": list(a.shape), "b": base64.b64encode(a.tobytes()).decode()}


def in_json(x):
    """NaN -> null only among numbers: the letters "NaN" can also appear by chance in base64."""
    return json.dumps(json.loads(json.dumps(x), parse_constant=lambda _: None), ensure_ascii=False).encode()


def continua(pezzo):
    """Does the piece continue the current word or number, instead of closing it?"""
    return pezzo[:1].isalnum() or pezzo[:1] in ("'", "\u2019", "\ufffd")  # \ufffd: character split across several tokens


def parole(passo, largo=5, giri=8):
    """The most likely whole words (or numbers), even when made of several tokens: 1, 9, 3, 2 -> 1932.

    passo(seq) -> [(id, text, probability)] of the next tokens after the sequence seq.
    A word's probability is the product of its tokens', times the probability that it then ends there.
    ponytail: beam search following the 5 best paths; a word starting with a rare token can be missed.
    """
    vive, fatte = [((), "", 1.0)], {}

    def chiudi(seq, t, p):
        k = t.strip(" ") or t
        v = fatte.get(k, (0, 0, seq, t))  # the same word can come from different tokens: add them up
        fatte[k] = (v[0] + p, *((p, seq, t) if p > v[1] else v[1:]))

    for giro in range(giri):
        nuove = []
        for seq, t, p in vive:
            voci = passo(seq)
            if t.strip():
                chiudi(seq, t, p * sum(q for _, z, q in voci if not continua(z)))
                voci = [v for v in voci if continua(v[1])]
            nuove += [((*seq, i), t + z, p * q) for i, z, q in voci]
        nuove.sort(key=lambda x: -x[2])
        soglia = sorted((v[0] for v in fatte.values()), reverse=True)[largo - 1:largo] or [0]
        vive = []
        for x in nuove[:largo]:
            inizio = x[1].lstrip(" ")
            if x[2] <= soglia[0]:
                break
            if inizio and not continua(inizio):  # punctuation, newline, end of the text
                chiudi(*x)
            else:
                vive.append(x)
        if not vive:
            break
    return [(t, p, seq) for p, _, seq, t in sorted(fatte.values(), key=lambda v: -v[0])[:largo]]


class Anatomia:
    """The open model and the last analyzed sentence."""

    def __init__(self):
        self.lock = threading.RLock()
        self.nome = self.m = self.tk = self.chiave = None
        self._schede = {}
        self.kv = 0            # bytes of the KV cache in the last generation
        self._disco = {}       # name -> bytes on disk, from Ollama's list
        self._proc = psutil.Process()

    # --- models --------------------------------------------------------------

    def modelli(self):
        fuori = []
        for x in ollama.leggi("/api/tags", timeout=10).get("models", []):
            nome, firma = x["name"], (x.get("digest"), LINGUA.get())
            if (nome, firma) not in self._schede:
                motivo, emb, moe = None, "embed" in nome, False
                p = trova_gguf(nome)
                if p is None:
                    motivo = tx("i pesi non sono in un file GGUF", "the weights are not in a GGUF file")
                else:
                    try:
                        meta = GGUF(p, solo_meta=True).meta
                        motivo = compatibile(meta)
                        moe = bool(meta.get(f"{meta.get('general.architecture')}.expert_count"))
                        emb = emb or "bert" in meta.get("general.architecture", "")
                    except Exception as e:
                        motivo = tx(f"file non leggibile ({e})", f"unreadable file ({e})")
                self._schede[nome, firma] = (motivo, emb, moe)
            self._disco[nome] = x["size"]
            motivo, emb, moe = self._schede[nome, firma]
            fuori.append({"nome": nome, "gb": round(x["size"] / 1e9, 1), "raggi": motivo is None, "esperti": moe,
                          "motivo": motivo, "embedding": emb or "embedding" in (c := x.get("capabilities") or []) and "completion" not in c,
                          "decisione": "decision" in (x.get("capabilities") or [])})
        return fuori

    def libera(self):
        self.nome = self.m = self.tk = self.chiave = self.ultimo = self.traccia = None
        self.kv = 0

    def rilascia(self, r):
        """Removes from memory the model the page has just left."""
        if not r.get("raggi"):
            ollama.leggi("/api/generate", {"model": r["modello"], "keep_alive": 0}, timeout=30)
        elif self.nome == r["modello"]:
            self.libera()
        return {}

    def carica(self, nome):
        if self.nome == nome:
            return
        p = trova_gguf(nome)
        if p is None:
            raise ValueError(tx(f"Non trovo un file GGUF per {nome}", f"Cannot find a GGUF file for {nome}"))
        g = GGUF(p)
        m = Modello(g)
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        if m.n_par * 4 > ram * .6 and m.tieni:
            raise ValueError(tx(f"{nome} occuperebbe {m.n_par * 4 / 1e9:.0f} GB di RAM in float32: scegli un modello piu' piccolo", f"{nome} would take {m.n_par * 4 / 1e9:.0f} GB of RAM in float32: choose a smaller model"))
        self.libera()
        self.m, self.tk, self.nome = m, Tokenizzatore(g.meta), nome

    def scheda(self):
        m = self.m
        return {"nome": self.nome, "arch": m.arch, "L": m.L, "H": m.H, "Hkv": m.Hkv, "d": m.d, "hd": m.hd,
                "d_ff": m.d_ff, "V": m.V, "ctx": m.ctx, "par": m.n_par, "parti": m.parti(), "quant": m.g.quantizzazione(),
                "legato": m.legato, "finestra": m.finestra, "avviso": self.tk.avviso and tx(*self.tk.avviso),
                "attivazione": "GELU" if m.gemma else "SiLU", "esperti": m.esperti, "attivi": m.attivi,
                "ragiona": "<think>" in self.tk.id}

    def risorse(self, r):
        """Current resource usage. Does not take the lock: it must answer even while generating."""
        nome, v = r["modello"], psutil.virtual_memory()
        try:
            libero = psutil.disk_usage(str(CARTELLA)).free
        except OSError:
            libero = None
        d = {"sis_tot": v.total, "sis_usata": v.total - v.available, "libero": libero, "disco": self._disco.get(nome)}
        if r.get("raggi"):  # the model lives inside this process
            m = self.m if self.nome == nome else None
            pesi = sum(t.nbytes for t in list(m._w.values())) if m else 0
            return {**d, "ram": self._proc.memory_info().rss if m else 0, "pesi": pesi, "kv": self.kv}
        for x in ollama.leggi("/api/ps", timeout=5).get("models", []):  # the model lives in Ollama
            if nome in (x.get("name"), x.get("model")):
                return {**d, "ram": x.get("size"), "gpu": x.get("size_vram")}
        return {**d, "ram": 0}

    # --- sentence analysis ---------------------------------------------------

    def ids(self, r):
        """Builds the tokens: context + answer written so far."""
        modo = r.get("modo", "diretta")
        testo = r.get("risposta", "")
        if modo == "libero":
            pre = self.tk.libero(r.get("domanda", ""))
        else:
            pre = self.tk.chat(r.get("domanda", ""), modo == "ragiona")
        # if the answer was produced token by token, reuse the same ids without tokenizing again
        ris = r.get("risposta_ids")
        ris = [int(i) for i in ris if 0 <= int(i) < self.m.V] if ris is not None else self.tk.codifica(testo)
        ids = pre + ris
        if not ids:
            raise ValueError(tx("Scrivi qualcosa per cominciare", "Write something to begin"))
        if len(ids) > MAX_T:
            raise ValueError(tx(f"Il testo e' di {len(ids)} token: il motore a raggi X arriva a {MAX_T}", f"The text has {len(ids)} tokens: the X-ray engine stops at {MAX_T}"))
        return ids, len(pre)

    def analizza(self, r):
        self.carica(r["modello"])
        ids, n_pre = self.ids(r)
        spenti = frozenset(r.get("spenti") or [])
        chiave = (self.nome, tuple(ids), spenti)
        if chiave != self.chiave:
            residui, misure, quote = [], [], []
            t = time.perf_counter()
            logit = self.m.avanti(ids, residui=residui, spenti=spenti, misure=misure, quote=quote)
            ms = (time.perf_counter() - t) * 1000
            base = self.m.avanti(ids) if spenti else None
            self.ultimo = dict(ids=ids, spenti=spenti, residui=residui, misure=misure, quote=quote, logit=logit, base=base, ms=ms)
            self.chiave, self.traccia = chiave, (None, None)
        return self.ultimo, n_pre

    def tracciato(self, r):
        u, _ = self.analizza(r)
        l = min(max(int(r.get("layer", 0)), 0), self.m.L - 1)
        if self.traccia[0] != l:
            tr = {}
            self.m.layer(l, u["residui"][l], spenti=u["spenti"], traccia=tr)
            self.traccia = (l, tr)
        return u, l, self.traccia[1]

    def passo(self, r):
        u, n_pre = self.analizza(r)
        d = {"ids": u["ids"], "n_pre": n_pre, "testo": self.tk.decodifica(u["ids"][n_pre:]),
             "logit": b64(u["logit"]), "ms": round(u["ms"]), "misure": u["misure"], "scheda": self.scheda()}
        if u["base"] is not None:
            d["base"] = b64(u["base"])
        return d

    def primi(self, logit, n=5):
        p = softmax(logit.astype(np.float64))
        return [[int(i), float(p[i])] for i in np.argsort(-p)[:n]]

    def lente(self, r):
        """Logit lens: at each layer, applies the model's output to the residual at that point."""
        u, _ = self.analizza(r)
        T = len(u["ids"])
        pos = list(range(max(0, T - LENTE_POS), T))
        finale = int(np.argmax(u["logit"]))
        griglia, strada = [], []
        for x in u["residui"]:
            p = softmax(self.m.logit(x[pos]))
            top = p.argmax(-1)
            griglia.append([[int(i), round(float(p[j, i]), 4)] for j, i in enumerate(top)])
            strada.append([float(p[-1, finale]), int((p[-1] > p[-1, finale]).sum()) + 1])
        return {"pos": pos, "griglia": griglia, "finale": finale, "strada": strada}

    def promuove(self, direzioni, n=5):
        """Which tokens a vector added to the residual pushes up (direct contribution to the logits)."""
        s = (direzioni * self.m.w("output_norm.weight")) @ self.m.U.T
        return [[int(i) for i in np.argsort(-riga)[:n]] for riga in np.atleast_2d(s)]

    def attention(self, r):
        u, l, tr = self.tracciato(r)
        m, T = self.m, len(u["ids"])
        h = min(max(int(r.get("head", 0)), 0), m.H - 1)
        q = min(max(int(r.get("pos", T - 1)), 0), T - 1)
        passo = max(1, -(-T // 48))
        n = -(-T // passo)
        mini = np.zeros((m.H, n, n), np.float32)
        for i in range(n):
            for j in range(n):
                mini[:, i, j] = tr["pesi"][:, i * passo:(i + 1) * passo, j * passo:(j + 1) * passo].max((1, 2))
        Wo = m.w(f"blk.{l}.attn_output.weight")
        uscite = np.stack([Wo[:, i * m.hd:(i + 1) * m.hd] @ tr["z"][i, q] for i in range(m.H)]) * m.scala_res
        dir_ = uscite * m.w(tr["post"]) if tr["post"] else uscite
        return {"layer": l, "head": h, "pos": q, "mini": b64(mini), "pesi": b64(tr["pesi"][h]),
                "punteggi": b64(np.where(np.arange(T) > q, np.nan, tr["punteggi"][h, q])),
                "x": b64(tr["h"][q]), "q": b64(tr["q"][h, q]), "q_r": b64(tr["q_r"][h, q]), "k_r": b64(tr["k_r"][h]),
                "v": b64(tr["v"][h]), "z": b64(tr["z"][h, q]), "norme": [float(np.linalg.norm(o)) for o in uscite],
                "promossi": self.promuove(dir_[h])[0], "scala": float(m.scala), "globale": bool(m.globale(l))}

    def blocco(self, r):
        u, l, tr = self.tracciato(r)
        m, T = self.m, len(u["ids"])
        q = min(max(int(r.get("pos", T - 1)), 0), T - 1)
        if m.esperti:  # the neurons of just the experts chosen for this token, side by side
            giu, quote = m.w(f"blk.{l}.ffn_down_exps.weight"), tr["quote"][q]
            accesi = [int(e) for e in np.flatnonzero(quote)]
            Wd = np.concatenate([giu[e] * quote[e] for e in accesi], 1)
            n = np.concatenate([a[t.searchsorted(q)] for t, a in (tr["neuroni"][e] for e in accesi)])
        else:
            Wd, n = m.w(f"blk.{l}.ffn_down.weight"), tr["neuroni"][q]
        peso = np.abs(n) * np.linalg.norm(Wd, axis=0)
        scelti = np.argsort(-peso)[:8]
        dir_ = (Wd[:, scelti] * np.sign(n[scelti])).T
        if tr["post2"]:
            dir_ = dir_ * m.w(tr["post2"])
        stadi = {k: {"v": b64(tr[k][q]), "norma": float(np.linalg.norm(tr[k][q]))}
                 for k in ("x", "h", "attn", "meta", "h2", "mlp", "fuori")}
        for k in ("x", "meta", "fuori"):
            stadi[k]["primi"] = self.primi(m.logit(tr[k][q]), 3)
        for k in ("attn", "mlp"):
            stadi[k]["promossi"] = self.promuove(tr[k][q])[0]
        return {"layer": l, "pos": q, "stadi": stadi, "accesi": float((np.abs(n) > .1 * np.abs(n).max()).mean()),
                "neuroni": [{"i": f"{accesi[i // m.d_ff]} · {i % m.d_ff}" if m.esperti else int(i), "a": float(n[i]), "p": float(peso[i]), "tok": t}
                            for i, t in zip(scelti, self.promuove(dir_))]}

    def router(self, r):
        """How much each expert counts, for every layer and token: [L, T, experts], 0 = not chosen."""
        self.carica(r["modello"])
        if not self.m.esperti:
            raise ValueError(tx("Questo modello non ha esperti", "This model has no experts"))
        return {"quote": b64(np.stack(self.analizza(r)[0]["quote"]))}

    def sonda(self, r):
        """The most likely whole words, the completed sentence and, if a continuation is expected, how much the model expects it and from which layer."""
        if not r.get("raggi"):
            return self._sonda_ollama(r)
        self.carica(r["modello"])
        pre, att = self.tk.libero(r["inizio"]), self.tk.codifica(r["atteso"])
        if not pre:
            raise ValueError(tx("Scrivi un inizio", "Write a beginning"))
        if len(pre) + len(att) > MAX_T:
            raise ValueError(tx("Testo troppo lungo", "Text too long"))
        residui, spenti = [], frozenset(r.get("spenti") or [])
        risposta = self._completa(pre, spenti)
        if not att:
            return {**risposta, "token": []}
        self.m.avanti(pre + att, spenti=spenti, residui=residui)
        pos = np.arange(len(att)) + len(pre) - 1
        strada = np.stack([softmax(self.m.logit(x[pos]))[np.arange(len(att)), att] for x in residui])
        p = softmax(self.m.logit(residui[-1][pos]))
        return {**risposta, "token": [{"t": self.tk.decodifica([i]), "p": float(p[j, i]), "rango": int((p[j] > p[j, i]).sum()) + 1,
                           "primi": [[self.tk.decodifica([k]), float(p[j, k])] for k in np.argsort(-p[j])[:5]],
                           "strada": strada[:, j].tolist()} for j, i in enumerate(att)]}

    def _completa(self, pre, spenti):
        m, tk = self.m, self.tk
        cache = m.nuova_cache()
        stati = {(): (cache, m.avanti(pre, cache, spenti))}

        def passo(seq, n=200):
            if seq not in stati:  # restart from the KV cache of the shorter sequence
                cache = [list(x) for x in stati[seq[:-1]][0]]
                stati[seq] = (cache, m.avanti([seq[-1]], cache, spenti))
            return [(i, tk.decodifica([i]), p) for i, p in self.primi(stati[seq][1], n)]

        trovate = parole(passo)
        seq, scritti = trovate[0][2], []
        while len(scritti) < FRASE:  # finishes the sentence always choosing the most likely token
            i, z, _ = next((v for v in passo(seq) if scritti or not continua(v[1])), (None, "", 0))
            if i is None or i in tk.stop:
                break
            scritti.append(i)
            seq = (*seq, i)
            if any(c in z for c in ".!?\n"):
                break
        return {"parole": [[tk.decodifica(s), p] for _, p, s in trovate], "frase": tk.decodifica(scritti)}

    @staticmethod
    def _completa_ollama(modello, inizio):
        def passo(seq):
            e = next(ollama.genera(modello, "libero", inizio, "".join(seq), {"temp": 0}, 1), None)
            if e and not e[2]:
                raise RuntimeError(tx("Questo modello non restituisce le probabilita' tramite Ollama", "This model does not return probabilities through Ollama"))
            return [(t, t, float(np.exp(lp))) for t, lp in e[2]] if e else []

        trovate = parole(passo)
        if not trovate:
            return {"parole": [], "frase": ""}
        frase = ""
        for z, _, _ in ollama.genera(modello, "libero", inizio, trovate[0][0], {"temp": 0}, FRASE):
            if not frase and continua(z):
                break
            frase += z
            if any(c in z for c in ".!?\n"):
                break
        return {"parole": [[t, p] for t, p, _ in trovate], "frase": frase}

    def _sonda_ollama(self, r):
        testo, resto, fuori = r["inizio"], r["atteso"], []
        if not testo:
            raise ValueError(tx("Scrivi un inizio", "Write a beginning"))
        risposta = self._completa_ollama(r["modello"], testo)
        while resto and len(fuori) < 24:
            esito = next(ollama.genera(r["modello"], "libero", testo, "", {"temp": 0}, 1), None)
            if not esito or not esito[2]:
                raise RuntimeError(tx("Questo modello non restituisce le probabilita' tramite Ollama", "This model does not return probabilities through Ollama"))
            primi = esito[2]
            giusto = next(((i, t, lp) for i, (t, lp) in enumerate(primi) if t and resto.startswith(t)), None)
            riga = {"primi": [[t, float(np.exp(lp))] for t, lp in primi[:5]], "strada": None}
            if giusto is None:
                fuori.append({**riga, "t": resto, "p": None, "rango": None})
                break
            i, t, lp = giusto
            fuori.append({**riga, "t": t, "p": float(np.exp(lp)), "rango": i + 1})
            testo, resto = testo + t, resto[len(t):]
        return {**risposta, "token": fuori}

    # --- efficiency ----------------------------------------------------------

    def misura(self, r):
        """Reading (prefill) and writing (decode) speed on the same text for every model."""
        n, nome = 64, r["modello"]
        # the number at the start changes every time: otherwise Ollama reuses the previous reading
        prova = lambda volte: f"[{time.time_ns()}] " + PROVA * volte
        testo = prova(10)
        if not r.get("raggi"):
            chiedi = lambda t, k: ollama.leggi("/api/generate", {
                "model": nome, "raw": True, "stream": False, "prompt": t, "options": {"temperature": 0, "num_predict": k}})
            chiedi("Ciao", 1)  # loads the model: loading is not part of the measurement
            def leggi(volte):
                d = chiedi(prova(volte), 1)
                return d["prompt_eval_count"], d["prompt_eval_duration"] / 1e6

            punti = self._punti(leggi)
            d = chiedi(testo, n)
            letti = d["prompt_eval_count"] - d.get("prompt_eval_cached_count", 0)
            t_leggi, t_scrivi, scritti = d["prompt_eval_duration"] / 1e9, d["eval_duration"] / 1e9, d["eval_count"]
            if min(letti, scritti, t_leggi, t_scrivi) <= 0:
                raise RuntimeError(tx("Ollama non ha restituito i tempi per questo modello", "Ollama did not return timings for this model"))
            return {"letti": letti, "scritti": scritti, "leggi": letti / t_leggi, "scrivi": scritti / t_scrivi, "attesa": t_leggi * 1000,
                    "punti": punti}
        self.carica(nome)
        m, ids = self.m, self.tk.libero(testo)
        m.avanti(ids[:8])  # brings the weights into RAM: loading is excluded here too

        def leggi(volte):
            x, t = self.tk.libero(prova(volte)), time.perf_counter()
            m.avanti(x, m.nuova_cache())
            return len(x), (time.perf_counter() - t) * 1000

        punti = self._punti(leggi)
        cache, t0 = m.nuova_cache(), time.perf_counter()
        logit = m.avanti(ids, cache)
        t1 = time.perf_counter()
        for _ in range(n):
            ids.append(int(np.argmax(logit)))
            logit = m.avanti(ids[-1:], cache)
        t2 = time.perf_counter()
        m.avanti(ids)  # the same token without KV cache: everything is read again from the start
        t3 = time.perf_counter()
        letti = len(ids) - n
        return {"letti": letti, "scritti": n, "leggi": letti / (t1 - t0), "scrivi": n / (t2 - t1), "attesa": (t1 - t0) * 1000,
                "senza_cache": 1 / (t3 - t2), "punti": punti}

    @staticmethod
    def _punti(leggi):
        """[tokens read, ms] for each length: median of three runs."""
        return [sorted((leggi(v) for _ in range(3)), key=lambda x: x[1])[1] for v in LUNGHEZZE]

    # --- generation ----------------------------------------------------------

    def genera(self, r):
        """Yields events {c: continuation, t: text, ...}."""
        n, tot = max(1, min(int(r.get("max", 64)), 1024)), max(1, min(int(r.get("n", 1)), 8))
        conf = r["conf"]
        seme = int(conf.get("seed", 0))
        yield from (self._genera_raggi if r.get("raggi") else self._genera_ollama)(r, n, tot, conf, seme)

    def _genera_raggi(self, r, n, tot, conf, seme):
        with self.lock:
            self.carica(r["modello"])
            ids, _ = self.ids(r)
            m, tk, spenti = self.m, self.tk, frozenset(r.get("spenti") or [])
            t0 = time.perf_counter()
            cache0 = m.nuova_cache()
            logit0 = m.avanti(ids, cache0, spenti)  # prefill: the whole context in one go
            prefill = (time.perf_counter() - t0) * 1000
        self.kv = kv = sum(a.nbytes for x in cache0 for a in x)
        yield {"prefill": round(prefill), "n_ctx": len(ids),
               "kv_mb": round(kv / 1e6, 1)}
        for c in range(tot):
            rng = np.random.default_rng([seme, c])
            cache, logit, visti = [list(x) for x in cache0], logit0, list(ids)
            dec, fine, ms = codecs.getincrementaldecoder("utf-8")("replace"), tx("limite di token", "token limit"), 0
            for passo in range(n):
                recenti = visti[-64:]
                p = filtra(logit, conf, recenti)
                i = estrai(p, rng)
                if i in tk.stop:
                    fine = tx("fine naturale", "natural end")
                    break
                yield {"c": c, "id": i, "t": dec.decode(tk.byte[i]), "ms": round(ms, 1),
                       **self._pagella(logit, i, conf, recenti, lambda j: tk.decodifica([j]))}
                visti.append(i)
                self.kv = kv // len(ids) * len(visti)
                if len(visti) >= MAX_T * 2:
                    fine = tx("contesto pieno", "context full")
                    break
                if passo + 1 < n:
                    t0 = time.perf_counter()
                    logit = m.avanti([i], cache, spenti)  # decode: a single token, the rest is in the cache
                    ms = (time.perf_counter() - t0) * 1000
            yield {"c": c, "fine": fine}

    def _genera_ollama(self, r, n, tot, conf, seme):
        for c in range(tot):
            k, t0 = 0, time.perf_counter()
            for t, lp, primi in ollama.genera(r["modello"], r.get("modo"), r.get("domanda", ""),
                                              r.get("risposta", ""), {**conf, "seed": seme + c}, n):
                fuori_lista = all(x != t for x, _ in primi)
                voci = primi + ([(t, lp)] if fuori_lista else [])
                if not voci:
                    voci = [(t, lp)]
                nomi = [x for x, _ in voci]
                pag = self._pagella(np.array([x for _, x in voci]), nomi.index(t), conf, (), nomi.__getitem__)
                if fuori_lista:
                    pag["rango"] = None  # beyond the 20th: Ollama does not say which
                ora = time.perf_counter()
                yield {"c": c, "t": t, "ms": round((ora - t0) * 1000, 1), **pag}
                k, t0 = k + 1, ora
            yield {"c": c, "fine": tx("limite di token", "token limit") if k >= n else tx("fine naturale", "natural end")}

    @staticmethod
    def _pagella(logit, i, conf, recenti, nome):
        """Data for the token popup: rank, probability before the filters, top 5."""
        solo_temp = {"temp": conf.get("temp", 1) or 1, "rep": conf.get("rep", 1)}
        p = filtra(logit, solo_temp, recenti)
        primi = np.argpartition(-p, min(5, len(p) - 1))[:5]
        primi = primi[np.argsort(-p[primi])]
        return {"p": float(p[i]), "rango": int((p > p[i]).sum()) + 1, "primi": [[nome(int(j)), float(p[j])] for j in primi]}

    def codice(self):
        return {"layer": inspect.getsource(Modello.layer), "avanti": inspect.getsource(Modello.avanti),
                "rope": inspect.getsource(Modello.rope), "smista": inspect.getsource(Modello.smista), "filtra": inspect.getsource(filtra)}


P = Anatomia()


class Gestore(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _ammesso(self):
        """Only this page may use the server: blocks other sites open in the browser."""
        locali = {f"127.0.0.1:{PORTA}", f"localhost:{PORTA}"}
        o = self.headers.get("Origin")
        return self.headers.get("Host") in locali and (o is None or o.split("://")[-1] in locali)

    def _lingua(self):
        LINGUA.set("en" if self.headers.get("X-Lingua") == "en" else "it")

    def _manda(self, corpo, tipo="application/json", stato=200):
        if not isinstance(corpo, bytes):
            corpo = in_json(corpo)
        self.send_response(stato)
        self.send_header("Content-Type", tipo + "; charset=utf-8")
        self.send_header("Content-Length", str(len(corpo)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(corpo)

    def do_GET(self):
        self._lingua()
        if not self._ammesso():
            return self._manda({"errore": tx("origine non ammessa", "origin not allowed")}, stato=403)
        file = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
                "/stile.css": ("stile.css", "text/css")}.get(self.path)
        try:
            if file:
                return self._manda((WEB / file[0]).read_bytes(), file[1])
            if self.path == "/api/modelli":
                return self._manda({"modelli": P.modelli(), "consigliati": CONSIGLIATI})
            if self.path == "/api/vocabolario":
                with P.lock:
                    return self._manda({"nome": P.nome, "token": [b.decode("utf-8", "replace") for b in P.tk.byte]})
            if self.path == "/api/codice":
                return self._manda(P.codice())
            self._manda({"errore": tx("non trovato", "not found")}, stato=404)
        except Exception as e:
            self._manda({"errore": str(e)}, stato=400)

    def do_POST(self):
        self._lingua()
        np.seterr(all="ignore")  # applies per thread: silences harmless warnings from BLAS and exp
        corpo = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if not self._ammesso() or "application/json" not in self.headers.get("Content-Type", ""):
            return self._manda({"errore": tx("origine non ammessa", "origin not allowed")}, stato=403)
        try:
            r = json.loads(corpo or b"{}")
        except ValueError:
            return self._manda({"errore": tx("JSON non valido", "invalid JSON")}, stato=400)
        azione = self.path[5:]  # strips /api/
        if azione in ("genera", "scarica"):
            flusso = P.genera(r) if azione == "genera" else self._scarica(r)
            return self._flusso(flusso)
        if azione == "primi20":  # next token via Ollama
            f = lambda: self._primi20(r)
        elif azione == "struttura":  # architecture read from the files: works for any model
            f = lambda: struttura(r["modello"])
        elif azione == "somiglia":  # embedding models: how alike the texts are
            f = lambda: somiglia(r)
        elif azione == "decidi":  # decision models: probability of each option
            f = lambda: decidi(r)
        elif azione == "risorse":
            f = lambda: P.risorse(r)
        elif azione in ("passo", "lente", "attention", "blocco", "router", "sonda", "rilascia", "misura"):
            f = lambda: getattr(P, azione)(r)
        else:
            return self._manda({"errore": tx("non trovato", "not found")}, stato=404)
        try:
            if azione in ("primi20", "risorse", "struttura", "decidi", "somiglia"):
                return self._manda(f())
            with P.lock:
                d = f()
            self._manda(d)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            if not isinstance(e, (ValueError, RuntimeError)):
                import traceback
                traceback.print_exc()
            self._manda({"errore": str(e) or type(e).__name__}, stato=400)

    @staticmethod
    def _primi20(r):
        t = time.perf_counter()
        e = next(ollama.genera(r["modello"], r.get("modo"), r.get("domanda", ""), r.get("risposta", ""), {"temp": 0}, 1), None)
        if e is None:
            return {"primi": [], "ms": 0}
        if not e[2]:
            raise RuntimeError(tx("Questo modello non restituisce le probabilita' tramite Ollama", "This model does not return probabilities through Ollama"))
        return {"primi": e[2], "ms": round((time.perf_counter() - t) * 1000)}

    @staticmethod
    def _scarica(r):
        if r.get("modello") not in dict(CONSIGLIATI):
            raise ValueError(tx("Modello non in elenco", "Model not in the list"))
        with ollama.chiama("/api/pull", {"model": r["modello"], "stream": True}, 3600) as f:
            for riga in f:
                yield json.loads(riga)

    def _flusso(self, eventi):
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        try:
            try:
                for e in eventi:
                    self.wfile.write(json.dumps(e, ensure_ascii=False).encode() + b"\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                raise
            except Exception as e:
                self.wfile.write(json.dumps({"errore": str(e) or type(e).__name__}).encode() + b"\n")
        except (BrokenPipeError, ConnectionResetError):
            eventi.close()  # the user pressed Stop


def domanda_decisione(tipo, domanda, righe):
    """Hand-written lines -> (question for the Ollama API, option names in the given order)."""
    if not domanda.strip():
        raise ValueError(tx("Scrivi la domanda.", "Write the question."))
    q = {"type": tipo, "instructions": domanda.strip()}
    if tipo == "noul":  # true or false
        return q, [tx("Vero", "True"), tx("Falso", "False")]
    righe = [r.strip() for r in righe.splitlines() if r.strip()]
    if not 2 <= len(righe) <= 26:
        raise ValueError(tx("Servono da 2 a 26 opzioni, una per riga.", "Between 2 and 26 options are needed, one per line."))
    if tipo == "score":
        return {**q, "criteria": righe}, righe
    coppie = [(n.strip(), d.strip() or None) for n, _, d in (r.partition(":") for r in righe)]
    nomi = [n for n, _ in coppie]
    if "" in nomi or len(set(nomi)) < len(nomi):
        raise ValueError(tx("Ogni opzione deve avere un nome, diverso dagli altri.", "Every option needs a name, different from the others."))
    return {**q, "criteria": dict(coppie)}, nomi


def decidi(r):
    if not r.get("testo", "").strip():
        raise ValueError(tx("Scrivi il testo da giudicare.", "Write the text to judge."))
    q, nomi = domanda_decisione(r["tipo"], r.get("domanda", ""), r.get("opzioni", ""))
    t = time.perf_counter()
    d = ollama.leggi("/v1/systemone", {"model": r["modello"], "state": r["testo"], "questions": {"d": q}})
    a, uso = d["answers"]["d"], d.get("usage", {})
    p = a.get("probabilities", {})
    valori = [a["noul"], 1 - a["noul"]] if r["tipo"] == "noul" else [p[str(i) if r["tipo"] == "score" else n] for i, n in enumerate(nomi)]
    return {"opzioni": list(zip(nomi, valori)), "confidenza": a.get("confidence"), "punteggio": a.get("score"),
            "letti": uso.get("input_tokens"), "scritti": uso.get("output_tokens"), "ms": round((time.perf_counter() - t) * 1000)}


def coseno(v):
    """Similarity between the first vector and each of the others: 1 = same direction."""
    v = np.asarray(v, dtype=np.float64)
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    return (v[1:] @ v[0]).tolist()


def somiglia(r):
    altri = [x.strip() for x in r.get("altri", "").splitlines() if x.strip()]
    if not r.get("testo", "").strip() or not altri:
        raise ValueError(tx("Servono un testo e almeno un altro da confrontare.", "You need a text and at least one other to compare."))
    if len(altri) > 50:
        raise ValueError(tx("Al massimo 50 testi da confrontare.", "At most 50 texts to compare."))
    t = time.perf_counter()
    d = ollama.leggi("/api/embed", {"model": r["modello"], "input": [r["testo"].strip(), *altri], "truncate": False, "keep_alive": "2m"})
    v = d["embeddings"]
    return {"testi": sorted(zip(altri, coseno(v)), key=lambda x: -x[1]), "numeri": len(v[0]), "inizio": v[0][:6],
            "letti": d.get("prompt_eval_count"), "ms": round((time.perf_counter() - t) * 1000)}


def apri_finestra(url):
    """Dedicated fixed-size Chrome window; without Chrome, a tab in the default browser."""
    misura = os.environ.get("FINESTRA", "1440x900")
    # the page applies the size: if Chrome is already open, --window-size is ignored
    if sys.platform != "darwin" or subprocess.run(["open", "-na", "Google Chrome", "--args", f"--app={url}/#finestra={misura}"],
                                                  capture_output=True).returncode:
        webbrowser.open(url)


if __name__ == "__main__":
    ThreadingHTTPServer.daemon_threads = True
    try:
        s = ThreadingHTTPServer(("127.0.0.1", PORTA), Gestore)
    except OSError:
        sys.exit(f"Port {PORTA} is in use: LLM Anatomy may already be open. Otherwise: PORTA=8421 ./avvia.command")
    print(f"LLM Anatomy at http://127.0.0.1:{PORTA}  (Ctrl+C to quit)")
    if "--no-browser" not in sys.argv:
        threading.Timer(.6, apri_finestra, [f"http://127.0.0.1:{PORTA}"]).start()
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        print("\nClosed.")
