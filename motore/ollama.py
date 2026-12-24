"""Talks to Ollama through its API: model list and generation with logprobs.

Ollama returns at most the 20 most likely tokens, with their probability at temperature 1,
and nothing of what happens inside the model.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from . import tx


def _base():
    h = os.environ.get("OLLAMA_HOST", "").strip() or "127.0.0.1:11434"
    if "://" not in h:
        h = "http://" + h
    schema, resto = h.split("://", 1)
    resto = resto.rstrip("/").replace("0.0.0.0", "127.0.0.1")
    if ":" not in resto:
        resto += ":11434"
    return f"{schema}://{resto}"


BASE = _base()


def chiama(percorso, corpo=None, timeout=300):
    dati = json.dumps(corpo).encode() if corpo is not None else None
    r = urllib.request.Request(BASE + percorso, dati, {"Content-Type": "application/json"})
    try:
        return urllib.request.urlopen(r, timeout=timeout)
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read()).get("error", "")
        except ValueError:
            msg = ""
        raise RuntimeError(f"Ollama: {msg or e}") from None
    except (urllib.error.URLError, OSError):
        raise RuntimeError(tx(f"Ollama non risponde su {BASE}. Aprilo e riprova.", f"Ollama is not responding at {BASE}. Open it and try again.")) from None


def leggi(percorso, corpo=None, timeout=300):
    with chiama(percorso, corpo, timeout) as r:
        return json.loads(r.read())


def _pezzo(v):
    return bytes(v["bytes"]).decode("utf-8", "replace") if v.get("bytes") else v["token"]


def genera(modello, modo, domanda, risposta, conf, n):
    """Yields for each token (text, logprob, [(text, logprob) of the top 20])."""
    opz = {"num_predict": n, "temperature": conf.get("temp", 1), "top_k": int(conf.get("top_k", 0)),
           "top_p": conf.get("top_p", 1), "min_p": conf.get("min_p", 0),
           "repeat_penalty": conf.get("rep", 1), "seed": int(conf.get("seed", 0))}
    corpo = {"model": modello, "stream": True, "logprobs": True, "top_logprobs": 20, "options": opz}
    if modo == "libero":
        via, corpo = "/api/generate", {**corpo, "raw": True, "prompt": domanda + risposta}
    else:
        msg = [{"role": "user", "content": domanda}]
        if risposta:
            msg.append({"role": "assistant", "content": risposta})
        via, corpo = "/api/chat", {**corpo, "messages": msg, "think": False}
    with chiama(via, corpo) as r:
        for riga in r:
            d = json.loads(riga)
            if d.get("error"):
                raise RuntimeError("Ollama: " + d["error"])
            for t in d.get("logprobs") or []:
                yield _pezzo(t), t["logprob"], [(_pezzo(x), x["logprob"]) for x in t.get("top_logprobs") or []]
