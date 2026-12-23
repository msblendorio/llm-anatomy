"""Ricava l'architettura di un modello da nomi e forme dei suoi tensori e dalla configurazione.

Legge solo le intestazioni dei file, mai i pesi: funziona anche con i modelli che il motore a raggi X
non sa eseguire. Niente e' scritto a mano per un singolo modello: si riconoscono i pezzi dal nome.
"""
from __future__ import annotations

import json
import re
import struct

import numpy as np

from .pesi import GGUF, file_di, pezzi, trova_gguf

EXTRA = re.compile(r"^(v|mm)\.|(^|[._])(mtp|draft|visual|vision|audio|multi_modal|mm_projector|patch_merger)")
STRATO = re.compile(r"(?:^|\.)(?:layers?|blk)\.(\d+)\.(.+)$")
# l'ordine conta: vince la prima riga che riconosce il nome dentro un layer
PARTI = [("memoria", r"^ple\."),
         ("collegamenti", r"hyper_connection|_connection\.|shortcut_moe_reader|^controllers\."),
         ("norm", r"norm"),
         ("esperti", r"expert|_exps|router|ffn_gate_inp|^(mlp\.)?gate\.(weight|bias)$"),
         ("lineare", r"^linear_attn\."),
         ("ssm", r"ssm_|mamba|^mixer\."),
         ("attention", r"attn|attention"),
         ("mlp", r"mlp|ffn")]


def _norme(ha):
    """Dove stanno le normalizzazioni in un blocco. Lo stesso nome cambia senso secondo quelli che ha accanto."""
    dopo_ffn = ha(r"post_feedforward_layernorm|post_ffw_norm|ffn_post_norm")
    pre_ffn = ha(r"pre_feedforward_layernorm|ffn_norm|mlp_norm|moe_pre_norm|^mlp_hyper_connection\..*norm")
    hf = ha(r"^post_attention_(layer)?norm")  # di solito sta prima della MLP; dopo l'attention se la MLP ha le sue
    return {"prima_mix": ha(r"input_layernorm|^attn_norm|^attention_norm|^[qkv]_input_norm|^attn_hyper_connection\..*norm"),
            "dopo_mix": hf and (pre_ffn or dopo_ffn),
            "prima_ffn": pre_ffn or hf and not dopo_ffn, "dopo_ffn": dopo_ffn,
            # stile BERT, come nel 2017: si normalizza dopo la somma
            "somma_mix": ha(r"attn_output_norm|^attention\.output\.LayerNorm"), "somma_ffn": ha(r"layer_output_norm|^output\.LayerNorm")}


def _tensori(nome):
    """-> ({nome: forma vera}, configurazione)."""
    if p := trova_gguf(nome):
        g = GGUF(p)
        a = g.meta.get("general.architecture", "?")
        cfg = {k.removeprefix(a + "."): v for k, v in g.meta.items() if not k.startswith("tokenizer.")}
        return {n: t[0] for n, t in g.tensori.items()}, {**cfg, "model_type": a}
    t, cfg = {}, {}
    for x in pezzi(nome):
        if x.get("name") == "config.json":
            cfg = json.loads(file_di(x).read_text())
        if x.get("mediaType") != "application/vnd.ollama.image.tensor":
            continue
        with open(file_di(x), "rb") as f:
            testa = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        quant = (testa.pop("__metadata__", None) or {}).get("quant_type", "")
        for n, v in testa.items():
            if re.search(r"_(amax|outer_scale_denominator)$", n) or quant and re.search(r"[._](global_scale|scale|biases)$", n):
                continue  # fattori della quantizzazione, non parametri
            forma = list(v["shape"])
            if v["dtype"] == "U32" and forma:  # piu' numeri impacchettati in 32 bit
                forma[-1] *= 32 // (int(re.search(r"\d+$", quant)[0]) if re.search(r"\d+$", quant) else 32)
            t[n] = tuple(forma)
    testo = cfg.get("text_config") or cfg
    return t, {**cfg, **testo, "model_type": cfg.get("model_type") or testo.get("model_type")}


def struttura(nome):
    t, cfg = _tensori(nome)
    if not t:
        raise ValueError(f"Non trovo i pesi di {nome}")
    return analizza(t, cfg)


def analizza(t, cfg):
    def g(*chiavi):  # primo valore presente; "moe.num_experts" entra nei sotto-dizionari
        for k in chiavi:
            v = cfg.get(k)
            if v is None and "." in k:
                a, b = k.split(".", 1)
                v = cfg[a].get(b) if isinstance(cfg.get(a), dict) else None
            if v is not None:
                return v
        return None

    parti, extra, strati, emb, uscita, ignoti = {}, {}, {}, None, False, set()
    # nei GGUF il modulo che prevede piu' token e' numerato come un layer in piu', in coda
    mtp = {s[1] for n in t if (s := STRATO.search(n)) and s[2].startswith("nextn.")}
    for n, forma in t.items():
        quanti = int(np.prod(forma, dtype=np.int64))
        if (x := EXTRA.search(n)) or (s := STRATO.search(n)) and s[1] in mtp:
            k = "futuro" if not x or re.search("mtp|draft", x[0]) else "sensi"
            extra[k] = extra.get(k, 0) + quanti
            continue
        if s := STRATO.search(n):
            i, resto = int(s[1]), s[2]
            k = next((k for k, r in PARTI if re.search(r, resto)), "altro")
            if k == "altro":
                ignoti.add(re.sub(r"\d+", "N", n))
            strati.setdefault(i, {"nomi": [], "par": 0, "forme": {}})
            strati[i]["nomi"].append(resto)
            strati[i]["par"] += quanti
            riga = strati[i]["forme"].setdefault((k, re.sub(r"\d+", "N", resto)), [list(forma), 0])
            riga[1] += 1  # tabelle divise in piu' file: una riga sola
        elif re.search(r"unembed|lm_head|^output\.", n):
            k, uscita = "uscita", True
        elif re.search(r"norm", n):
            k = "norm"
        elif re.search(r"embed|embd|token_types", n):
            k = "embedding"
            if not re.search(r"position|type", n):
                emb = forma
        elif "rope_freqs" in n:
            continue
        else:
            k = "collegamenti"
            if not re.search(r"hyper_connection|attn_res|residual|cross_pass", n):
                ignoti.add(re.sub(r"\d+", "N", n))
        parti[k] = parti.get(k, 0) + quanti
        if s:
            strati[i].setdefault("parti", {}).setdefault(k, 0)
            strati[i]["parti"][k] += quanti

    tipi, locali = g("layer_types") or [], set(g("local_layer_ids") or [])
    gemma = g("model_type") == "gemma3"
    blocchi = []
    for i in sorted(strati):
        s, nomi, p = strati[i], strati[i]["nomi"], strati[i]["parti"]
        ha = lambda r: any(re.search(r, x) for x in nomi)
        mix = ("lineare" if ha(r"^linear_attn\.|attention\.decay|^ssm_beta") or tipi[i:i + 1] == ["linear_attention"]
               else "ssm" if "ssm" in p and "attention" not in p else None if not p.get("attention")
               else "finestra" if i in locali or tipi[i:i + 1] == ["sliding_attention"] or gemma and (i + 1) % 6 else "piena")
        for k in ("attention", "ssm"):
            if mix == "lineare" and k in p:  # stessi prefissi di altri tipi: si riconosce dal layer
                p["lineare"] = p.get("lineare", 0) + p[k]
                parti["lineare"] = parti.get("lineare", 0) + p[k]
                parti[k] -= p.pop(k)
        if "esperti" in p and "mlp" in p:  # pezzi accessori con nome mlp.* dentro un layer a esperti
            parti["esperti"] += p["mlp"]
            parti["mlp"] -= p.pop("mlp")
        q = next((t2[0] for (_, n), t2 in s["forme"].items() if re.search(r"(^|[._])q(_proj)?\.weight$", n)), None)
        teste, hd = g("num_attention_heads", "n_heads", "attention.head_count"), g("head_dim", "attention.key_length")
        doppia = bool(q and hd and isinstance(teste, int) and q[0] == 2 * teste * hd)  # Q e cancello insieme
        b = {"norme": {k: bool(v) for k, v in _norme(ha).items()}, "conv": ha(r"^(linear_attn|attn|attention|self_attn)\..*conv|ssm_conv"),
             "cancello": ha(r"in_proj_z|wo_gate|gate_attn|^attn_gate") or mix in ("piena", "finestra") and (doppia or bool(g("attn_output_gate"))),
             # quali fra Q, K e V passano da una convoluzione: una sola per tutti, o una per ciascuno
             "conv_su": [c for c in "qkv" if ha(r"linear_attn\.conv|ssm_conv") or ha(rf"[._]{c}_s?conv")],
             "conv_vettore": ha(r"^(attn|mlp)_sconv"), "limite_qk": ha(r"q_l2_clip"), "norme_qkv": ha(r"^q_input_norm"),
             "norma_uscita": mix == "lineare" and ha(r"o_norm|linear_attn\.norm|^ssm_norm"),
             "norma_esperti": ha(r"^routed_expert_norm"), "scorciatoia": ha(r"^shortcut_moe_reader"),
             "qk_norm": ha(r"(^|[._])q_norm"), "rete_gate": ha(r"gate_proj|gate_up_proj|ffn_gate(_exps)?\.|w13|w3\."),
             "tensori": [[k, n, f, c] for (k, n), (f, c) in s["forme"].items()], "strati": [i], "mix": mix, "ffn": "esperti" if p.get("esperti") else "mlp" if p.get("mlp") else None,
             "indice": ha(r"indexer"), "memoria": "memoria" in p, "par": s["par"]}
        prima = blocchi[-1] if blocchi else None
        if prima and not mix and prima["mix"] and not prima["ffn"]:  # attention e MLP numerate come layer separati
            prima.update(ffn=b["ffn"], par=prima["par"] + b["par"], strati=prima["strati"] + [i], **{k: b[k] for k in ("rete_gate", "norma_esperti", "scorciatoia")},
                         tensori=prima["tensori"] + b["tensori"], norme={k: v or b["norme"][k] for k, v in prima["norme"].items()})
        else:
            blocchi.append(b)

    ha = lambda r: any(re.search(r, x) for s in strati.values() for x in s["nomi"])
    n_esp, attivi = g("num_experts", "n_routed_experts", "moe.num_experts", "expert_count"), \
        g("num_experts_per_tok", "moe.num_experts_per_tok", "expert_used_count")
    smistati = sum(int(np.prod(f, dtype=np.int64)) for n, f in t.items() if not EXTRA.search(n)
                   and re.search(r"(^|\.)experts\.|_exps\.", n))
    giro = g("loop_config")
    flussi = g("hc_count") or ((g("residual.wide_residual") or {}).get("num_residuals"))
    return {
        "arch": g("model_type"), "V": emb[0] if emb else g("vocab_size"), "d": emb[-1] if emb else None,
        "par": sum(parti.values()), "parti": {k: v for k, v in parti.items() if v}, "extra": extra,
        "ignoti": sorted(ignoti),
        "causale": g("attention.causal") is not False and "bert" not in str(g("model_type")).lower(),
        "norma_emb": any(re.search(r"token_embd_norm|embeddings\.LayerNorm", n) for n in t),
        "norma_finale": any("norm" in n.lower() and not re.search(r"embd|embeddings", n) and not STRATO.search(n) and not EXTRA.search(n) for n in t),
        "pooling": g("pooling_type"),  # solo nei modelli di embedding: 1 media, 2 primo token, 3 ultimo
        "ctx": g("max_position_embeddings", "context_length"), "numerati": (g("num_hidden_layers", "n_layers", "block_count") or len(strati) + len(mtp)) - len(mtp),
        "blocchi": blocchi, "legato": not uscita,
        "giro": {"da": giro["core_start"], "a": giro["core_end"] - 1, "volte": giro["num_passes"]} if giro else None,
        "flussi": flussi,  # con piu' flussi la norm finale puo' stare prima o dopo la loro unione: lo dice la sua misura
        "norma_su_flussi": bool(flussi and emb and any(f == (flussi * emb[-1],) and not STRATO.search(n) and not EXTRA.search(n) for n, f in t.items())), "residuo_attention": any("attn_res" in n for n in t),
        "H": g("num_attention_heads", "n_heads", "attention.head_count"),
        "Hkv": g("num_key_value_heads", "n_kv_heads", "attention.head_count_kv",
                 "num_attention_heads", "n_heads", "attention.head_count"),  # non indicate: una per ogni head di Q
        "hd": g("head_dim", "attention.key_length"),
        "finestra": None if g("use_sliding_window") is False else g("sliding_window_size", "sliding_window", "attention.sliding_window"),
        "scelti": g("indexer_budget", "dsa.topk") if ha("indexer") else None,
        "scala": g("attention.scale"), "scala_emb": g("embedding_scale"), "scala_res": g("residual_scale"),  # fattori fissi (Granite)
        "qk_norm": ha(r"(^|[._])q_norm"), "cancello": any(b["cancello"] for b in blocchi if b["mix"] in ("piena", "finestra")),
        "norm_dopo": any(b["norme"]["dopo_mix"] for b in blocchi), "conv": any(b["conv"] for b in blocchi),
        "norma": "RMSNorm" if g("rms_norm_eps", "attention.layer_norm_rms_epsilon") else
        "LayerNorm" if g("layer_norm_eps", "layer_norm_epsilon", "attention.layer_norm_epsilon") else "Norm",
        "attivazione": g("hidden_act", "hidden_activation", "ffn_type"),
        "posizione": "relativa" if ha("rel_logits") else "nessuna" if g("nope") else "sommata" if any(re.search(r"position_emb", n) for n in t) else "rope"
        if any("rope" in k or "rotary" in k for k in cfg) else None,
        "lineare": {"H": g("linear_num_key_heads", "gdp.n_qk_heads", "ssm.group_count"),
                    "Hv": g("linear_num_value_heads", "gdp.n_v_heads") or (g("ssm.inner_size") or 0) // (g("ssm.state_size") or 1) or None} if ha(r"^linear_attn\.|attention\.decay|^ssm_beta") else None,
        "d_ff": g("intermediate_size", "hidden_dim", "feed_forward_length") if any(b["ffn"] == "mlp" for b in blocchi) else None,
        "esperti": {"n": n_esp, "attivi": attivi, "comune": ha("shared_expert"), "latente": g("moe.expert_latent_dim"), "par": smistati,
                    "d_ff": g("moe_intermediate_size", "moe.expert_hidden_dim", "intermediate_size", "expert_feed_forward_length", "feed_forward_length")} if n_esp and smistati else None,
    }
