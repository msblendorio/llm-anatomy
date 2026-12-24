"""Derives a model's architecture from the names and shapes of its tensors and from its configuration.

Reads only the file headers, never the weights: it also works with models the X-ray engine
cannot run. Nothing is hard-coded for a single model: parts are recognized by name.
"""
from __future__ import annotations

import json
import re
import struct

import numpy as np

from . import tx
from .weights import GGUF, file_of, pieces, find_gguf

EXTRA = re.compile(r"^(v|mm)\.|(^|[._])(mtp|draft|visual|vision|audio|multi_modal|mm_projector|patch_merger)")
LAYER_RE = re.compile(r"(?:^|\.)(?:layers?|blk)\.(\d+)\.(.+)$")
# order matters: the first row that recognizes the name inside a layer wins
PARTS = [("memory", r"^ple\."),
         ("links", r"hyper_connection|_connection\.|shortcut_moe_reader|^controllers\."),
         ("norm", r"norm"),
         ("experts", r"expert|_exps|router|ffn_gate_inp|^(mlp\.)?gate\.(weight|bias)$"),
         ("linear", r"^linear_attn\."),
         ("ssm", r"ssm_|mamba|^mixer\."),
         ("attention", r"attn|attention"),
         ("mlp", r"mlp|ffn")]


def _norms(has):
    """Where the normalizations are in a block. The same name changes meaning depending on its neighbors."""
    after_ffn = has(r"post_feedforward_layernorm|post_ffw_norm|ffn_post_norm")
    pre_ffn = has(r"pre_feedforward_layernorm|ffn_norm|mlp_norm|moe_pre_norm|^mlp_hyper_connection\..*norm")
    hf = has(r"^post_attention_(layer)?norm")  # usually before the MLP; after the attention if the MLP has its own
    return {"before_mix": has(r"input_layernorm|^attn_norm|^attention_norm|^[qkv]_input_norm|^attn_hyper_connection\..*norm"),
            "after_mix": hf and (pre_ffn or after_ffn),
            "before_ffn": pre_ffn or hf and not after_ffn, "after_ffn": after_ffn,
            # BERT style, as in 2017: normalize after the sum
            "after_sum_mix": has(r"attn_output_norm|^attention\.output\.LayerNorm"), "after_sum_ffn": has(r"layer_output_norm|^output\.LayerNorm")}


def _tensors(name):
    """-> ({name: true shape}, configuration)."""
    if p := find_gguf(name):
        g = GGUF(p)
        a = g.meta.get("general.architecture", "?")
        cfg = {k.removeprefix(a + "."): v for k, v in g.meta.items() if not k.startswith("tokenizer.")}
        return {n: t[0] for n, t in g.tensors.items()}, {**cfg, "model_type": a}
    t, cfg = {}, {}
    for x in pieces(name):
        if x.get("name") == "config.json":
            cfg = json.loads(file_of(x).read_text("utf-8"))
        if x.get("mediaType") != "application/vnd.ollama.image.tensor":
            continue
        with open(file_of(x), "rb") as f:
            header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        quant = (header.pop("__metadata__", None) or {}).get("quant_type", "")
        for n, v in header.items():
            if re.search(r"_(amax|outer_scale_denominator)$", n) or quant and re.search(r"[._](global_scale|scale|biases)$", n):
                continue  # quantization factors, not parameters
            shape = list(v["shape"])
            if v["dtype"] == "U32" and shape:  # several numbers packed in 32 bits
                shape[-1] *= 32 // (int(re.search(r"\d+$", quant)[0]) if re.search(r"\d+$", quant) else 32)
            t[n] = tuple(shape)
    text = cfg.get("text_config") or cfg
    return t, {**cfg, **text, "model_type": cfg.get("model_type") or text.get("model_type")}


def structure(name):
    t, cfg = _tensors(name)
    if not t:
        raise ValueError(tx(f"Non trovo i pesi di {name}", f"Cannot find the weights of {name}"))
    return analyze(t, cfg)


def analyze(t, cfg):
    def g(*keys):  # first value present; "moe.num_experts" goes into the sub-dictionaries
        for k in keys:
            v = cfg.get(k)
            if v is None and "." in k:
                a, b = k.split(".", 1)
                v = cfg[a].get(b) if isinstance(cfg.get(a), dict) else None
            if v is not None:
                return v
        return None

    parts, extra, layers, emb, output, unknown = {}, {}, {}, None, False, set()
    # in GGUF files the module that predicts several tokens is numbered as an extra layer at the end
    mtp = {s[1] for n in t if (s := LAYER_RE.search(n)) and s[2].startswith("nextn.")}
    for n, shape in t.items():
        count = int(np.prod(shape, dtype=np.int64))
        if (x := EXTRA.search(n)) or (s := LAYER_RE.search(n)) and s[1] in mtp:
            k = "future" if not x or re.search("mtp|draft", x[0]) else "media"
            extra[k] = extra.get(k, 0) + count
            continue
        if s := LAYER_RE.search(n):
            i, rest = int(s[1]), s[2]
            k = next((k for k, r in PARTS if re.search(r, rest)), "other")
            if k == "other":
                unknown.add(re.sub(r"\d+", "N", n))
            layers.setdefault(i, {"names": [], "par": 0, "shapes": {}})
            layers[i]["names"].append(rest)
            layers[i]["par"] += count
            row = layers[i]["shapes"].setdefault((k, re.sub(r"\d+", "N", rest)), [list(shape), 0])
            row[1] += 1  # tables split across several files: a single row
        elif re.search(r"unembed|lm_head|^output\.", n):
            k, output = "output", True
        elif re.search(r"norm", n):
            k = "norm"
        elif re.search(r"embed|embd|token_types", n):
            k = "embedding"
            if not re.search(r"position|type", n):
                emb = shape
        elif "rope_freqs" in n:
            continue
        else:
            k = "links"
            if not re.search(r"hyper_connection|attn_res|residual|cross_pass", n):
                unknown.add(re.sub(r"\d+", "N", n))
        parts[k] = parts.get(k, 0) + count
        if s:
            layers[i].setdefault("parts", {}).setdefault(k, 0)
            layers[i]["parts"][k] += count

    kinds, local = g("layer_types") or [], set(g("local_layer_ids") or [])
    gemma = g("model_type") == "gemma3"
    blocks = []
    for i in sorted(layers):
        s, names, p = layers[i], layers[i]["names"], layers[i]["parts"]
        has = lambda r: any(re.search(r, x) for x in names)
        mix = ("linear" if has(r"^linear_attn\.|attention\.decay|^ssm_beta") or kinds[i:i + 1] == ["linear_attention"]
               else "ssm" if "ssm" in p and "attention" not in p else None if not p.get("attention")
               else "window" if i in local or kinds[i:i + 1] == ["sliding_attention"] or gemma and (i + 1) % 6 else "full")
        for k in ("attention", "ssm"):
            if mix == "linear" and k in p:  # same prefixes as other types: recognized from the layer
                p["linear"] = p.get("linear", 0) + p[k]
                parts["linear"] = parts.get("linear", 0) + p[k]
                parts[k] -= p.pop(k)
        if "experts" in p and "mlp" in p:  # accessory parts named mlp.* inside an expert layer
            parts["experts"] += p["mlp"]
            parts["mlp"] -= p.pop("mlp")
        q = next((t2[0] for (_, n), t2 in s["shapes"].items() if re.search(r"(^|[._])q(_proj)?\.weight$", n)), None)
        heads, hd = g("num_attention_heads", "n_heads", "attention.head_count"), g("head_dim", "attention.key_length")
        double = bool(q and hd and isinstance(heads, int) and q[0] == 2 * heads * hd)  # Q and gate together
        b = {"norms": {k: bool(v) for k, v in _norms(has).items()}, "conv": has(r"^(linear_attn|attn|attention|self_attn)\..*conv|ssm_conv"),
             "has_gate": has(r"in_proj_z|wo_gate|gate_attn|^attn_gate") or mix in ("full", "window") and (double or bool(g("attn_output_gate"))),
             # which of Q, K and V go through a convolution: one for all, or one for each
             "conv_on": [c for c in "qkv" if has(r"linear_attn\.conv|ssm_conv") or has(rf"[._]{c}_s?conv")],
             "conv_vector": has(r"^(attn|mlp)_sconv"), "qk_limit": has(r"q_l2_clip"), "qkv_norms": has(r"^q_input_norm"),
             "out_norm": mix == "linear" and has(r"o_norm|linear_attn\.norm|^ssm_norm"),
             "expert_norm": has(r"^routed_expert_norm"), "shortcut": has(r"^shortcut_moe_reader"),
             "qk_norm": has(r"(^|[._])q_norm"), "gated_net": has(r"gate_proj|gate_up_proj|ffn_gate(_exps)?\.|w13|w3\."),
             "tensors": [[k, n, f, c] for (k, n), (f, c) in s["shapes"].items()], "layers": [i], "mix": mix, "ffn": "experts" if p.get("experts") else "mlp" if p.get("mlp") else None,
             "has_index": has(r"indexer"), "memory": "memory" in p, "par": s["par"]}
        before = blocks[-1] if blocks else None
        if before and not mix and before["mix"] and not before["ffn"]:  # attention and MLP numbered as separate layers
            before.update(ffn=b["ffn"], par=before["par"] + b["par"], layers=before["layers"] + [i], **{k: b[k] for k in ("gated_net", "expert_norm", "shortcut")},
                          tensors=before["tensors"] + b["tensors"], norms={k: v or b["norms"][k] for k, v in before["norms"].items()})
        else:
            blocks.append(b)

    has = lambda r: any(re.search(r, x) for s in layers.values() for x in s["names"])
    n_experts, active = g("num_experts", "n_routed_experts", "moe.num_experts", "expert_count"), \
        g("num_experts_per_tok", "moe.num_experts_per_tok", "expert_used_count")
    dispatched = sum(int(np.prod(f, dtype=np.int64)) for n, f in t.items() if not EXTRA.search(n)
                     and re.search(r"(^|\.)experts\.|_exps\.", n))
    loop = g("loop_config")
    streams = g("hc_count") or ((g("residual.wide_residual") or {}).get("num_residuals"))
    return {
        "arch": g("model_type"), "V": emb[0] if emb else g("vocab_size"), "d": emb[-1] if emb else None,
        "par": sum(parts.values()), "parts": {k: v for k, v in parts.items() if v}, "extra": extra,
        "unknown": sorted(unknown),
        "causal": g("attention.causal") is not False and "bert" not in str(g("model_type")).lower(),
        "norm_emb": any(re.search(r"token_embd_norm|embeddings\.LayerNorm", n) for n in t),
        "final_norm": any("norm" in n.lower() and not re.search(r"embd|embeddings", n) and not LAYER_RE.search(n) and not EXTRA.search(n) for n in t),
        "pooling": g("pooling_type"),  # only in embedding models: 1 mean, 2 first token, 3 last
        "ctx": g("max_position_embeddings", "context_length"), "numbered": (g("num_hidden_layers", "n_layers", "block_count") or len(layers) + len(mtp)) - len(mtp),
        "blocks": blocks, "tied": not output,
        "loop": {"from": loop["core_start"], "to": loop["core_end"] - 1, "times": loop["num_passes"]} if loop else None,
        "streams": streams,  # with several streams the final norm can sit before or after their merge: its size tells which
        "norm_on_streams": bool(streams and emb and any(f == (streams * emb[-1],) and not LAYER_RE.search(n) and not EXTRA.search(n) for n, f in t.items())), "residual_attention": any("attn_res" in n for n in t),
        "H": g("num_attention_heads", "n_heads", "attention.head_count"),
        "Hkv": g("num_key_value_heads", "n_kv_heads", "attention.head_count_kv",
                 "num_attention_heads", "n_heads", "attention.head_count"),  # not stated: one for each Q head
        "hd": g("head_dim", "attention.key_length"),
        "window": None if g("use_sliding_window") is False else g("sliding_window_size", "sliding_window", "attention.sliding_window"),
        "chosen": g("indexer_budget", "dsa.topk") if has("indexer") else None,
        "scale": g("attention.scale"), "emb_scale": g("embedding_scale"), "res_scale": g("residual_scale"),  # fixed factors (Granite)
        "qk_norm": has(r"(^|[._])q_norm"), "has_gate": any(b["has_gate"] for b in blocks if b["mix"] in ("full", "window")),
        "post_norm": any(b["norms"]["after_mix"] for b in blocks), "conv": any(b["conv"] for b in blocks),
        "norm_type": "RMSNorm" if g("rms_norm_eps", "attention.layer_norm_rms_epsilon") else
        "LayerNorm" if g("layer_norm_eps", "layer_norm_epsilon", "attention.layer_norm_epsilon") else "Norm",
        "activation": g("hidden_act", "hidden_activation", "ffn_type"),
        "position": "relative" if has("rel_logits") else "none" if g("nope") else "added" if any(re.search(r"position_emb", n) for n in t) else "rope"
        if any("rope" in k or "rotary" in k for k in cfg) else None,
        "linear": {"H": g("linear_num_key_heads", "gdp.n_qk_heads", "ssm.group_count"),
                   "Hv": g("linear_num_value_heads", "gdp.n_v_heads") or (g("ssm.inner_size") or 0) // (g("ssm.state_size") or 1) or None} if has(r"^linear_attn\.|attention\.decay|^ssm_beta") else None,
        "d_ff": g("intermediate_size", "hidden_dim", "feed_forward_length") if any(b["ffn"] == "mlp" for b in blocks) else None,
        "experts": {"n": n_experts, "active": active, "shared": has("shared_expert"), "latent": g("moe.expert_latent_dim"), "par": dispatched,
                    "d_ff": g("moe_intermediate_size", "moe.expert_hidden_dim", "intermediate_size", "expert_feed_forward_length", "feed_forward_length")} if n_experts and dispatched else None,
    }
