"""L'architettura si ricava dai nomi dei tensori: casi inventati, uno per ogni tipo di layer."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from motore.struttura import analizza

L = "model.layers."
s = analizza({
    "model.embed_tokens.weight": (100, 8), "model.norm.weight": (8,),
    L + "0.self_attn.q_proj.weight": (8, 8), L + "0.mlp.up_proj.weight": (16, 8), L + "0.input_layernorm.weight": (8,),
    L + "1.linear_attn.in_proj.weight": (8, 8), L + "1.mlp.experts.w1.weight": (4, 16, 8), L + "1.mlp.gate.weight": (4, 8),
    L + "2.mamba.in_proj.weight": (8, 8),
    L + "3.self_attn.q_proj.weight": (8, 8), L + "4.mlp.up_proj.weight": (16, 8),  # attention e MLP numerate a parte
    L + "5.novita.weight": (3, 3),
    "mtp.layers.0.self_attn.q_proj.weight": (8, 8), "visual.blocks.0.attn.weight": (5,)},
    {"model_type": "prova", "num_experts": 4, "num_experts_per_tok": 1})
assert [(b["mix"], b["ffn"], b["strati"]) for b in s["blocchi"]] == [
    ("piena", "mlp", [0]), ("lineare", "esperti", [1]), ("ssm", None, [2]), ("piena", "mlp", [3, 4]), (None, None, [5])], s["blocchi"]
assert s["ignoti"] == ["model.layers.N.novita.weight"]  # un pezzo sconosciuto si segnala, non si indovina
assert s["extra"] == {"futuro": 64, "sensi": 5} and s["legato"] and s["esperti"]["par"] == 512
assert s["par"] == sum(s["parti"].values()) == 800 + 8 + 64 + 128 + 8 + 64 + 512 + 32 + 64 + 64 + 128 + 9

# le stesse parole indicano posti diversi: Llama, Gemma 3, OLMo 2
norme = lambda *n: [k for k, v in analizza({L + f"0.{x}.weight": (8,) for x in (*n, "self_attn.q_proj", "mlp.up_proj")}, {})["blocchi"][0]["norme"].items() if v]
assert norme("input_layernorm", "post_attention_layernorm") == ["prima_mix", "prima_ffn"]
assert norme("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm") == ["prima_mix", "dopo_mix", "prima_ffn", "dopo_ffn"]
assert norme("post_attention_layernorm", "post_feedforward_layernorm") == ["dopo_mix", "dopo_ffn"]
assert norme("post_attention_norm", "attn_norm") == ["prima_mix", "prima_ffn"]  # GGUF di Qwen3.5
# GGUF di Qwen3.5: attention lineare con nomi ssm_*, cancello dentro Q, modulo MTP numerato come ultimo layer
s = analizza({"blk.0.attn_qkv.weight": (24, 8), "blk.0.attn_gate.weight": (8, 8), "blk.0.ssm_beta.weight": (2, 8), "blk.0.ffn_up.weight": (16, 8),
              "blk.1.attn_q.weight": (16, 8), "blk.1.ffn_up.weight": (16, 8),
              "blk.2.attn_q.weight": (16, 8), "blk.2.nextn.eh_proj.weight": (8, 16)},
             {"attention.head_count": 2, "attention.key_length": 4, "ssm.group_count": 2})
assert [(b["mix"], b["ffn"], b["cancello"]) for b in s["blocchi"]] == [("lineare", "mlp", True), ("piena", "mlp", True)]
assert s["extra"] == {"futuro": 256} and not s["ignoti"] and s["lineare"] == {"H": 2, "Hv": None} and "ssm" not in s["parti"]
# encoder in stile BERT: nessuna maschera, normalizzazione dopo la somma, nessuna norm finale
s = analizza({"token_embd.weight": (50, 8), "token_types.weight": (2, 8), "position_embd.weight": (20, 8), "token_embd_norm.weight": (8,),
              "blk.0.attn_qkv.weight": (24, 8), "blk.0.attn_output_norm.weight": (8,), "blk.0.ffn_up.weight": (16, 8), "blk.0.layer_output_norm.weight": (8,)},
             {"attention.causal": False, "pooling_type": 1})
assert [k for k, v in s["blocchi"][0]["norme"].items() if v] == ["somma_mix", "somma_ffn"] and s["V"] == 50
assert (s["causale"], s["norma_emb"], s["norma_finale"], s["posizione"], s["ignoti"]) == (False, True, False, "sommata", [])
# convoluzione solo su K e V; una sola per tutti quando e' condivisa
conv = lambda *n: analizza({L + f"0.{x}.weight": (8, 8) for x in n}, {})["blocchi"][0]["conv_su"]
assert conv("attn.wq_du", "attn.k_sconv", "attn.v_sconv") == ["k", "v"] and conv("linear_attn.conv1d") == ["q", "k", "v"]
assert conv("attention.wq", "attention.q_conv1d", "attention.k_conv1d", "attention.v_conv1d") == ["q", "k", "v"] and conv("self_attn.q_proj") == []
# router: ogni token accende solo i migliori, i pesi sommano a 1 e l'uscita e' la somma pesata degli esperti
import numpy as np
from motore.trasformatore import Modello, silu
rng = np.random.default_rng(0)
W = {"b.ffn_gate_inp.weight": rng.normal(size=(6, 4)), "b.ffn_gate_exps.weight": rng.normal(size=(6, 5, 4)),
     "b.ffn_up_exps.weight": rng.normal(size=(6, 5, 4)), "b.ffn_down_exps.weight": rng.normal(size=(6, 4, 5))}
finto, h = Modello.__new__(Modello), rng.normal(size=(7, 4))
finto._w, finto.attivi = W, 2
fuori, quote, _ = finto.smista(h, "b.")
G, U, D = (W[f"b.ffn_{k}_exps.weight"] for k in ("gate", "up", "down"))
for t in range(7):
    punti = W["b.ffn_gate_inp.weight"] @ h[t]
    due = np.argsort(-punti)[:2]
    peso = np.exp(punti[due]) / np.exp(punti[due]).sum()
    assert set(np.flatnonzero(quote[t])) == set(due) and np.allclose(quote[t, due], peso)
    assert np.allclose(fuori[t], sum(p * D[e] @ (silu(G[e] @ h[t]) * (U[e] @ h[t])) for e, p in zip(due, peso)))
print("OK")
