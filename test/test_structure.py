"""The architecture is derived from the tensor names: made-up cases, one for each type of layer."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from engine.structure import analyze

L = "model.layers."
s = analyze({
    "model.embed_tokens.weight": (100, 8), "model.norm.weight": (8,),
    L + "0.self_attn.q_proj.weight": (8, 8), L + "0.mlp.up_proj.weight": (16, 8), L + "0.input_layernorm.weight": (8,),
    L + "1.linear_attn.in_proj.weight": (8, 8), L + "1.mlp.experts.w1.weight": (4, 16, 8), L + "1.mlp.gate.weight": (4, 8),
    L + "2.mamba.in_proj.weight": (8, 8),
    L + "3.self_attn.q_proj.weight": (8, 8), L + "4.mlp.up_proj.weight": (16, 8),  # attention and MLP numbered separately
    L + "5.novita.weight": (3, 3),
    "mtp.layers.0.self_attn.q_proj.weight": (8, 8), "visual.blocks.0.attn.weight": (5,)},
    {"model_type": "sample", "num_experts": 4, "num_experts_per_tok": 1})
assert [(b["mix"], b["ffn"], b["layers"]) for b in s["blocks"]] == [
    ("full", "mlp", [0]), ("linear", "experts", [1]), ("ssm", None, [2]), ("full", "mlp", [3, 4]), (None, None, [5])], s["blocks"]
assert s["unknown"] == ["model.layers.N.novita.weight"]  # an unknown part is flagged, not guessed
assert s["extra"] == {"future": 64, "media": 5} and s["tied"] and s["experts"]["par"] == 512
assert s["par"] == sum(s["parts"].values()) == 800 + 8 + 64 + 128 + 8 + 64 + 512 + 32 + 64 + 64 + 128 + 9

# the same words mean different places: Llama, Gemma 3, OLMo 2
norms = lambda *n: [k for k, v in analyze({L + f"0.{x}.weight": (8,) for x in (*n, "self_attn.q_proj", "mlp.up_proj")}, {})["blocks"][0]["norms"].items() if v]
assert norms("input_layernorm", "post_attention_layernorm") == ["before_mix", "before_ffn"]
assert norms("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm") == ["before_mix", "after_mix", "before_ffn", "after_ffn"]
assert norms("post_attention_layernorm", "post_feedforward_layernorm") == ["after_mix", "after_ffn"]
assert norms("post_attention_norm", "attn_norm") == ["before_mix", "before_ffn"]  # Qwen3.5 GGUF
# Qwen3.5 GGUF: linear attention with ssm_* names, gate inside Q, MTP module numbered as the last layer
s = analyze({"blk.0.attn_qkv.weight": (24, 8), "blk.0.attn_gate.weight": (8, 8), "blk.0.ssm_beta.weight": (2, 8), "blk.0.ffn_up.weight": (16, 8),
             "blk.1.attn_q.weight": (16, 8), "blk.1.ffn_up.weight": (16, 8),
             "blk.2.attn_q.weight": (16, 8), "blk.2.nextn.eh_proj.weight": (8, 16)},
            {"attention.head_count": 2, "attention.key_length": 4, "ssm.group_count": 2})
assert [(b["mix"], b["ffn"], b["has_gate"]) for b in s["blocks"]] == [("linear", "mlp", True), ("full", "mlp", True)]
assert s["extra"] == {"future": 256} and not s["unknown"] and s["linear"] == {"H": 2, "Hv": None} and "ssm" not in s["parts"]
# BERT-style encoder: no mask, normalization after the sum, no final norm
s = analyze({"token_embd.weight": (50, 8), "token_types.weight": (2, 8), "position_embd.weight": (20, 8), "token_embd_norm.weight": (8,),
             "blk.0.attn_qkv.weight": (24, 8), "blk.0.attn_output_norm.weight": (8,), "blk.0.ffn_up.weight": (16, 8), "blk.0.layer_output_norm.weight": (8,)},
            {"attention.causal": False, "pooling_type": 1})
assert [k for k, v in s["blocks"][0]["norms"].items() if v] == ["after_sum_mix", "after_sum_ffn"] and s["V"] == 50
assert (s["causal"], s["norm_emb"], s["final_norm"], s["position"], s["unknown"]) == (False, True, False, "added", [])
# convolution only on K and V; a single one for all when shared
conv = lambda *n: analyze({L + f"0.{x}.weight": (8, 8) for x in n}, {})["blocks"][0]["conv_on"]
assert conv("attn.wq_du", "attn.k_sconv", "attn.v_sconv") == ["k", "v"] and conv("linear_attn.conv1d") == ["q", "k", "v"]
assert conv("attention.wq", "attention.q_conv1d", "attention.k_conv1d", "attention.v_conv1d") == ["q", "k", "v"] and conv("self_attn.q_proj") == []
# router: each token turns on only the best ones, weights sum to 1 and the output is the weighted sum of the experts
import numpy as np
from engine.transformer import Model, silu
rng = np.random.default_rng(0)
W = {"b.ffn_gate_inp.weight": rng.normal(size=(6, 4)), "b.ffn_gate_exps.weight": rng.normal(size=(6, 5, 4)),
     "b.ffn_up_exps.weight": rng.normal(size=(6, 5, 4)), "b.ffn_down_exps.weight": rng.normal(size=(6, 4, 5))}
fake, h = Model.__new__(Model), rng.normal(size=(7, 4))
fake._w, fake.active = W, 2
out, shares, _ = fake.dispatch(h, "b.")
G, U, D = (W[f"b.ffn_{k}_exps.weight"] for k in ("gate", "up", "down"))
for t in range(7):
    scores = W["b.ffn_gate_inp.weight"] @ h[t]
    two = np.argsort(-scores)[:2]
    weight = np.exp(scores[two]) / np.exp(scores[two]).sum()
    assert set(np.flatnonzero(shares[t])) == set(two) and np.allclose(shares[t, two], weight)
    assert np.allclose(out[t], sum(p * D[e] @ (silu(G[e] @ h[t]) * (U[e] @ h[t])) for e, p in zip(two, weight)))
print("OK")
