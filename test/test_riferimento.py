"""Confronta il motore con HuggingFace transformers su modelli minuscoli a pesi casuali.
Serve: pip install torch transformers. Uso: python test/test_riferimento.py
"""
import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import gguf, numpy as np, torch
from transformers import AutoModelForCausalLM, Gemma3TextConfig, GraniteMoeConfig, LlamaConfig, Qwen2Config, Qwen3Config
from motore.pesi import GGUF
from motore.trasformatore import Modello

com = dict(vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=7, num_attention_heads=4,
           num_key_value_heads=2, max_position_embeddings=512, attn_implementation="eager")
R3 = dict(rope_type="llama3", factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0,
          original_max_position_embeddings=64, rope_theta=10000.0)
CASI = {
    "llama": LlamaConfig(**com, tie_word_embeddings=False),
    "llama+rope": LlamaConfig(**com, tie_word_embeddings=True, rope_parameters=R3),
    "qwen2": Qwen2Config(**com, tie_word_embeddings=True),
    "qwen3": Qwen3Config(**com, head_dim=32, tie_word_embeddings=True),
    "gemma3": Gemma3TextConfig(**com, head_dim=32, query_pre_attn_scalar=32, sliding_window=6),
    "granitemoe": GraniteMoeConfig(**com, tie_word_embeddings=True, num_local_experts=8, num_experts_per_tok=3, embedding_multiplier=12.0,
                                   attention_multiplier=0.1, residual_multiplier=0.22, logits_scaling=6.0),
}
NOMI = {"input_layernorm": "attn_norm", "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k",
        "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output", "self_attn.q_norm": "attn_q_norm",
        "self_attn.k_norm": "attn_k_norm", "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up",
        "mlp.down_proj": "ffn_down", "block_sparse_moe.router": "ffn_gate_inp", "post_attention_layernorm": "ffn_norm"}
GEMMA = {"post_attention_layernorm": "post_attention_norm", "pre_feedforward_layernorm": "ffn_norm",
         "post_feedforward_layernorm": "post_ffw_norm"}

for nome, cfg in CASI.items():
    torch.manual_seed(1)
    hf = AutoModelForCausalLM.from_config(cfg).eval()
    for n, p in hf.named_parameters():
        if "norm" in n:
            p.data += torch.randn_like(p) * .2
        else:
            p.data *= 6  # quelli iniziali sono minuscoli: MLP, esperti e attention non conterebbero
    arch = nome.split("+")[0]
    f = tempfile.mktemp(suffix=".gguf")
    w = gguf.GGUFWriter(f, arch)
    hd = getattr(cfg, "head_dim", None) or 16
    w.add_block_count(7); w.add_embedding_length(64); w.add_head_count(4); w.add_head_count_kv(2)
    w.add_key_length(hd); w.add_layer_norm_rms_eps(cfg.rms_norm_eps); w.add_context_length(512)
    w.add_rope_freq_base(1e6 if arch == "gemma3" else 1e4)
    if arch == "gemma3":
        w.add_sliding_window(6)
    if arch == "granitemoe":
        w.add_expert_count(8); w.add_expert_used_count(3); w.add_attention_scale(0.1)
        w.add_embedding_scale(12.0); w.add_residual_scale(0.22); w.add_logit_scale(6.0)
    mappa = NOMI | (GEMMA if arch == "gemma3" else {})
    for n, p in hf.state_dict().items():
        a = p.float().numpy()
        n = n.removeprefix("model.")
        if n == "lm_head.weight":
            if cfg.tie_word_embeddings: continue
            g = "output.weight"
        elif n == "embed_tokens.weight": g = "token_embd.weight"
        elif n == "norm.weight": g = "output_norm.weight"
        else:
            _, i, resto = n.split(".", 2)
            base, suff = resto.rsplit(".", 1)
            if base == "block_sparse_moe.experts":
                for k, x in zip(("gate", "up"), np.split(a, 2, axis=1)) if suff == "gate_up_proj" else [("down", a)]:
                    w.add_tensor(f"blk.{i}.ffn_{k}_exps.weight", np.ascontiguousarray(x))
                continue
            g = f"blk.{i}.{mappa[base]}.{suff}"
            if arch in ("llama", "granitemoe") and base[-6:] in ("q_proj", "k_proj"):  # permutazione del convertitore
                h = 4 if "q_proj" in base else 2
                a = a.reshape(h, 2, a.shape[0] // h // 2, -1).swapaxes(1, 2).reshape(a.shape)
        if arch == "gemma3" and "norm" in g:
            a = a + 1  # come fa il convertitore di Gemma
        w.add_tensor(g, np.ascontiguousarray(a))
    if "rope" in nome:
        inv = hf.model.rotary_emb.inv_freq.numpy()
        w.add_tensor("rope_freqs.weight", (1e4 ** (-np.arange(8) / 8) / inv).astype(np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

    m = Modello(GGUF(f))
    ids = np.random.default_rng(0).integers(0, 300, 40)
    with torch.no_grad():
        o = hf(torch.tensor(ids)[None], output_attentions=True)
    nostro = m.avanti(ids)
    err = np.abs(nostro - o.logits[0, -1].numpy()).max()
    tr = {}
    x = m.embedding(ids)
    for l in range(7):
        x = m.layer(l, x, traccia=tr)
        assert np.abs(tr["pesi"] - o.attentions[l][0].numpy()).max() < 1e-4, (nome, l)
    cache = m.nuova_cache()  # con la KV cache il risultato non deve cambiare
    m.avanti(ids[:30], cache)
    for i in ids[30:]:
        con_cache = m.avanti([i], cache)
    err2 = np.abs(con_cache - nostro).max()
    print(f"{nome:11} logit {nostro.std():.2f}   errore {err:.1e}   con KV cache {err2:.1e}")
    assert max(err, err2) < 1e-3 * nostro.std()  # in proporzione: alcuni modelli hanno logit piccoli
    for pezzo in ("mlp", "attn"):  # il confronto vale solo se ogni pezzo conta davvero nel risultato
        assert np.abs(m.avanti(ids, spenti={f"{l}.{pezzo}" for l in range(7)}) - nostro).max() > .05 * nostro.std()
    os.unlink(f)
print("OK")
