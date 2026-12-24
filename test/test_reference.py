"""Compares the engine with HuggingFace transformers on tiny models with random weights.
Needs: pip install torch transformers. Usage: python test/test_reference.py
"""
import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import gguf, numpy as np, torch
from transformers import AutoModelForCausalLM, Gemma3TextConfig, GraniteMoeConfig, LlamaConfig, Qwen2Config, Qwen3Config
from engine.weights import GGUF
from engine.transformer import Model

common = dict(vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=7, num_attention_heads=4,
              num_key_value_heads=2, max_position_embeddings=512, attn_implementation="eager")
R3 = dict(rope_type="llama3", factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0,
          original_max_position_embeddings=64, rope_theta=10000.0)
CASES = {
    "llama": LlamaConfig(**common, tie_word_embeddings=False),
    "llama+rope": LlamaConfig(**common, tie_word_embeddings=True, rope_parameters=R3),
    "qwen2": Qwen2Config(**common, tie_word_embeddings=True),
    "qwen3": Qwen3Config(**common, head_dim=32, tie_word_embeddings=True),
    "gemma3": Gemma3TextConfig(**common, head_dim=32, query_pre_attn_scalar=32, sliding_window=6),
    "granitemoe": GraniteMoeConfig(**common, tie_word_embeddings=True, num_local_experts=8, num_experts_per_tok=3, embedding_multiplier=12.0,
                                   attention_multiplier=0.1, residual_multiplier=0.22, logits_scaling=6.0),
}
NAMES = {"input_layernorm": "attn_norm", "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k",
         "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output", "self_attn.q_norm": "attn_q_norm",
         "self_attn.k_norm": "attn_k_norm", "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up",
         "mlp.down_proj": "ffn_down", "block_sparse_moe.router": "ffn_gate_inp", "post_attention_layernorm": "ffn_norm"}
GEMMA = {"post_attention_layernorm": "post_attention_norm", "pre_feedforward_layernorm": "ffn_norm",
         "post_feedforward_layernorm": "post_ffw_norm"}

for name, cfg in CASES.items():
    torch.manual_seed(1)
    hf = AutoModelForCausalLM.from_config(cfg).eval()
    for n, p in hf.named_parameters():
        if "norm" in n:
            p.data += torch.randn_like(p) * .2
        else:
            p.data *= 6  # the initial ones are tiny: MLP, experts and attention would not count
    arch = name.split("+")[0]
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
    mapping = NAMES | (GEMMA if arch == "gemma3" else {})
    for n, p in hf.state_dict().items():
        a = p.float().numpy()
        n = n.removeprefix("model.")
        if n == "lm_head.weight":
            if cfg.tie_word_embeddings: continue
            g = "output.weight"
        elif n == "embed_tokens.weight": g = "token_embd.weight"
        elif n == "norm.weight": g = "output_norm.weight"
        else:
            _, i, rest = n.split(".", 2)
            base, suff = rest.rsplit(".", 1)
            if base == "block_sparse_moe.experts":
                for k, x in zip(("gate", "up"), np.split(a, 2, axis=1)) if suff == "gate_up_proj" else [("down", a)]:
                    w.add_tensor(f"blk.{i}.ffn_{k}_exps.weight", np.ascontiguousarray(x))
                continue
            g = f"blk.{i}.{mapping[base]}.{suff}"
            if arch in ("llama", "granitemoe") and base[-6:] in ("q_proj", "k_proj"):  # the converter's permutation
                h = 4 if "q_proj" in base else 2
                a = a.reshape(h, 2, a.shape[0] // h // 2, -1).swapaxes(1, 2).reshape(a.shape)
        if arch == "gemma3" and "norm" in g:
            a = a + 1  # as Gemma's converter does
        w.add_tensor(g, np.ascontiguousarray(a))
    if "rope" in name:
        inv = hf.model.rotary_emb.inv_freq.numpy()
        w.add_tensor("rope_freqs.weight", (1e4 ** (-np.arange(8) / 8) / inv).astype(np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

    m = Model(GGUF(f))
    ids = np.random.default_rng(0).integers(0, 300, 40)
    with torch.no_grad():
        o = hf(torch.tensor(ids)[None], output_attentions=True)
    ours = m.forward(ids)
    err = np.abs(ours - o.logits[0, -1].numpy()).max()
    tr = {}
    x = m.embedding(ids)
    for l in range(7):
        x = m.layer(l, x, trace=tr)
        assert np.abs(tr["weights"] - o.attentions[l][0].numpy()).max() < 1e-4, (name, l)
    cache = m.new_cache()  # with the KV cache the result must not change
    m.forward(ids[:30], cache)
    for i in ids[30:]:
        with_cache = m.forward([i], cache)
    err2 = np.abs(with_cache - ours).max()
    print(f"{name:11} logit {ours.std():.2f}   error {err:.1e}   with KV cache {err2:.1e}")
    assert max(err, err2) < 1e-3 * ours.std()  # proportional: some models have small logits
    for piece in ("mlp", "attn"):  # the comparison is valid only if each part really counts in the result
        assert np.abs(m.forward(ids, disabled={f"{l}.{piece}" for l in range(7)}) - ours).max() > .05 * ours.std()
    os.unlink(f)
print("OK")
