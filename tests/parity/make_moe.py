"""Write a small Qwen3-MoE checkpoint with random weights, to compare the port with transformers.

    python tests/parity/make_moe.py OUTPUT_DIR TOKENIZER_DIR [DTYPE]

One dense layer among the MoE layers, an untied head, two safetensors files, and kv heads != heads, so every path of the
loader and the model runs. TOKENIZER_DIR is any Qwen3 checkpoint; its tokenizer is copied. DTYPE is bfloat16, float16 or float32.
"""

import shutil
import sys
from pathlib import Path

import torch
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

out, tokenizer = Path(sys.argv[1]), Path(sys.argv[2])
torch.manual_seed(7)
config = Qwen3MoeConfig(
    vocab_size=151936, hidden_size=72, intermediate_size=200, num_hidden_layers=4, num_attention_heads=6,
    num_key_value_heads=2, head_dim=20, num_experts=12, num_experts_per_tok=3, moe_intermediate_size=600,
    norm_topk_prob=True, decoder_sparse_step=1, mlp_only_layers=[1], max_position_embeddings=16384,
    rope_theta=1000000.0, tie_word_embeddings=False, initializer_range=0.2, eos_token_id=151645, bos_token_id=151643,
)
model = Qwen3MoeForCausalLM(config).to(getattr(torch, sys.argv[3] if len(sys.argv) > 3 else "bfloat16"))
model.save_pretrained(out, max_shard_size="30MB")
for name in ("tokenizer.json", "tokenizer_config.json"):
    shutil.copy(tokenizer / name, out / name)
print(sorted(p.name for p in out.iterdir()))
