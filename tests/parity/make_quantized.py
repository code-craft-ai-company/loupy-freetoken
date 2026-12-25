"""Write small quantised Qwen3 checkpoints with random weights, each with the float32 checkpoint of the same values.

    python tests/parity/make_quantized.py OUTPUT_DIR TOKENIZER_DIR [KIND]...

For every KIND (all by default, see KINDS) OUTPUT_DIR/KIND is the quantised checkpoint, or OUTPUT_DIR/KIND.gguf (Q5_1 in
several files), and
OUTPUT_DIR/KIND-float has what the reference decoders make of it: the `gguf` package for GGUF, torch's float8_e4m3fn
for FP8 and NVFP4. The codes of NVFP4 are random, so that all of them occur.
"""

import json
import re
import shutil
import sys
from pathlib import Path

import gguf
import numpy as np
import torch
from safetensors.torch import save_file
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

GGUF_KINDS = ["Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q4_K", "Q5_K", "Q6_K"]
KINDS = ["fp8-block", "fp8-tensor", "fp8-row", "nvfp4-nvidia", "nvfp4-redhat", *GGUF_KINDS, "mixed", "plain"]
E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])


def e4m3(codes: torch.Tensor) -> torch.Tensor:
    return codes.view(torch.float8_e4m3fn).to(torch.float32)


def to_e4m3(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(-448, 448).to(torch.float8_e4m3fn)


def fp8(w: torch.Tensor, name: str, kind: str) -> tuple[dict, torch.Tensor]:
    rows, columns = w.shape
    if kind == "fp8-block":
        r, c = -(-rows // 128), -(-columns // 128)
        scale = torch.stack([torch.stack([w[128 * i:128 * i + 128, 128 * j:128 * j + 128].abs().max()
                                          for j in range(c)]) for i in range(r)]) / 448
        spread = scale.repeat_interleave(128, 0)[:rows].repeat_interleave(128, 1)[:, :columns]
        stored = {name + "_scale_inv": scale}
    elif kind == "fp8-tensor":
        spread = w.abs().max() / 448
        stored = {name + "_scale": spread.clone()}
    else:
        # as compressed-tensors has it: a bf16 for each output
        spread = (w.abs().amax(1, keepdim=True) / 448).to(torch.bfloat16)
        stored = {name + "_scale": spread.clone()}
        spread = spread.float()
    codes = to_e4m3(w / spread)
    return {name: codes, **stored}, codes.float() * spread


def nvfp4(w: torch.Tensor, name: str, kind: str) -> tuple[dict, torch.Tensor]:
    rows, columns = w.shape
    # all codes and nearly all scales
    codes = torch.randint(0, 16, (rows, columns), dtype=torch.uint8)
    scale = to_e4m3(torch.rand(rows, columns // 16) ** 3 * 440)
    packed = codes[:, 0::2] | codes[:, 1::2] << 4
    if kind == "nvfp4-nvidia":
        whole = w.abs().max() / 6 / 448
        stored = {name: packed, name + "_scale": scale, name + "_scale_2": whole.clone()}
    else:
        inverse = (448 * 6 / w.abs().max()).reshape(1)
        whole = 1 / inverse
        stored = {name + "_packed": packed, name + "_scale": scale, name + "_global_scale": inverse}
    values = E2M1[codes.long()] * scale.float().repeat_interleave(16, 1) * whole
    return stored, values


def k_blocks(w: np.ndarray, kind: str) -> np.ndarray:
    """Q4_K, Q5_K and Q6_K, which the package only decodes; not as good as llama.cpp's own, but valid."""
    n = len(w)
    halves = lambda v: v.astype(np.float16).reshape(n, 1).view(np.uint8)
    if kind == "Q6_K":
        parts = w.reshape(n, 16, 16)
        scale = np.abs(parts).max(-1) / 31
        d = (scale.max(-1) / 127).astype(np.float16)
        # some of the scales below zero, which the format allows
        s = np.maximum(np.round(scale / d[:, None]), 1).astype(np.int8)
        s[:, ::3] *= -1
        q = np.clip(np.round(parts / (s * d[:, None])[..., None]) + 32, 0, 63).astype(np.uint8).reshape(n, 2, 4, 32)
        low = q & 15
        nibbles = low[:, :, :2] | low[:, :, 2:] << 4
        high = sum((q[:, :, i] >> 4) << 2 * i for i in range(4))
        return np.concatenate([nibbles.reshape(n, 128), high.reshape(n, 64), s.view(np.uint8), halves(d)], 1)
    top = 15 if kind == "Q4_K" else 31
    parts = w.reshape(n, 8, 32)
    least = np.maximum(-parts.min(-1), 0)
    scale = (parts.max(-1) + least) / top
    d, dmin = (scale.max(-1) / 63).astype(np.float16), (least.max(-1) / 63).astype(np.float16)
    s = np.maximum(np.round(scale / d[:, None]), 1).clip(0, 63).astype(np.uint8)
    m = np.round(least / dmin[:, None]).clip(0, 63).astype(np.uint8)
    q = np.round((parts + (m * dmin[:, None])[..., None]) / (s * d[:, None])[..., None]).clip(0, top).astype(np.uint8)
    q = q.reshape(n, 4, 2, 32)
    sixes = [s[:, :4] | (s[:, 4:] >> 4) << 6, m[:, :4] | (m[:, 4:] >> 4) << 6, s[:, 4:] & 15 | (m[:, 4:] & 15) << 4]
    nibbles = (q[:, :, 0] & 15 | (q[:, :, 1] & 15) << 4).reshape(n, 128)
    fifth = [sum((q[:, i // 2, i % 2] >> 4) << i for i in range(8))] if kind == "Q5_K" else []
    return np.concatenate([halves(d), halves(dmin), *sixes, *fifth, nibbles], 1)


def blocks(w: torch.Tensor, kind: str) -> tuple[np.ndarray, torch.Tensor]:
    """Rows of GGUF blocks, and their values."""
    q = gguf.GGMLQuantizationType[kind]
    if kind in ("Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "F16", "BF16", "F32"):
        data = gguf.quants.quantize(w.numpy(), q)
    else:
        data = k_blocks(w.numpy().reshape(-1, 256), kind)
        data = data.reshape(*w.shape[:-1], -1)
    return data, torch.from_numpy(gguf.quants.dequantize(data, q).astype(np.float32).reshape(w.shape).copy())


def gguf_name(name: str) -> str:
    whole = {"model.embed_tokens": "token_embd", "lm_head": "output", "model.norm": "output_norm"}
    stem = name.removesuffix(".weight")
    if stem in whole:
        return whole[stem] + ".weight"
    layer, leaf = re.fullmatch(r"model\.layers\.(\d+)\.(.*)", stem).groups()
    leaves = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
              "self_attn.o_proj": "attn_output", "self_attn.q_norm": "attn_q_norm", "self_attn.k_norm": "attn_k_norm",
              "input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm", "mlp.gate_proj": "ffn_gate",
              "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down", "mlp.gate": "ffn_gate_inp",
              "mlp.experts.gate_proj": "ffn_gate_exps", "mlp.experts.up_proj": "ffn_up_exps",
              "mlp.experts.down_proj": "ffn_down_exps"}
    return f"blk.{layer}.{leaves[leaf]}.weight"


def write_gguf(path: Path, config, tensors: dict, tokenizer: Path) -> None:
    # one of the kinds in several files
    w = gguf.GGUFWriter(path, "qwen3moe", split_max_tensors=20 if path.stem == "Q5_1" else 0)
    w.add_embedding_length(config.hidden_size)
    w.add_block_count(config.num_hidden_layers)
    w.add_head_count(config.num_attention_heads)
    w.add_head_count_kv(config.num_key_value_heads)
    w.add_key_length(config.head_dim)
    w.add_context_length(config.max_position_embeddings)
    w.add_layer_norm_rms_eps(config.rms_norm_eps)
    w.add_rope_freq_base(1000000.0)
    w.add_feed_forward_length(config.intermediate_size)
    w.add_expert_count(config.num_experts)
    w.add_expert_used_count(config.num_experts_per_tok)
    w.add_expert_feed_forward_length(config.moe_intermediate_size)
    j = json.loads((tokenizer / "tokenizer.json").read_text())
    tokens = [f"[PAD{i}]" for i in range(config.vocab_size)]
    kinds = [gguf.TokenType.UNUSED] * config.vocab_size
    for text, i in j["model"]["vocab"].items():
        tokens[i], kinds[i] = text, gguf.TokenType.NORMAL
    for t in j["added_tokens"]:
        tokens[t["id"]] = t["content"]
        kinds[t["id"]] = gguf.TokenType.CONTROL if t["special"] else gguf.TokenType.USER_DEFINED
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("qwen2")
    w.add_token_list(tokens)
    w.add_token_types(kinds)
    w.add_token_merges([m if isinstance(m, str) else " ".join(m) for m in j["model"]["merges"]])
    w.add_eos_token_id(151645)
    w.add_chat_template(json.loads((tokenizer / "tokenizer_config.json").read_text())["chat_template"])
    for name, (data, kind) in tensors.items():
        w.add_tensor(gguf_name(name), data, raw_dtype=gguf.GGMLQuantizationType[kind])
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def make(out: Path, tokenizer: Path, kind: str) -> None:
    torch.manual_seed(7)
    in_gguf = not kind.startswith(("fp8", "nvfp4"))
    # GGUF's larger blocks want rows of 256; the others get shapes that do not fit theirs, as far as they may
    hidden, inner = (256, 512) if in_gguf else (144, 336) if kind.startswith("nvfp4") else (72, 600)
    config = Qwen3MoeConfig(
        vocab_size=151936, hidden_size=hidden, intermediate_size=inner, num_hidden_layers=4, num_attention_heads=8,
        num_key_value_heads=4, head_dim=64 if in_gguf else 20, num_experts=12, num_experts_per_tok=3,
        moe_intermediate_size=inner, norm_topk_prob=True, decoder_sparse_step=1, mlp_only_layers=[],
        max_position_embeddings=2048, rope_theta=1000000.0, tie_word_embeddings=False, initializer_range=0.2,
        eos_token_id=151645, bos_token_id=151643)
    model = Qwen3MoeForCausalLM(config)
    model.save_pretrained(out / (kind + "-float"))
    from safetensors.torch import load_file
    state = load_file(out / (kind + "-float/model.safetensors"))
    values, stored = {}, {}
    for name, w in state.items():
        plain = w.ndim == 1 or name.endswith("mlp.gate.weight")
        if not in_gguf:
            if plain or "embed" in name or name.startswith("lm_head"):
                stored[name] = w.to(torch.bfloat16)
                values[name] = stored[name].float()
            else:
                more, values[name] = (fp8 if kind.startswith("fp8") else nvfp4)(w, name, kind)
                stored.update(more)
            continue
        own = kind
        if kind == "plain":
            own = ["F16", "BF16", "F32"][len(values) % 3]
        elif kind == "mixed":
            # as Q4_K_M: some layers in another type
            layer = int((re.findall(r"layers\.(\d+)", name) or [0])[0])
            own = "Q6_K" if "down_proj" in name and layer % 2 == 0 else "Q5_K" if "lm_head" in name else "Q4_K"
        data, values[name] = (w.numpy(), w) if w.ndim == 1 else blocks(w, own)
        stored[name] = (data, "F32" if w.ndim == 1 else own)
    if in_gguf:
        merged = {}
        for name, (data, own) in stored.items():
            if m := re.fullmatch(r"(.*\.experts)\.(\d+)\.(.*)", name):
                merged.setdefault(f"{m[1]}.{m[3]}", {})[int(m[2])] = (data, own)
            else:
                merged[name] = (data, own)
        for name, v in merged.items():
            if isinstance(v, dict):
                kinds = {own for _, own in v.values()}
                assert len(kinds) == 1 or kind == "plain"
                if kind == "plain":
                    prefix, leaf = name.split(".experts.")
                    own = {"gate_proj.weight": "F16", "up_proj.weight": "BF16", "down_proj.weight": "F32"}[leaf]
                    v = {}
                    for e in range(config.num_experts):
                        full = f"{prefix}.experts.{e}.{leaf}"
                        data, values[full] = blocks(state[full], own)
                        v[e] = (data, own)
                    kinds = {own}
                merged[name] = (np.stack([v[e][0] for e in range(len(v))]), kinds.pop())
        write_gguf(out / (kind + ".gguf"), config, merged, tokenizer)
    else:
        (out / kind).mkdir(exist_ok=True)
        save_file({k: v.contiguous() for k, v in stored.items()}, out / kind / "model.safetensors")
        doc = json.loads((out / (kind + "-float/config.json")).read_text())
        doc["quantization_config"] = {
            "fp8-block": {"quant_method": "fp8", "weight_block_size": [128, 128]},
            "fp8-row": {"quant_method": "compressed-tensors", "format": "float-quantized"},
            "nvfp4-redhat": {"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized"},
        }.get(kind, {"quant_method": "modelopt", "quant_algo": "FP8" if kind == "fp8-tensor" else "NVFP4"})
        (out / kind / "config.json").write_text(json.dumps(doc))
        for name in ("tokenizer.json", "tokenizer_config.json"):
            shutil.copy(tokenizer / name, out / kind / name)
    save_file(values, out / (kind + "-float/model.safetensors"), metadata={"format": "pt"})


if __name__ == "__main__":
    for one in sys.argv[3:] or KINDS:
        make(Path(sys.argv[1]), Path(sys.argv[2]), one)
        print(one, flush=True)
