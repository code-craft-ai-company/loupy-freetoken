# Porting status

Upstream is FreeToken 0.2.5, commit 7406070.

## Ported

| Part | How far |
| --- | --- |
| Models | Qwen3 and Qwen3-MoE, weights in bf16, float16 or float32 |
| Quantised weights | FP8 and NVFP4 in safetensors; GGUF files with Q4_0, Q4_1, Q4_K, Q5_0, Q5_1, Q5_K, Q6_K, Q8_0: see below |
| Expert offloading | one LRU pool, or one for each format that experts are stored in; the store is the disk and the slots are main memory |
| KV cache | paged, with reuse of common prefixes |
| Sampling | greedy, temperature, top-k, top-p, seed, stop strings |
| Server | `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`; streaming, reasoning content, usage |
| Chat templates | the checkpoint's own; tool calls and results in the history are rendered |
| Command line | `ft serve`, `ft generate` |

### Quantised weights

| Format | How it is recognised | Scales |
| --- | --- | --- |
| FP8 | tensors of the type `F8_E4M3` | one for the matrix, for each output, or for each 128 x 128 |
| NVFP4 | `weight` or `weight_packed` of the type `U8` | one for 16 inputs, and one for the matrix |
| GGUF | `--model` names a `.gguf` file, of a split model the first | as the type has them |

The published files that were run: Qwen3-0.6B-FP8 by Qwen, Qwen3-0.6B in Q4_1, Q4_K_M, Q5_K_M, Q6_K and Q8_0 by
Unsloth, and Qwen3-30B-A3B in Q4_K_M by Qwen and in NVFP4 by NVIDIA. The small ones give the tokens that PyTorch gives
with the same weights in float32; the two of 30B were only run, since that reference does not fit in the memory here.
Red Hat's layout of NVFP4 and the other types were tested with small checkpoints made for it.

The weights are used at their exact values; activations stay in float32. Upstream's GPU kernels round the activations
of FP8 and NVFP4 models to 8 or 4 bits as well, so its answers can differ slightly.

A GGUF file has to have the architecture `qwen3` or `qwen3moe` and Qwen's tokenizer. The configuration, the tokenizer,
the chat template, the stop tokens and the recommended sampling are read from it.

## Not ported

- **GPU**: the CUDA, ROCm and Triton kernels, attention backends, more than one GPU, hybrid CPU and GPU placement.
  Loup 1.36.1 has no GPU target.
- **Other quantised weights**: W4A16, and in GGUF files Q2_K, Q3_K, the IQ types and files that need
  `prism.hadamard` tensors.
- **Other models**: DeepSeek, GLM, gpt-oss, MiniMax, Gemma, Llama, Mistral, Qwen2, Qwen3.5, the vision models and the
  rest of upstream's `models`. An unknown architecture is refused when it is loaded.
- **Batching**: requests are served one after another. A client that leaves is noticed while tokens are generated, not
  while its prompt is read.
- **Tool calls in answers**: requests with `tools` are refused, since the parsers of upstream's `server` are not here.
- **Protocols**: Anthropic Messages and OpenAI Responses.
- **Speculative decoding, structured output, log probabilities, several choices.**
- **Tools**: the shell, the daemon and its control command, benchmarks, downloading models.

## Dependencies

`ft` links the C library, its maths library and Loup's own runtime, nothing else.

| Upstream package | Here |
| --- | --- |
| `safetensors` | ported: `models/safetensors.lphc` |
| `gguf` (a copy in `third_party`) | reading ported: `models/gguf.lphc`, `kernel/quant.lphc`; not writing |
| `transformers`, `tokenizers` | ported as far as used: BPE with Qwen's split pattern, NFC, chat template variables |
| `jinja2` (through `transformers`) | ported: `jinja/` |
| `fastapi`, `uvicorn`, `pydantic` | ported as far as used: `server/`, `utils/json.lphc` |
| `torch`, `numpy`, `einops` | ported as far as CPU inference of Qwen3 needs: `kernel/`, `models/` |
| `flashlib` (LRU admission on the GPU) | its policy: `moe/expert_cache.lphc` |
| `msgpack`, `pyzmq`, `filelock` | not needed: one process |
| `tqdm`, `prompt_toolkit` | not ported, with the shell and progress bars |
| `huggingface_hub`, `modelscope` | not ported: they need TLS; download a checkpoint first |
| `pillow`, `torchvision` | not ported, with the vision models |
| `openai`, `partial-json-parser` | not ported, with the shell, the Responses protocol and tool calls |
| `cuda-*`, `apache-tvm-ffi`, `triton`, `flashinfer`, `sglang-kernel` | not ported, with the GPU |

Python with `torch`, `transformers`, `gguf` and `jinja2` is used by the tests only, as the reference to compare with.
