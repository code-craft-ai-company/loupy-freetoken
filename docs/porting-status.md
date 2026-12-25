# Porting status

Upstream is FreeToken 0.2.5, commit 7406070.

## Ported

| Part | How far |
| --- | --- |
| Models | Qwen3 and Qwen3-MoE, weights in bf16, float16 or float32 |
| Expert offloading | one unified LRU pool; the store is the disk and the slots are main memory |
| KV cache | paged, with reuse of common prefixes |
| Sampling | greedy, temperature, top-k, top-p, seed, stop strings |
| Server | `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`; streaming, reasoning content, usage |
| Chat templates | the checkpoint's own; tool calls and results in the history are rendered |
| Command line | `ft serve`, `ft generate` |

## Not ported

- **GPU**: the CUDA, ROCm and Triton kernels, attention backends, more than one GPU, hybrid CPU and GPU placement.
  Loup 1.36.1 has no GPU target.
- **Quantised weights**: FP8, NVFP4, W4A16, GGUF.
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

Python with `torch`, `transformers` and `jinja2` is used by the tests only, as the reference to compare with.
