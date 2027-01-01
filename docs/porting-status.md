# Porting status

Upstream is FreeToken 0.2.5, commit 7406070.

## Ported

| Part | How far |
| --- | --- |
| Models | Qwen3 and Qwen3-MoE, weights in bf16, float16 or float32 |
| Quantised weights | FP8 and NVFP4 in safetensors; GGUF files with Q4_0, Q4_1, Q4_K, Q5_0, Q5_1, Q5_K, Q6_K, Q8_0: see below |
| Expert offloading | one pool, or one for each format that experts are stored in; the store is the disk and the slots are main memory |
| KV cache | paged, with reuse of common prefixes |
| Sampling | greedy, temperature, top-k, top-p, seed, stop strings |
| Server | `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`; streaming, reasoning content, usage |
| Anthropic's protocol | `/v1/messages`, whole and streamed, and `/v1/messages/count_tokens`: see below |
| Tool calls | `tools` and `tool_choice`, in the formats of Qwen3 and Qwen3-Coder, whole and streamed: see below |
| Chat templates | the checkpoint's own; tool calls and results in the history are rendered |
| Command line | `ft serve`, `ft generate` |

### Quantised weights

| Format | How it is recognised | Scales |
| --- | --- | --- |
| FP8 | tensors of the type `F8_E4M3` | one for the matrix, for each output, or for each 128 x 128 |
| NVFP4 | `weight` or `weight_packed` of the type `U8` | one for 16 inputs, and one for the matrix |
| GGUF | `--model` names a `.gguf` file, of a split model the first | as the type has them |

The published files that were run: Qwen3-0.6B-FP8 by Qwen, Qwen3-0.6B in Q4_1, Q4_K_M, Q5_K_M, Q6_K and Q8_0 by
Unsloth, Qwen3-30B-A3B in Q4_K_M by Qwen and in NVFP4 by NVIDIA, and
Qwen3-Coder-30B-A3B-Instruct in Q4_K_M by Unsloth. The small ones give the tokens that PyTorch gives
with the same weights in float32; the three of 30B were only run, since that reference does not fit in the memory here.
Red Hat's layout of NVFP4 and the other types were tested with small checkpoints made for it.

The weights are used at their exact values; activations stay in float32. Upstream's GPU kernels round the activations
of FP8 and NVFP4 models to 8 or 4 bits as well, so its answers can differ slightly.

A GGUF file has to have the architecture `qwen3` or `qwen3moe` and Qwen's tokenizer. The configuration, the tokenizer,
the chat template, the stop tokens and the recommended sampling are read from it.

### Tool calls

The chat template decides the format: one that mentions `<function=` asks for the XML of Qwen3-Coder, any other for
Qwen3's JSON. `tests/parity/tools.py` compares the calls with those of upstream's parser for whole answers.
Qwen3-Coder-30B-A3B-Instruct in Q4_K_M by Unsloth was run with tools: single and parallel calls, code, numbers, lists and
objects as arguments, and a loop of six turns in which it read, corrected and tested a small Python project. In a file
of 4,500 and of 13,000 tokens it found three planted functions, at the start, in the middle and at the end, and edited one.

- `tool_choice` may be `none`, `auto`, or a function, which is then the only one that the model is told about.
  `required` and a function force a call, which upstream does not do: see "Answers that must fit".
- With `auto`, unless a function is `strict`, the arguments are not checked against the schema, and a call of a function
  that is not in `tools` is passed on.
- An answer that `max_tokens` or a stop string ends inside a call still has valid JSON as its arguments, but they may be
  incomplete. After `max_tokens` the `finish_reason` is then `length`.
- Unlike upstream, streamed and whole answers go through the same parser, a block that is no call is returned as text,
  and a `tool_choice` of a function that is not in `tools` is refused.
- Smaller quantisations can lose the ability: Qwen3-0.6B in Q4_K_M answers a question about the weather without a call,
  here and in PyTorch, where Q8_0 and bf16 make one.

### Anthropic's protocol

A request becomes the chat request that says the same, so both protocols share the way to the prompt.
`tests/parity/messages.py` compares that step with upstream's for random conversations.

- Text, thinking, tool calls and their results are understood. `redacted_thinking` is skipped. Images, documents, tools
  of Anthropic's own such as `web_search` and `mcp_servers` are refused; upstream skips some
  of these without a word.
- `thinking` may be `enabled` or `disabled`; its budget is not enforced. With any other type the model decides.
- `tool_choice` `any` and `tool`, `disable_parallel_tool_use`, `strict` and `output_config.format` are enforced: see below.
- `signature` is always empty, and is not checked when it comes back.
- `usage` counts as Anthropic does: `input_tokens` is what had to be read, and `cache_read_input_tokens` the rest.
  Upstream does so with `--enable-cache-report`. `message_start` has these numbers already, where upstream has zeros.
- An event stream that is silent for 15 seconds, as when a long prompt is read, gets a `ping`. A request that waits for
  another one to end gets none.
- Instructions in the middle of a conversation stay there. Upstream folds them into the user's text for templates that
  cannot show them; Qwen's can.
- Claude Code puts a line for Anthropic's accounting, `x-anthropic-billing-header`, in front of its instructions. It is
  left out of the prompt: it changes with each conversation, so the long prompt behind it would be read again each time.

### Answers that must fit

Upstream has no constrained decoding: it ignores `required` and `strict` and refuses `response_format`. Here
`server/constraint.lphc` makes a grammar from the request, and only tokens that it allows are chosen.
`tests/parity/constrained.py` lets noise choose the tokens, for random schemas, and checks each answer with `jsonschema`.

| Request | The answer |
| --- | --- |
| `tool_choice` `required` | one or more calls, without text |
| `tool_choice` of a function | one call of it |
| a function with `strict`, or `parallel_tool_calls` false | text, in which every call names a function of `tools` and fits its schema |
| `response_format` `json_schema`, `json_object` | JSON of the schema, or an object; with `tools` it may be calls instead |

- Reasoning stays free, and comes before. The model cannot end the answer while it reasons.
- The schema is not shown to the model.
- Supported: `type`, `enum`, `const`, `properties`, `required`, `additionalProperties`, `items`, `prefixItems`,
  `minItems`, `maxItems`, `minLength`, `maxLength`, `pattern`, `minimum`, `maximum`, `exclusiveMinimum`,
  `exclusiveMaximum`, `anyOf`, `$ref` within the schema, `allOf` of one schema. `oneOf` is
  read as `anyOf`, and `format` is taken as a note.
- A `pattern` is a regular expression of ECMAScript, and as JSON Schema has it, it may match anywhere in the string unless
  it has `^` and `$`. Not supported: looking ahead or behind, references to groups, `\b`, `\p`, and flags such as `(?i)`.
  For `\s` only the spaces of ASCII are written. A pattern with many nested repetitions and a `maxLength` can be too large,
  and is then refused.
- A number with a bound is written without an exponent, and a bound may have up to 40 digits.
- Others, such as `multipleOf` and `uniqueItems`, are refused when the schema is `strict`, as those of
  `output_config.format` always are. In other schemas they are passed over, so the answer may break them.
- Members may come in any order. Members that `properties` does not name are allowed only if `additionalProperties` says
  so, or if there is no `properties`; models invent them otherwise.
- A fraction has at most 17 digits. Names, and the strings of an `enum`, are written without `\u`.
- The XML of Qwen3-Coder does not mark strings. A parameter that may be a string is always one there, also when its
  schema allows a number as well.
- A `stop` string can still end an answer before it is complete, as `max_tokens` can.

## Not ported

- **GPU**: the CUDA, ROCm and Triton kernels, attention backends, more than one GPU, hybrid CPU and GPU placement.
  Loup 1.36.3 has no GPU target.
- **Other quantised weights**: W4A16, and in GGUF files Q2_K, Q3_K, the IQ types and files that need
  `prism.hadamard` tensors.
- **Other models**: DeepSeek, GLM, gpt-oss, MiniMax, Gemma, Llama, Mistral, Qwen2, Qwen3.5, the vision models and the
  rest of upstream's `models`. An unknown architecture is refused when it is loaded.
- **Batching**: requests are served one after another. When a client leaves, its request ends
  within a layer of the model; what the finished passes read of its prompt stays for the next request.
- **Tool calls of other models**: upstream's other parsers, `--tool-call-parser`, and the older `functions`.
- **Protocols**: OpenAI Responses.
- **Speculative decoding, log probabilities, several choices.**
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
| `flashlib` (LRU admission on the GPU) | its policy, with another for prompts: `moe/expert_cache.lphc` |
| `msgpack`, `pyzmq`, `filelock` | not needed: one process |
| `tqdm`, `prompt_toolkit` | not ported, with the shell and progress bars |
| `huggingface_hub`, `modelscope` | not ported: they need TLS; download a checkpoint first |
| `pillow`, `torchvision` | not ported, with the vision models |
| `partial-json-parser` | replaced: `server/json_flow.lphc` |
| `openai` | not ported, with the shell and the Responses protocol |
| `cuda-*`, `apache-tvm-ffi`, `triton`, `flashinfer`, `sglang-kernel` | not ported, with the GPU |

Python with `torch`, `transformers`, `gguf`, `jinja2`, `pydantic` and `partial-json-parser` is used by the tests only, as the reference to compare with.
