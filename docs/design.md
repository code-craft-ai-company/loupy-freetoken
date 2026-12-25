# Design

## Layout

| Directory | What | Upstream |
| --- | --- | --- |
| `source/platform` | system calls, threads | - |
| `source/kernel` | arithmetic, the thread pool | `kernel/csrc/cpu_moe`, `layers` |
| `source/models` | safetensors, configuration, the Qwen3 forward pass | `models`, `checkpoint` |
| `source/moe` | the expert cache | `moe` |
| `source/kvcache` | which KV pages hold which prefix | `kvcache` |
| `source/engine` | requests, sampling | `engine`, `scheduler` |
| `source/tokenizer` | BPE, NFC, text of a stream, chat prompts | `tokenizer`, and the package `tokenizers` |
| `source/jinja` | the template language | the package `jinja2` |
| `source/server` | HTTP and the OpenAI protocol | `server`, and `fastapi`, `uvicorn` |

## Kernels

Tensors are raw addresses, not Loup objects. Every heavy product has the shape `y[j] += sum over k of c[k] * row_k[j]`.
Its inner loop has no reduction, so clang may vectorise it without reordering additions, and results are the same for
any number of threads. That depends on clang's `-O3`: `loup build` hands its LLVM IR to `loup-llbe`, which does not
vectorise, so `tools/build.sh` runs the two steps itself.

## Threads

Threads share raw memory only. A job is a number and a block of integers; the threads take its units from one atomic
counter. No Loup object crosses a thread, because Loup 1.36.1 does not count references to shared collections
atomically.

## Expert cache

The checkpoint is mapped, not read. A slot holds the three matrices of one expert, packed for the kernels. One pool
serves all layers, and the least recently used expert leaves, as upstream's `unified` scope does. By default there is a
slot for every expert, or as many as fit in half of the machine's memory. The number of slots changes the speed, never
the output.

## Text

`source/jinja` parses a checkpoint's template once and interprets it for each request. An unknown tag, filter or test is
an error when the template is read; the checkpoint then still serves `/v1/completions`. Known differences from Python:
`map`, `items`, `unique` and `reverse` give lists, not iterators, so an empty one counts as false.

NFC uses the tables of Unicode 10, since that is what Hugging Face's `tokenizers` does and what models were trained on.

## Memory of a long-running server

Loup 1.36.1 does not free strings that are built in the holes of `i"..."`. Code that runs for each request writes
through `source/utils/writer.lphc` instead. Keep it so: a server otherwise grows with every token.
