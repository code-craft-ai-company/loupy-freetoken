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

Tensors are raw addresses, not Loup objects. Every heavy product has the shape
`y[t][j] += sum over i of x[t][i] * w[i][j]`: the weight matrices, queries by keys, and attention scores by values.

- **Tiles.** `kernel/tiles.lphc` computes 6 rows of 64 columns at a time and keeps the sums in registers over all
  inputs. Loup has no vector types, so the tiles are inline assembly, written by `tools/make_tiles.py` for AVX-512 and
  for AVX2 with FMA. `platform/cpu.lphc` finds out at the start which of them the processor has; without either, plain
  Loup loops do the work, much slower.
- **Layout.** A weight matrix is packed in blocks of 64 outputs, `[input][output]`, the order in which a tile reads it.
  bf16 weights stay bf16 and are widened to float32 a part of a block at a time, once for up to 48 tokens. A KV page
  has 64 positions and stores its keys as `[dim][position]`, so attention needs no packing.
- **Results.** A tile adds the products of a sum in the order of the inputs, so a row does not depend on the number of
  threads or on the rows computed with it. It does depend on the instructions: FMA rounds once where plain loops round
  twice.
- **Everything else** (norms, rotary embedding, softmax, the activation) is plain Loup that clang vectorises. That needs
  clang's `-O3`: `loup build` hands its LLVM IR to `loup-llbe`, which does not vectorise, so `tools/build.sh` runs the
  two steps itself. These steps run on all threads as well; one thread doing them alone would hold up the rest.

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
