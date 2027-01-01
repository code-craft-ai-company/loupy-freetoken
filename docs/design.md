# Design

## Layout

| Directory | What | Upstream |
| --- | --- | --- |
| `source/platform` | system calls, threads | - |
| `source/kernel` | arithmetic, routing to experts, the thread pool | `kernel/csrc/cpu_moe`, `layers` |
| `source/models` | safetensors and GGUF files, configuration, the Qwen3 forward pass | `models`, `checkpoint` |
| `source/moe` | the expert cache | `moe` |
| `source/kvcache` | which KV pages hold which prefix | `kvcache` |
| `source/engine` | requests, sampling | `engine`, `scheduler` |
| `source/tokenizer` | BPE, NFC, text of a stream, chat prompts | `tokenizer`, and the package `tokenizers` |
| `source/jinja` | the template language | the package `jinja2` |
| `source/server` | HTTP, and the protocols of OpenAI and Anthropic | `server`, and `fastapi`, `uvicorn` |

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
- **Attention in batches.** At some thousand tokens the keys and values do not fit in any cache, and reading them takes
  longer than the arithmetic for a few queries. So up to 768 queries go through them together: some tokens for all the
  query heads that share a key head, 96 tokens where 8 do. A strip of 256 positions at a time, some 30 queries go from
  the scores to the weights to the sum of the values, which stays within the L1 cache. The softmax needs the largest
  score of the whole row and the sum of all weights, which are not known yet: a strip counts from the largest score so
  far, a larger one scales down what was added before, and the division by the sum comes last. The strips begin at the
  same positions for all queries, so a result does not depend on the others in the batch.
- **Quantised weights** keep the codes and scales of the checkpoint, in the same blocks of 64 outputs: a group of
  inputs is a head with the scales of the 64 outputs and then a row of 64 codes for each input. `kernel/quant.lphc`
  packs them and expands a part at a time to float32, like bf16, and the tiles do the rest. Codes take 4, 6 or 8 bits;
  5-bit ones take 6. The expansion gives exactly the values of the reference decoder. It is also inline assembly,
  `kernel/expanders.lphc` by `tools/make_expanders.py`, because Loup computes a float32 expression in 64 bits, which
  made the plain loops up to three times slower than bf16.
- **One token.** A row alone uses each expanded value once, so expanding and multiplying are one step that never leaves the
  registers. It gives the bits that a tile gives.
- **Whole experts.** When there are enough parts for all threads, a thread takes up to 48 tokens through an expert from
  start to end, and the threads meet once for all experts of a layer that are in memory, not five times for each.
- **AMX**, only with `--amx`. The matrix unit multiplies 16 rows by 16 columns of bf16 pairs in one instruction,
  `kernel/amx.lphc` by `tools/make_amx.py`. Weights in bf16 pairs are made from the same float32 parts of a block that
  the tiles read, so the packed weights and the cache are the same. That preparation costs more than the product, so up to
  192 rows share it instead of 48; fewer than 12 rows, such as a single token, go through the vector tiles. Attention
  uses it for its two products as well, and its pages are stored as the bf16 pairs that these take. That halves the
  memory of the KV cache, which goes to the experts, and what a token reads of it. A single token widens a page
  to float32 in the L1 cache just before the vector tiles use it, so its keys and values are rounded, but not its
  query or its weights. Inputs, quantised weights, keys and scores are rounded to 8 significant bits,
  numbers near zero below the normal range count as zero, and a sum is no longer in the order of the inputs. So an
  answer can leave that of the reference, where two tokens or two experts are almost equally likely, and AMX is never
  chosen by itself. The tests compare it with a reference that rounds the same values; an answer may leave that only
  where the reference itself does when its values change by 2e-7 before they are rounded.
- **Results.** Without AMX, a tile adds the products of a sum in the order of the inputs, so a row does not depend on
  the number of threads or on the rows computed with it. It does depend on the instructions: FMA rounds once where plain loops round
  twice.
- **The exponential** of the softmax and the activation is inline assembly too, also by `tools/make_tiles.py`, for the
  same reason as the expansion: the plain loop took 13 cycles a value.
- **Everything else** (norms, rotary embedding) is plain Loup that clang vectorises. That needs
  clang's `-O3`: `loup build` hands its LLVM IR to `loup-llbe`, which does not vectorise, so `tools/build.sh` runs the
  two steps itself. These steps run on all threads as well; one thread doing them alone would hold up the rest.

## Threads

Threads share raw memory only. A job is a number and a block of integers; the threads take its units from one atomic
counter. No Loup object crosses a thread, because Loup 1.36.3 does not count references to shared collections
atomically.

## Expert cache

The checkpoint is mapped, not read. A slot holds the three matrices of one expert, packed for the kernels. One pool
serves all layers, as upstream's `unified` scope does. Files such as Q4_K_M store the experts of some layers in another
format; each combination of formats has a pool of its own, with as many slots for a layer as the others. By default there
is a slot for every expert, or as many as fit in nine tenths of the memory that is left once
the rest of the model has its share. The limit of the process's control group counts, as in a container; the kernel ends
a process that goes beyond it.
The number of slots changes the speed, never the output.

A model that does not fit is limited by the disk, so this is about reading little and letting nothing wait:

- **One pass.** A prompt of some hundred tokens uses most experts of every layer. All of it runs in one pass of up to
  8192 tokens, or as many as the context has, since each pass has to read what is missing again: 468 tokens in a second
  pass took 10 s, as long as 1500 in the first. Room for 4096 tokens more costs as much memory as 192 experts of a 30B;
  `--max-prefill-length` can give more to prompts that are longer still.
- **What leaves.** While tokens are generated, the least recently used expert leaves, as upstream. In a pass that uses at
  least a quarter of a layer's experts that would always be one that is needed next, because the layers come round in a
  fixed order; there an expert of the layer whose turn is farthest away leaves, the one that the fewest tokens of the
  pass used. So the answer finds the experts that its prompt used most.
- **Reading.** Once a layer knows its experts, it asks the system for all that are missing (`madvise`), and computes those
  that are there first. Touching the mapped pages instead reads a few of them at a time.
- **Order.** The outputs of the experts are kept and added up in the order of the experts, so the sum does not depend on
  which of them were in memory.
- **Idle time.** The server fills free slots while no client waits, a few experts at a time.

- **Looking ahead.** Before a layer runs its experts, the router of the next layer gets the hidden state as it is, and the
  disk begins with the experts it picks. In a trace of 556 tokens 87 % of the experts that were then used were among
  them.
- **Packing** moves codes from the order of the checkpoint, output by output, to that of the tiles, input by input. That
  is a transposition of bytes, in inline assembly by `tools/make_expanders.py`; byte by byte it was
  most of the time that a long prompt spent on loading.

Tried and left out: dropping experts by how often they were used, which in that trace missed as many as the least recently
used; and reading experts of later layers because the previous prompt used them, which read more than it saved.

## Model files

`models/model_files.lphc` stands between the readers and the disk. For a directory it opens the JSON files. For a GGUF
file it writes the same JSON documents from the metadata, so there is one reader for the configuration, the tokenizer
and the template. A GGUF file is checked as it is read: every length, offset and shape has to lie inside the file.

## Text

`source/jinja` parses a checkpoint's template once and interprets it for each request. An unknown tag, filter or test is
an error when the template is read; the checkpoint then still serves `/v1/completions`. Known differences from Python:
`map`, `items`, `unique` and `reverse` give lists, not iterators, so an empty one counts as false.

NFC uses the tables of Unicode 10, since that is what Hugging Face's `tokenizers` does and what models were trained on.

## Answers that are kept to a grammar

`engine/grammar.lphc` is a graph that reads bytes and can call parts of itself, so that values nest. Besides the place it
keeps one number for each open value: the members an object has so far, as bits, or a length. That allows members in any
order, and limits on length without a copy of the graph for each character.

`engine/matcher.lphc` follows all places where an answer may be at once. Such a set is a state, and where a byte leads
from it is computed once and then looked up. `engine/guard.lphc` keeps the tokens in the order of their bytes, so that
those with a common beginning are tried together.

The sampler first chooses freely and asks whether that token is allowed. Only if not are all tokens tried and the choice
made again. That gives the same probabilities as trying them all each time, but for the edge of top-k and top-p. With
Qwen3-0.6B a token takes 42 to 43 ms with a grammar and 41 to 44 without.

A `pattern` becomes an automaton of characters (`server/pattern.lphc`), which is followed together with the length of the
string and, in the XML of calls, with the part of a closing tag that was read. Ways that cannot end are left out. Bounds of
numbers are compared digit by digit as decimals (`server/number_range.lphc`).

A grammar must never lead to a place where nothing can follow. That is why no space is read before a bracket that may not
close yet, and why a tag cannot begin in a string that would then be too short to end and too long to go on.

## Memory of a long-running server

With Loup 1.36.1 the server grew with every token where it built strings in the holes of `i"..."`. Code that runs for
each request writes through `source/utils/writer.lphc` instead. Small programs do not show it, with 1.36.3 or before, so
measure the memory of a long-running server before you go back to interpolation there.
