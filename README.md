# loupy-freetoken

A port of [FreeToken](https://github.com/FlashML-org/FreeToken) to the Loup language: an engine that serves
mixture-of-experts language models whose experts do not all fit in fast memory.

This is a first milestone, not the whole of FreeToken. **It runs Qwen3 and Qwen3-MoE checkpoints on the CPU, one
request at a time.** FreeToken's GPU backends and its other model families are not ported.
[docs/porting-status.md](docs/porting-status.md) lists both sides.

- One native program, `ft`, that links no third-party library: reading safetensors and GGUF, the BPE tokenizer with
  NFC, the Jinja2 chat templates, the HTTP server and the arithmetic are all Loup.
- Quantised weights: FP8 and NVFP4 checkpoints, and GGUF files from Q4 to Q8.
- An expert cache of a fixed size over the checkpoint on disk; the least recently used expert leaves.
- The KV pages of earlier requests are reused when a prompt begins the same way.
- An OpenAI-compatible server: `/v1/chat/completions` and `/v1/completions`, streamed or not, and `/v1/models`.
- What is not supported is refused with a message, not ignored.

## Building

On Linux x86-64, with `clang` and a Loup toolchain that `tools/toolchain-pin.txt` names, such as 1.36.1. With
`loup-install.sh` from code-craft-ai-company/loup-releases:

```bash
sh loup-install.sh --version 1.36.1 --no-modify-path
```

```bash
tools/build.sh
```

This writes `build/ft` for this machine. `ARCH=x86-64-v3 tools/build.sh` makes one that runs on any processor with AVX2,
and still uses AVX-512 for the matrix products where it finds it.

For work on the source there is an incremental build, which compiles only the modules that changed: some 5 to 8 seconds
after an edit instead of 25. It needs `loup-bootstrap` from Loup's `main`, a toolchain made with `bootstrap.sh` and
`install.sh` there. `LOUP_HOME` says where that is:

```bash
LOUP_HOME=~/loup-main INCREMENTAL=1 tools/build.sh
```

Nothing is inlined from one module into another in such a build, and it reads prompts up to a tenth slower: use the
other one to measure and to run.

## Using it

`MODEL` is a downloaded Qwen3 or Qwen3-MoE checkpoint: a directory with `config.json`, `tokenizer.json` and
`*.safetensors`, or a `.gguf` file, which needs nothing beside it. [docs/porting-status.md](docs/porting-status.md) lists
the quantised formats.

```bash
build/ft generate --model MODEL --no-think --prompt "Name three rivers."
```

```bash
build/ft serve --model MODEL --moe-cache-mem 12GiB
```

```bash
curl http://127.0.0.1:1919/v1/chat/completions -d '{"messages": [{"role": "user", "content": "Hello"}], "stream": true}'
```

`build/ft --help` lists the options. The server listens on 127.0.0.1 and has no authentication, so put something in
front of it before you give it another `--host`.

## Speed

Qwen3-0.6B (bf16) on 4 virtual processors of a 2.1 GHz Xeon with AVX-512 and AMX, a shared machine whose speed varies by
some 15 %:

| | this port | PyTorch, float32 | PyTorch, bf16 |
| --- | --- | --- | --- |
| prompt of 970 tokens | 2.9-3.5 s | 2.8-3.2 s | 1.2-1.4 s |
| each further token | 53-60 ms | 100-104 ms | 67-81 ms |

The port computes in float32. PyTorch's bf16 is faster on prompts because it multiplies with AMX, which rounds the
activations to bf16 as well; the port does not use AMX.

Quantised weights save memory first, and some time for each token once the weights are what the processor waits for. The
same model and prompt:

| | bf16 | FP8 | Q8_0 | Q6_K | Q4_K_M |
| --- | --- | --- | --- | --- | --- |
| prompt of 970 tokens | 3.1 s | 2.9-3.1 s | 3.0-3.2 s | 3.0-3.1 s | 3.1-3.4 s |
| each further token | 52-54 ms | 50-51 ms | 43-50 ms | 45-49 ms | 42-44 ms |
| memory, without the mapped file | 1.27 GiB | 0.87 GiB | 0.75 GiB | 0.62 GiB | 0.53 GiB |

Qwen3-30B-A3B in Q4_K_M, a file of 17.3 GiB, runs on the same machine with 15.7 GiB of memory. The expert cache holds
3888 of the 6144 experts, and the rest is read from the disk (0.57 GiB/s) when it is needed. The time to the first token,
of a server that was idle for 25 s after its start:

| prompt | 18 tokens | then 340 tokens | then 1035 tokens |
| --- | --- | --- | --- |
| first token after | 5.3-5.6 s | 11-12 s | 23 s |

Each further token takes 300-500 ms. Right after the start, before the server has loaded experts ahead, the first prompt
of 18 tokens takes 14 s. The process uses 12.2 GiB besides the mapped file; `--moe-cache-mem` sets another size for the
expert cache. Short prompts wait for the disk, long ones for the arithmetic.

The numbers above are from before the work on long prompts, loading and arithmetic; those below are from after it, on a
newer machine of the same size (4 threads of a Xeon with AVX-512, 15.7 GiB, of which a process gets 13.4), with
Qwen3-Coder-30B-A3B in Q4_K_M. A server whose cache was full, the mean of two runs, and the version before the last step on
the same machine:

| | before | now |
| --- | --- | --- |
| prompt of 29 tokens | 5.0 s | 4.9 s |
| each further token | 180 ms | 151 ms |
| then a prompt of 2,343 tokens | 36 s | 29 s |
| each further token | 187 ms | 165 ms |

Long prompts take minutes, here with `--max-seq-len-override 16384`, whose KV cache takes 3 GiB and leaves room for 2640
of the 6144 experts. One run each, by a server that had just started, so that its expert cache was empty; with a full one
the shorter prompt takes some 20 s less:

| prompt | 4,531 tokens | 13,356 tokens |
| --- | --- | --- |
| first token after | 93 s | 5 1/2 min |
| the same with `--amx` | 52 s | 3 min |
| next request, which repeats all but some 130 tokens | 9 s | 10 s |
| each further token | 0.4 s | 0.6 s |

`--amx` uses the matrix unit of newer Intel processors (Sapphire Rapids and later) for prompts. It rounds, so answers can
differ from those without it. Short prompts take as long as before, since they wait for the disk. A
prompt of 2,343 tokens took 15 s with it and 32 s without in the same hour.

From some thousand tokens on, most of the time goes into attention, whose work grows with the square of the length. The
table above is from before the last step, which reads the keys and values once for all the heads that share them. That
step on a prompt of 14,201 tokens, by a server whose cache was full, in a slower hour of the same machine; two runs each
with `--amx`, one without:

| | before | now |
| --- | --- | --- |
| first token with `--amx` | 226 and 187 s | 145 and 161 s |
| of which attention | 150 and 119 s | 80 and 89 s |
| first token without | 473 s | 395 s |
| each further token | 0.6-0.7 s | 0.4-0.5 s |

With `--amx` the KV cache is stored in bf16, which is what AMX computes with: 1.5 GiB instead of 3 for 16,384 tokens, so
that 3120 experts fit and not 2640. The same machine in a faster hour, with `--amx` before and after that step, two runs
each:

| prompt | 4,564 tokens | 14,201 tokens |
| --- | --- | --- |
| first token | 32 and 32 s, now 28 and 30 s | 124 and 109 s, now 109 and 105 s |
| each further token | 0.35 and 0.31 s, now 0.27 and 0.30 s | 0.49 and 0.43 s, now 0.36 and 0.36 s |

Without `--amx` nothing is rounded and the KV cache stays in float32.

## Testing

```bash
tools/test.sh
```

The tests in `tests/parity` compare with the Python implementations and need `torch`, `transformers`, `gguf` and `jinja2`:

```bash
tools/build.sh tests/parity/probe.lphc build/probe
```

```bash
python3 tests/parity/run.py QWEN3_DIR
```

Its part `long`, with prompts of 12,000 tokens, takes some 8 minutes, most of them in PyTorch.

```bash
python3 tests/parity/server.py QWEN3_DIR
```

```bash
python3 tests/parity/jinja.py [TEMPLATE_DIR]
```

This one needs `pydantic`, `partial-json-parser` and a checkout of FreeToken:

```bash
python3 tests/parity/tools.py FREETOKEN_CHECKOUT
```

## License

Apache License 2.0, as FreeToken. See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).
