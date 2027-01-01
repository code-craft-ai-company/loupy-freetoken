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
- A server for OpenAI's protocol (`/v1/chat/completions`, `/v1/completions`, `/v1/models`) and for Anthropic's
  (`/v1/messages`), streamed or not, with tool calls. Claude Code runs on it.
- Tool calls that must be made, and answers that must be JSON of a schema: the model cannot write anything else.
- What is not supported is refused with a message, not ignored.

## Building

You need Linux on x86-64 with `clang` 17 or newer, `git` and `curl`. On Debian and Ubuntu:

```bash
sudo apt install clang git curl
```

Install the Loup toolchain, release 1.36.3, into `~/.loup`:

```bash
curl -fsSL https://github.com/code-craft-ai-company/loup-releases/releases/latest/download/loup-install.sh | sh -s -- --version 1.36.3 --no-modify-path
```

Get the source and build it, which takes about half a minute:

```bash
git clone https://github.com/code-craft-ai-company/loupy-freetoken.git
```

```bash
cd loupy-freetoken
```

```bash
tools/build.sh
```

This writes the program, `build/ft`. It is one file that you can copy elsewhere, and it is made for this machine's
processor. For one that runs on any processor with AVX2, and still uses AVX-512 for the matrix products where it finds it:

```bash
ARCH=x86-64-v3 tools/build.sh
```

If the toolchain is not in `~/.loup`, say where it is with `LOUP_HOME`. `tools/toolchain-pin.txt` lists the versions that
are accepted.

## Running

### Get a model

`ft` runs Qwen3 and Qwen3-MoE models. A model is either a directory with `config.json`, `tokenizer.json` and
`*.safetensors`, or a `.gguf` file, which needs nothing beside it. [docs/porting-status.md](docs/porting-status.md) lists
the quantised formats. To try it out, Qwen3-0.6B is a download of 1.5 GB:

```bash
mkdir -p models/qwen3-0.6b && for f in config.json generation_config.json tokenizer.json tokenizer_config.json model.safetensors; do
  curl -fL -o models/qwen3-0.6b/$f https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/$f || break
done
```

What this engine is for is a mixture-of-experts model that is larger than the memory, such as Qwen3-Coder-30B-A3B in
Q4_K_M, a file of 17.3 GiB that runs on a machine with 16 GiB:

```bash
curl -fL --create-dirs -o models/qwen3-coder-30b.gguf https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/resolve/main/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf
```

### Ask one question

```bash
build/ft generate --model models/qwen3-0.6b --no-think --prompt "Name three rivers."
```

The answer goes to standard output. Without `--no-think`, a model that reasons first writes that too.

### Run the server

```bash
build/ft serve --model models/qwen3-0.6b
```

It says `API server is ready to serve on 127.0.0.1:1919` when it is, and Ctrl-C ends it. It speaks OpenAI's protocol, so
clients for that work with the base URL `http://127.0.0.1:1919/v1`. From another terminal:

```bash
curl http://127.0.0.1:1919/v1/chat/completions -d '{"messages": [{"role": "user", "content": "Hello"}]}'
```

With `"stream": true` in the request the answer arrives piece by piece. The server has no authentication, so put
something in front of it before you let it listen on another address with `--host`.

Anthropic's Messages API is there as well, for clients with the base URL `http://127.0.0.1:1919`:

```bash
curl http://127.0.0.1:1919/v1/messages -d '{"max_tokens": 200, "messages": [{"role": "user", "content": "Hello"}]}'
```

### Calls and JSON that must fit

With `"tool_choice": "required"`, or a function that it names, the answer is a call whose arguments fit the schema of
the function. Functions with `"strict": true` are held to their schemas whenever they are called. `response_format` asks
for JSON:

```bash
curl http://127.0.0.1:1919/v1/chat/completions -d '{"messages": [{"role": "user", "content": "Name a river and its length in km, as JSON."}],
  "response_format": {"type": "json_schema", "json_schema": {"strict": true, "schema": {"type": "object",
    "properties": {"name": {"type": "string"}, "km": {"type": "integer"}}, "required": ["name", "km"], "additionalProperties": false}}}}'
```

In Anthropic's protocol these are `tool_choice` `any` and `tool`, `strict`, and `output_config.format`. The model is not
told about the schema of an answer, so say in the prompt what you want. An answer that `max_tokens` ends is incomplete.
[docs/porting-status.md](docs/porting-status.md#answers-that-must-fit) lists the keywords of schemas that are supported.

### Use it with Claude Code

Start the server with room for long conversations:

```bash
build/ft serve --model models/qwen3-coder-30b.gguf --max-seq-len-override 32768 --amx
```

Then, in the directory to work in:

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:1919 ANTHROPIC_AUTH_TOKEN=local ANTHROPIC_MODEL=local ANTHROPIC_SMALL_FAST_MODEL=local
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768 CLAUDE_CODE_MAX_OUTPUT_TOKENS=4096 CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
claude --tools Read,Edit,Write,Bash
```

The token and the model's name can be anything. `CLAUDE_CODE_MAX_CONTEXT_TOKENS` has to be what the server was started
with. Claude Code summarises the conversation well before that is full; without the lower `CLAUDE_CODE_MAX_OUTPUT_TOKENS`
it keeps so much room for answers that it does so after every step. Few tools keep the prompt short: with these four it begins with some
4,000 tokens, with all of them 12,000, which can take minutes to read. On the machine described under [Speed](#speed),
Claude Code 2.1.358 and the 30B model found and corrected two faults in a small Python file and ran its test in 5 1/2
minutes: 35 s until the first token, and 5 to 13 s in each of the later steps.

### Options worth knowing

| option | what for |
| --- | --- |
| `--max-seq-len-override 16384` | prompt and answer together may have 4,096 tokens by default; longer requests are refused. More takes more memory |
| `--amx` | much faster on long prompts, on Intel processors with a matrix unit (`grep amx_tile /proc/cpuinfo` finds it). It rounds, so answers can differ |
| `--moe-cache-mem 8GiB` | memory for the experts. The default is most of what is free, so give less if other programs need it |
| `--port 8080` | another port than 1919 |
| `--threads 4` | fewer threads than processors |

For the 30B model and long prompts, for example:

```bash
build/ft serve --model models/qwen3-coder-30b.gguf --max-seq-len-override 16384 --amx
```

The first requests to a model that is larger than the memory are slow, until the experts that are used most are in the
cache. `build/ft --help` lists all options.

## Working on the source

An incremental build compiles only the modules that changed: some 5 to 8 seconds after an edit instead of 25.

```bash
INCREMENTAL=1 tools/build.sh
```

Nothing is inlined from one module into another in such a build, and it reads prompts up to a tenth slower: use the
normal one to measure and to run.

## Speed

Qwen3-0.6B (bf16) on 4 virtual processors of a 2.1 GHz Xeon with AVX-512 and AMX, a shared machine whose speed varies by
some 15 %:

| | this port | PyTorch, float32 | PyTorch, bf16 |
| --- | --- | --- | --- |
| prompt of 970 tokens | 2.9-3.5 s | 2.8-3.2 s | 1.2-1.4 s |
| each further token | 53-60 ms | 100-104 ms | 67-81 ms |

The port computes in float32. PyTorch's bf16 is faster on prompts because it multiplies with AMX, which rounds the
activations to bf16 as well. The port does that only with `--amx`, which these numbers are without.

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

So does this one, but for `partial-json-parser`:

```bash
python3 tests/parity/messages.py FREETOKEN_CHECKOUT
```

This one needs `jsonschema`, and of the model only its tokenizer. It makes random schemas and lets noise choose the tokens:

```bash
python3 tests/parity/constrained.py QWEN3_DIR
```

## License

Apache License 2.0, as FreeToken. See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).
