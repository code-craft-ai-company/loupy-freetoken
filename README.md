# loupy-freetoken

A port of [FreeToken](https://github.com/FlashML-org/FreeToken) to the Loup language: an engine that serves
mixture-of-experts language models whose experts do not all fit in fast memory.

This is a first milestone, not the whole of FreeToken. **It runs Qwen3 and Qwen3-MoE checkpoints on the CPU, one
request at a time.** FreeToken's GPU backends, its other model families and its quantised formats are not ported.
[docs/porting-status.md](docs/porting-status.md) lists both sides.

- One native program, `ft`, that links no third-party library: reading safetensors, the BPE tokenizer with NFC, the
  Jinja2 chat templates, the HTTP server and the arithmetic are all Loup.
- An expert cache of a fixed size over the checkpoint on disk; the least recently used expert leaves.
- The KV pages of earlier requests are reused when a prompt begins the same way.
- An OpenAI-compatible server: `/v1/chat/completions` and `/v1/completions`, streamed or not, and `/v1/models`.
- What is not supported is refused with a message, not ignored.

## Building

On Linux x86-64, with `clang` and the Loup toolchain that `tools/toolchain-pin.txt` names (1.36.1). With
`loup-install.sh` from code-craft-ai-company/loup-releases:

```bash
sh loup-install.sh --version 1.36.1 --no-modify-path
```

```bash
tools/build.sh
```

This writes `build/ft` for the vector instructions of this machine. `ARCH=x86-64-v3 tools/build.sh` makes one that runs
on any processor with AVX2.

## Using it

`DIR` is a downloaded Qwen3 or Qwen3-MoE checkpoint: `config.json`, `tokenizer.json`, `*.safetensors`.

```bash
build/ft generate --model DIR --no-think --prompt "Name three rivers."
```

```bash
build/ft serve --model DIR --moe-cache-mem 12GiB
```

```bash
curl http://127.0.0.1:1919/v1/chat/completions -d '{"messages": [{"role": "user", "content": "Hello"}], "stream": true}'
```

`build/ft --help` lists the options. The server listens on 127.0.0.1 and has no authentication, so put something in
front of it before you give it another `--host`.

## Speed

Qwen3-0.6B (bf16) on 4 virtual processors of a 2.1 GHz Xeon with AVX-512:

| | this port | PyTorch, float32 | PyTorch, bf16 |
| --- | --- | --- | --- |
| prompt of 1001 tokens | 10.3 s | 3.24 s | 1.33 s |
| each further token | 87-91 ms | 109 ms | 94 ms |

Generating is about as fast as PyTorch. Reading a prompt is 3 to 8 times slower, and is the first thing to improve.

## Testing

```bash
tools/test.sh
```

The tests in `tests/parity` compare with the Python implementations and need `torch`, `transformers` and `jinja2`:

```bash
tools/build.sh tests/parity/probe.lphc build/probe
```

```bash
python3 tests/parity/run.py QWEN3_DIR
```

```bash
python3 tests/parity/server.py QWEN3_DIR
```

```bash
python3 tests/parity/jinja.py [TEMPLATE_DIR]
```

## License

Apache License 2.0, as FreeToken. See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).
