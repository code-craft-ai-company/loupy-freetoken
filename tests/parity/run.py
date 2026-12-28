#!/usr/bin/env python3
"""Compare the port with Hugging Face transformers and tokenizers: tests/parity/run.py QWEN3_DIR [PART]...

QWEN3_DIR is a dense Qwen3 checkpoint, for example Qwen/Qwen3-0.6B. The MoE cases use a small random model that
make_moe.py writes. PART is products, text, sampler, moe, dense, quantized or long, or one kind of make_quantized.py;
all by default.
Needs torch, transformers, tokenizers, jinja2 and gguf, and `tools/build.sh tests/parity/probe.lphc
build/probe` first.
"""

from collections import Counter
import json
import random
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch
from make_quantized import KINDS
from safetensors.torch import load_file
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3 import modeling_qwen3
from transformers.models.qwen3_moe import modeling_qwen3_moe

ROOT = Path(__file__).resolve().parents[2]
PROBE = ROOT / "build/probe"
# the instructions that a run may use, by the levels of source/platform/cpu.lphc
LEVELS = {-1: "best instructions", 0: "plain loops", 1: "AVX2", 2: "AVX-512", 3: "AMX"}
AMX = 3
# the fewest rows that go through AMX, as in source/kernel/ops.lphc
AMX_FROM = 12
# With AMX sums are rounded in another order, so an answer may leave that of a reference that rounds the same values where
# this preferred its token by less than this.
UNDECIDED = 0.25
# Nor is that enough where the router of a layer is undecided between two experts. So an answer that leaves the reference
# elsewhere has to be one that the reference gives as well when values change by about this before they are rounded, in
# one of some attempts.
NUDGE = 2e-7
ATTEMPTS = 12
# A long prompt has no reference that rounds, because an attempt takes a quarter of an hour. After 12,000 tokens such a
# nudge moves the lead of one token over another by some tenths, so an answer may leave the exact reference below this.
UNDECIDED_LONG = 0.5
nudges: torch.Generator | None = None
failures = 0
# for every answer with AMX: the tokens before it left the reference's, and how many there are
agreed: list[tuple[int, int]] = []


def probe(*args) -> list[str]:
    done = subprocess.run([PROBE, *map(str, args)], stdout=subprocess.PIPE, check=True)
    return done.stdout.decode().split("\n")[:-1]


def report(name: str, wrong: list[str]) -> None:
    global failures
    failures += bool(wrong)
    print(("FAIL  " if wrong else "ok    ") + name, flush=True)
    for line in wrong[:5]:
        print("      " + line)


def corpus() -> list[str]:
    rng = random.Random(7)
    texts = ["", " ", "\n", "  \n\n  x", "a  b   c", "don't I'LL we'Re 'x 's", "x" * 5000, " " * 3000, "ab " * 4000,
             "3.14159 1,000,000", "\r\n\r\n", "tab\tthen\t\tmore ", "<|im_start|>user\nhi<|im_end|>\n<think>x</think>",
             "<|im_start", "<|im_end|><|im_end|>", "日本語のテキスト、そして中文。", "Привет, мир!", "👩‍👩‍👧‍👦 🇫🇷 ok",
             "عربي ١٢٣", "\u00a0nbsp\u3000ideographic\u2028line\u0085next", "½ ² Ⅷ ①", "_under_score__ #!/bin/sh"]
    for path in sorted(ROOT.rglob("*")):
        if path.suffix in (".md", ".py", ".sh", ".lphc", ".loup") and "build" not in path.parts:
            texts.append(path.read_text())
    pools = [
        [chr(c) for c in range(1, 0x250)],
        [chr(c) for c in range(1, 0x30000) if unicodedata.category(chr(c)) not in ("Cn", "Cs", "Co")],
        list(" \n\r\t'.,!?-asdtrvemlASDTRVEML019") + ["\u00a0", "é", "字"],
    ]
    for i in range(3000):
        pool = pools[i % 3]
        texts.append("".join(rng.choice(pool) for _ in range(rng.randint(1, 60))))
    # text that NFC changes: marks in any order, Hangul in pieces, and what decomposes
    marks = [chr(c) for c in range(0x30000) if unicodedata.combining(chr(c))]
    hangul = [chr(c) for c in [*range(0x1100, 0x1113), *range(0x1161, 0x1176), *range(0x11A7, 0x11C3), 0xAC00, 0xAC01]]
    split = [chr(c) for c in range(0x30000) if unicodedata.normalize("NFD", chr(c)) != chr(c)]
    starters = list("aeiouncAEIOU \n") + ["\u0915", "\u09c7", "\u0f71", "\u1025"]
    for i in range(4000):
        pool = rng.choice([marks, hangul, split, starters + marks[:80], starters + rng.sample(split, 20)])
        text = "".join(rng.choice(rng.choice([pool, pool, starters])) for _ in range(rng.randint(1, 25)))
        texts.append(rng.choice([text, unicodedata.normalize("NFD", text)]))
    texts += ["a" + "\u0301\u0316" * 3000, "e\u0301<|im_end|>\u0301e"]
    # NUL separates the documents
    return [t.replace("\0", "") for t in texts]


def check_tokenizer(model: Path, tmp: Path, port: Path | None = None) -> None:
    """`port`: a GGUF file with the same tokenizer."""
    texts = corpus()
    (tmp / "corpus").write_bytes("\0".join(texts).encode())
    reference = Tokenizer.from_file(str(model / "tokenizer.json"))
    got = probe("tokenize", port or model, tmp / "corpus")
    wrong = [] if len(got) == len(texts) else [f"{len(got)} answers for {len(texts)} texts"]
    for text, line in zip(texts, got):
        want = reference.encode(text, add_special_tokens=False).ids
        if [int(x) for x in line.split()] != want:
            wrong.append(f"{text[:80]!r}")
    report(f"tokenizer: {len(texts)} texts, {sum(map(len, texts))} characters", wrong)


def check_chat(model: Path, tmp: Path, port: Path | None = None) -> None:
    def m(role, content, **more):
        return {"role": role, "content": content, **more}

    conversations = [
        [m("user", "Hi")],
        [m("system", "Be brief."), m("user", "Hi")],
        [m("user", "Hi"), m("assistant", "<think>\nhm\n</think>\n\nHello"), m("user", "again")],
        [m("user", "Hi"), m("assistant", "<think>\n\nhm\n\n</think>\n\nHello")],
        [m("user", "Hi"), m("assistant", "Hello", reasoning_content="because\n")],
        [m("user", "Hi"), m("assistant", "\n\nHello"), m("assistant", "more")],
        [m("user", "Hi"), m("assistant", "Hello", reasoning_content="r"), m("system", "new"), m("user", "é\n")],
        [m("user", "a"), m("user", "<tool_response>\nx\n</tool_response>"), m("assistant", "y")],
        [m("system", "only")],
        [m("assistant", "a</think>b</think>c"), m("user", "")],
    ]
    requests = [{"messages": c, **more} for c in conversations
                for more in ({}, {"chat_template_kwargs": {"enable_thinking": False}})]
    (tmp / "chat.json").write_text(json.dumps(requests))
    reference = AutoTokenizer.from_pretrained(model)
    wrong = []
    for r, line in zip(requests, probe("chat", port or model, tmp / "chat.json"), strict=True):
        want = reference.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True,
                                             **r.get("chat_template_kwargs", {}))
        if json.loads(line) != want:
            wrong.append(f"{want!r} != {line}")
    report(f"chat template: {len(requests)} requests", wrong)


def check_alone() -> None:
    wrong = [f"level {level}, type {kind}: {bits} sums differ, {zero} are zero"
             for level, kind, bits, zero in map(str.split, probe("alone")) if int(bits) or int(zero) > 1]
    report("a row alone gives the bits of a row among others, all GGUF types", wrong)


def check_memory(tmp: Path) -> None:
    """What a control group has left, in the files of both versions."""
    wrong = []
    for limit, used, other in ("memory.max", "anon ", "file 9\n"), ("memory.limit_in_bytes", "total_rss ", "rss 5\n"):
        root = tmp / limit
        (root / "a" / "b").mkdir(parents=True)
        for group, most, taken in ("a/b", "max" if limit == "memory.max" else 2**63 - 4096, 100), ("a", 5000, 700):
            (root / group / limit).write_text(f"{most}\n")
            (root / group / "memory.stat").write_text(f"{other}{used}{taken}\n")
        # the group itself, one that is not there, the root, and less memory than the group allows
        for path, free, want in ("/a/b", 9000, 4300), ("/a/b/none", 9000, 4300), ("/", 9000, 9000), ("/a", 40, 40):
            got = int(probe("memory", str(root), path, "/" + limit, used, str(free))[1])
            if got != want:
                wrong.append(f"{limit} {path}: {got} instead of {want}")
    report("memory that a control group has left", wrong)


def check_curves() -> None:
    wrong: dict[int, list[str]] = {}
    for line in probe("curves"):
        level, n, spread, *errors = line.split()
        bad = wrong.setdefault(int(level), [])
        # the difference to the largest value, here up to 75, is rounded to 2^-24 of itself: 4e-6 in the exponent
        for name, limit, e in zip(["softmax", "silu"], [6e-6, 1e-6], map(float, errors), strict=True):
            if not e < limit:
                bad.append(f"{name} of {n} values up to {spread}: error {e}")
    for level, bad in wrong.items():
        report(f"softmax and silu with {LEVELS[level]}", bad)


def check_sampler(tmp: Path) -> None:
    n, draws = 50, 200000
    logits = torch.randn(n, generator=torch.Generator().manual_seed(5)) * 2
    (tmp / "logits").write_bytes(logits.numpy().tobytes())
    for temperature, k, p in [(1.0, -1, 1.0), (0.6, 20, 0.95), (1.5, 7, 1.0), (1.0, -1, 0.5), (0.8, 10, 0.3)]:
        # upstream's order: temperature, top-k, renormalise, top-p
        probs = torch.softmax(logits / temperature, 0)
        order = probs.argsort(descending=True)
        kept = probs[order]
        if k > 0:
            kept[k:] = 0
        kept = kept / kept.sum()
        kept[kept.cumsum(0) - kept > p] = 0
        want = torch.zeros(n)
        want[order] = kept / kept.sum()
        got = torch.tensor([int(x) for x in probe("sample", tmp / "logits", draws, temperature, k, p)[0].split()])
        spread = (want * (1 - want) / draws).sqrt()
        off = (got / draws - want).abs() > 5 * spread + 1e-9
        wrong = [f"token {i}: drawn {got[i] / draws:.5f}, expected {want[i]:.5f}" for i in off.nonzero().flatten()]
        report(f"sampler: temperature {temperature}, top-k {k}, top-p {p}", wrong)


exact_linear = torch.nn.functional.linear


def rounded(t: torch.Tensor) -> torch.Tensor:
    if nudges:
        t = t * (1 + NUDGE * torch.randn(t.shape, generator=nudges))
    return t.to(torch.bfloat16).to(torch.float32)


def rounded_linear(x: torch.Tensor, weight: torch.Tensor, bias=None) -> torch.Tensor:
    return exact_linear(x, weight, bias) if x.shape[-2] < AMX_FROM else exact_linear(rounded(x), rounded(weight), bias)


def rounded_attention(module, q, k, v, mask, scaling, **_):
    same = rounded if q.shape[2] >= AMX_FROM else lambda t: t
    # they are stored in bf16
    k, v = rounded(k), rounded(v)
    k, v = (t.repeat_interleave(module.num_key_value_groups, dim=1) for t in (k, v))
    scores = same(q) @ k.transpose(2, 3) * scaling
    weights = torch.softmax(scores if mask is None else scores + mask, -1)
    return (same(weights) @ v).transpose(1, 2).contiguous(), weights


@contextmanager
def rounding():
    """The reference rounds what source/kernel/ops.lphc rounds with AMX."""
    # the function, because the experts and the router are not Linear modules
    with (patch.object(torch.nn.functional, "linear", rounded_linear),
          patch.object(modeling_qwen3, "eager_attention_forward", rounded_attention),
          patch.object(modeling_qwen3_moe, "eager_attention_forward", rounded_attention)):
        yield


def answers(model: Path, prompts: list[list[int]], count: int,
            attention: str = "eager") -> list[tuple[list[int], list[float]]]:
    """Greedy answers of the reference in float32, and by how much each token beat the next one."""
    net = AutoModelForCausalLM.from_pretrained(model, dtype=torch.float32, attn_implementation=attention).eval()
    out = []
    for prompt in prompts:
        ids, margins, cache, feed = [], [], None, torch.tensor([prompt])
        with torch.no_grad():
            # in parts, since a matrix of tokens by tokens takes too much memory for a long prompt
            for at in range(0, len(prompt) - 1024, 1024):
                cache = net(feed[:, at:at + 1024], past_key_values=cache, use_cache=True, logits_to_keep=1).past_key_values
            feed = feed[:, cache.get_seq_length() if cache else 0:]
            for _ in range(count):
                step = net(feed, past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache = step.past_key_values
                top = step.logits[0, -1].topk(2)
                ids.append(int(top.indices[0]))
                margins.append(float(top.values[0] - top.values[1]))
                feed = torch.tensor([[ids[-1]]])
        out.append((ids, margins))
    return out


def within_rounding(model: Path, prompt: list[int], tokens: list[int]) -> bool:
    """Whether the reference begins its answer with `tokens`, or is undecided there, after a nudge."""
    global nudges
    try:
        for seed in range(ATTEMPTS):
            nudges = torch.Generator().manual_seed(seed)
            with rounding():
                (ids, margins), = answers(model, [prompt], len(tokens))
            at = next((k for k, (a, b) in enumerate(zip(tokens, ids)) if a != b), len(tokens) - 1)
            if tokens == ids or at == len(tokens) - 1 and margins[at] < UNDECIDED:
                return True
    finally:
        nudges = None
    return False


def check_products() -> None:
    _, *lines = probe("products")
    wrong: dict[int, list[str]] = {level: [] for level in range(cpu_level() + 1)}
    shapes = Counter(int(line.split()[0]) for line in lines)
    for line in lines:
        level, rows, outputs, inputs, *errors = line.split()
        for kind, e in zip(["float32", "bfloat16"], map(float, errors), strict=True):
            # a sum of 600 terms in float32 is off by a few units of 2^-24 = 6e-8
            if not 0 <= e < 3e-6:
                wrong[int(level)].append(f"{rows} rows, {outputs} x {inputs} in {kind}: "
                                         + ("a row depends on the others" if e < 0 else f"error {e}"))
    for level, bad in wrong.items():
        report(f"products with {LEVELS[level]}: {shapes[level]} shapes", bad)


def check_generation(name: str, model: Path, tmp: Path, prompts, count: int, settings,
                     reference: Path | None = None, context: int = 4096) -> None:
    (tmp / "ids.json").write_text(json.dumps(prompts))
    want = answers(reference or model, prompts, count, "eager" if context <= 4096 else "sdpa")
    exact = want
    for threads, slots, chunk, level in settings:
        if level > cpu_level():
            continue
        want = exact
        if level == AMX and context <= 4096:
            with rounding():
                want = answers(reference or model, prompts, count)
        got = probe("generate", model, tmp / "ids.json", threads, slots, chunk, count, level, context)
        wrong, cached = [], []
        for i, (line, (ids, margins)) in enumerate(zip(got, want, strict=True)):
            first, *tokens = map(int, line.split())
            cached.append(first)
            if level == AMX:
                agreed.append((next((k for k, (a, b) in enumerate(zip(tokens, ids)) if a != b), count), count))
            if tokens != ids:
                at = next((k for k, (a, b) in enumerate(zip(tokens, ids)) if a != b), min(len(tokens), len(ids)))
                long = context > 4096
                if level == AMX and (margins[min(at, count - 1)] < (UNDECIDED_LONG if long else UNDECIDED)
                                     or not long and at < len(tokens)
                                     and within_rounding(reference or model, prompts[i], tokens[:at + 1])):
                    continue
                wrong.append(f"prompt {i}: token {at} of {count} differs; the reference preferred its own by "
                             f"{margins[min(at, count - 1)]:.4f}")
        if len({t for ids, _ in want for t in ids}) < 10:
            wrong.append("the reference repeats itself too much for this to be a test")
        report(f"{name}: threads {threads}, slots {slots or 'all'}, chunk {chunk}, {LEVELS[level]}, cached {cached}", wrong)


def cpu_level() -> int:
    """The best of LEVELS that this processor has."""
    return int(probe("level")[0])


def check_weights(name: str, model: Path, reference: Path, tmp: Path) -> None:
    """Every matrix but the vocabulary's, bit for bit, as the kernels and as the embedding read it."""
    want = {k: v for k, v in load_file(reference / "model.safetensors").items() if v.ndim == 2 and v.shape[0] < 9999}
    (tmp / "names.json").write_text(json.dumps([[k, *v.shape] for k, v in want.items()]))
    for level in range(min(cpu_level(), AMX - 1) + 1):
        done = subprocess.run([PROBE, "weights", model, tmp / "names.json", str(level)], stdout=subprocess.PIPE,
                              check=True)
        got = torch.frombuffer(bytearray(done.stdout), dtype=torch.float32)
        wrong, at = [], 0
        for key, w in want.items():
            for way in ("kernel", "row reader"):
                mine = got[at:at + w.numel()].reshape(w.shape)
                at += w.numel()
                if not torch.equal(mine, w):
                    off = (mine != w).nonzero()
                    i, j = off[0].tolist()
                    wrong.append(f"{key} by the {way}: {len(off)} of {w.numel()} differ, first [{i}, {j}] "
                                 f"{mine[i, j]:.9g} for {w[i, j]:.9g}")
        report(f"{name}: the values of {len(want)} matrices, {LEVELS[level]}", wrong)


def check_quantized(dense: Path, tmp: Path, kinds: list[str]) -> None:
    rng = random.Random(4)
    prompts = [[rng.randrange(1000, 90000) for _ in range(n)] for n in (5, 150)]
    for kind in kinds:
        subprocess.run([sys.executable, Path(__file__).with_name("make_quantized.py"), tmp, dense, kind],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        model = tmp / kind if (tmp / kind).exists() else min(tmp.glob(kind + "*.gguf"))
        check_weights(kind, model, tmp / (kind + "-float"), tmp)
        check_generation(kind, model, tmp, prompts, 24,
                         [(4, 0, 64, -1), (4, 10, 64, 1), (2, 10, 7, 0), (3, 30, 0, -1), (4, 10, 0, AMX)],
                         tmp / (kind + "-float"))
        if kind == "Q4_K":
            check_tokenizer(dense, tmp, model)
            check_chat(dense, tmp, model)
        # some hundred MB each
        for path in tmp.glob(kind + "*"):
            shutil.rmtree(path) if path.is_dir() else path.unlink()


def main() -> None:
    dense = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        parts = sys.argv[2:] or ["products", "text", "sampler", "moe", "dense", "quantized", "long"]
        if "products" in parts:
            check_products()
            check_alone()
            check_curves()
            check_memory(tmp)
        if "text" in parts:
            check_tokenizer(dense, tmp)
            check_chat(dense, tmp)
        if "sampler" in parts:
            check_sampler(tmp)
        check_quantized(dense, tmp, KINDS if "quantized" in parts else [p for p in parts if p in KINDS])
        if "moe" in parts:
            rng = random.Random(3)
            long = [rng.randrange(1000, 100000) for _ in range(300)]
            # the third and fourth prompt share whole pages with the second
            prompts = [long[:1], long, long[:200] + long[:40], long, long[5:70]]
            for kind, settings in {"bfloat16": [(1, 0, 256, -1), (4, 0, 256, 1), (4, 7, 256, 0), (3, 1, 50, -1),
                                                (4, 20, 90, -1), (4, 7, 0, AMX)],
                                   "float16": [(4, 0, 256, -1), (4, 14, 0, -1)], "float32": [(4, 5, 256, 1)]}.items():
                moe = tmp / kind
                subprocess.run([sys.executable, Path(__file__).with_name("make_moe.py"), moe, dense, kind],
                               check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                check_generation(f"MoE in {kind}", moe, tmp, prompts, 24, settings)
        if "dense" in parts:
            tok = Tokenizer.from_file(str(dense / "tokenizer.json"))
            text = tok.encode((ROOT / "LICENSE").read_text()).ids
            prompts = [tok.encode("The capital of France is").ids, text[:400], text[:330] + text[:30], text[200:1200]]
            check_generation("dense", dense, tmp, prompts, 24,
                             [(4, 0, 256, -1), (3, 0, 100, 1), (4, 0, 300, 0), (4, 0, 0, AMX)])
        if "long" in parts:
            tok = Tokenizer.from_file(str(dense / "tokenizer.json"))
            text = tok.encode("\n".join(p.read_text() for p in sorted((ROOT / "source").rglob("*.lphc")))).ids
            check_generation("long, dense", dense, tmp, [text[:12000], text[:11500] + text[20000:20900]], 24,
                             [(4, 0, 0, -1), (4, 0, 2048, 1), (4, 0, 0, AMX)], context=16384)
            rng = random.Random(4)
            long = [rng.randrange(1000, 100000) for _ in range(12000)]
            moe = tmp / "long"
            subprocess.run([sys.executable, Path(__file__).with_name("make_moe.py"), moe, dense, "bfloat16"],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            check_generation("long, MoE", moe, tmp, [long, long[:11500] + long[:900]], 24,
                             [(4, 0, 0, -1), (4, 20, 0, -1), (3, 7, 500, 0)], context=16384)
    if agreed:
        same, of = map(sum, zip(*agreed))
        report(f"AMX: {same} of {of} tokens before an answer left the reference's", [] if same > of / 2 else ["too few"])
    print("failed" if failures else "all passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()

