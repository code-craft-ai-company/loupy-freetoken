#!/usr/bin/env python3
"""Compare the port with Hugging Face transformers and tokenizers: tests/parity/run.py QWEN3_DIR

QWEN3_DIR is a dense Qwen3 checkpoint, for example Qwen/Qwen3-0.6B. The MoE cases use a small random model that
make_moe.py writes. Needs torch, transformers, tokenizers and jinja2, and `tools/build.sh tests/parity/probe.lphc
build/probe` first.
"""

import json
import random
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
PROBE = ROOT / "build/probe"
failures = 0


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
    # NUL separates the documents; NFC is not ported
    return [unicodedata.normalize("NFC", t.replace("\0", "")) for t in texts]


def check_tokenizer(model: Path, tmp: Path) -> None:
    texts = corpus()
    (tmp / "corpus").write_bytes("\0".join(texts).encode())
    reference = Tokenizer.from_file(str(model / "tokenizer.json"))
    got = probe("tokenize", model, tmp / "corpus")
    wrong = [] if len(got) == len(texts) else [f"{len(got)} answers for {len(texts)} texts"]
    for text, line in zip(texts, got):
        want = reference.encode(text, add_special_tokens=False).ids
        if [int(x) for x in line.split()] != want:
            wrong.append(f"{text[:80]!r}")
    report(f"tokenizer: {len(texts)} texts, {sum(map(len, texts))} characters", wrong)


def check_chat(model: Path, tmp: Path) -> None:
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
    for r, line in zip(requests, probe("chat", model, tmp / "chat.json"), strict=True):
        want = reference.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True,
                                             **r.get("chat_template_kwargs", {}))
        if json.loads(line) != want:
            wrong.append(f"{want!r} != {line}")
    report(f"chat template: {len(requests)} requests", wrong)


def answers(model: Path, prompts: list[list[int]], count: int) -> list[tuple[list[int], list[float]]]:
    """Greedy answers of the reference in float32, and by how much each token beat the next one."""
    net = AutoModelForCausalLM.from_pretrained(model, dtype=torch.float32, attn_implementation="eager").eval()
    out = []
    for prompt in prompts:
        ids, margins, cache, feed = [], [], None, torch.tensor([prompt])
        with torch.no_grad():
            for _ in range(count):
                step = net(feed, past_key_values=cache, use_cache=True)
                cache = step.past_key_values
                top = step.logits[0, -1].topk(2)
                ids.append(int(top.indices[0]))
                margins.append(float(top.values[0] - top.values[1]))
                feed = torch.tensor([[ids[-1]]])
        out.append((ids, margins))
    return out


def check_generation(name: str, model: Path, tmp: Path, prompts, count: int, settings) -> None:
    (tmp / "ids.json").write_text(json.dumps(prompts))
    want = answers(model, prompts, count)
    for threads, slots, chunk in settings:
        got = probe("generate", model, tmp / "ids.json", threads, slots, chunk, count)
        wrong, cached = [], []
        for i, (line, (ids, margins)) in enumerate(zip(got, want, strict=True)):
            first, *tokens = map(int, line.split())
            cached.append(first)
            if tokens != ids:
                at = next((k for k, (a, b) in enumerate(zip(tokens, ids)) if a != b), min(len(tokens), len(ids)))
                wrong.append(f"prompt {i}: token {at} of {count} differs; the reference preferred its own by "
                             f"{margins[min(at, count - 1)]:.4f}")
        report(f"{name}: threads {threads}, slots {slots or 'all'}, chunk {chunk}, cached {cached}", wrong)


def main() -> None:
    dense = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        check_tokenizer(dense, tmp)
        check_chat(dense, tmp)
        moe = tmp / "moe"
        subprocess.run([sys.executable, Path(__file__).with_name("make_moe.py"), moe, dense], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        rng = random.Random(3)
        long = [rng.randrange(1000, 100000) for _ in range(300)]
        # the third and fourth prompt share whole pages with the second
        prompts = [long[:1], long, long[:200] + long[:40], long, long[5:70]]
        check_generation("MoE", moe, tmp, prompts, 24, [(1, 0, 256), (4, 0, 256), (4, 7, 256), (3, 1, 50)])
        tok = Tokenizer.from_file(str(dense / "tokenizer.json"))
        readme = tok.encode((ROOT / "LICENSE").read_text()).ids
        prompts = [tok.encode("The capital of France is").ids, readme[:400], readme[:330] + readme[:30]]
        check_generation("dense", dense, tmp, prompts, 24, [(4, 0, 256), (2, 0, 100)])
    print("failed" if failures else "all passed")
    sys.exit(1 if failures else 0)


main()
