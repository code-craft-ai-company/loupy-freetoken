"""Compare the parser of tool calls with upstream's.

    python tests/parity/tools.py FREETOKEN_CHECKOUT

Needs pydantic and partial-json-parser. Every answer is cut into random pieces. However it is cut, the events must join
to the same calls and text, and the calls must be those of upstream's parser for whole answers. Answers that end too
early must still give arguments that are valid JSON.
"""
import json
import pathlib
import random
import subprocess
import sys
import tempfile
import types

ROOT = pathlib.Path(__file__).resolve().parents[2]
python = pathlib.Path(sys.argv[1]) / "python" / "freetoken"
# the packages themselves import the engine; only these modules are wanted
for name, path in (("freetoken", python), ("freetoken.server", python / "server")):
    sys.modules[name] = types.ModuleType(name)
    sys.modules[name].__path__ = [str(path)]
from freetoken.server.function_call_parser import FunctionCallParser  # noqa: E402
from freetoken.server.reasoning_parser import Qwen3ReasoningParser  # noqa: E402

random.seed(5)
JSON, XML = 0, 1
PARSER = {JSON: "qwen25", XML: "qwen3_coder"}
TYPES = {"s": "string", "i": "integer", "f": "number", "b": "boolean", "o": "object", "a": "array"}
TOOLS = [{"type": "function", "function": {"name": n, "parameters": {
    "type": "object", "properties": {k: {"type": t} for k, t in TYPES.items()}}}} for n in ("get_weather", "f")]
TOOLS.append({"type": "function", "function": {"name": "bare"}})
STRINGS = ["", "Paris", "a \"b\" \\ c", "line\nline\n\n", "é😀 世界", "<b>x</b> </ <tool", "{\"x\": [1]}", "tab\there",
           "null-ish", "\n  indented\n", "x < y && y > z", "\x01\x7f"]


def value(kind, depth=0):
    if kind == "s":
        return random.choice(STRINGS)
    if kind == "i":
        return random.choice([0, -1, 42, 12345678901234567890])
    if kind == "f":
        return random.choice([0.5, -1.25, 1e-7, 3])
    if kind == "b":
        return random.random() < 0.5
    size = random.randrange(0, 3 if depth < 3 else 1)
    inner = [value(random.choice("sifboa"), depth + 1) if random.random() < 0.9 else None for _ in range(size)]
    return inner if kind == "a" else {random.choice(STRINGS) + str(i): v for i, v in enumerate(inner)}


def arguments():
    keys = random.sample(list(TYPES), random.randrange(0, 5))
    return {k: value(k) for k in keys}


def call(form):
    name, args = random.choice(["get_weather", "f", "bare", "un:known"]), arguments()
    if form == JSON:
        style = dict(ensure_ascii=random.random() < 0.3, indent=random.choice([None, None, 2]))
        key = "arguments" if random.random() < 0.85 else "parameters"
        body = {"name": name, key: args}
        if random.random() < 0.15:
            body = {key: args, "name": name}
        elif random.random() < 0.1:
            body = [body, {"name": "f", "arguments": arguments()}]
        return "<tool_call>\n" + json.dumps(body, **style) + "\n</tool_call>"
    out = f"<tool_call>\n<function={name}>\n"
    for k, v in args.items():
        shown = v if isinstance(v, str) else repr(v) if random.random() < 0.3 else json.dumps(v)
        out += f"<parameter={k}>\n{shown}\n</parameter>\n"
    return out + "</function>\n</tool_call>"


def answer(form):
    text = random.choice(["", "", "I will look.\n\n", "Is 1 < 2? <b>Yes</b>.\n"])
    text += "\n".join(call(form) for _ in range(random.randrange(1, 4)))
    return text + random.choice(["", "", "", "\n", "\nDone."])


def cut(text):
    size = random.choice([1, 3, 8, 40, 10**6])
    out = []
    while text:
        n = random.randint(1, size)
        out.append(text[:n])
        text = text[n:]
    return out


def probe(form, answers):
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8") as f:
        json.dump([[TOOLS, a] for a in answers], f, ensure_ascii=random.random() < 0.5)
        f.flush()
        run = subprocess.run([ROOT / "build/probe", "calls", str(form), f.name], capture_output=True, check=True)
    return [json.loads(line) for line in run.stdout.decode().splitlines()]


def joined(events):
    text, calls, parts = "", [], None
    for kind, s in events:
        if kind == 0:
            assert parts is None, "text inside a call"
            text += s
        elif kind == 1:
            assert parts is None, "a call inside a call"
            calls.append([s, ""])
            parts = calls[-1]
        elif kind == 2:
            parts[1] += s
        else:
            json.loads(parts[1])
            parts = None
    assert parts is None, "an open call"
    return text, calls


failures = 0


def report(what, *more):
    global failures
    failures += 1
    if failures <= 5:
        print("FAILED", what, *map(repr, more), sep="\n  ")


for form in (JSON, XML):
    texts = [answer(form) for _ in range(1500)]
    # upstream's own parser for whole answers is the reference
    got = [joined(e) for e in probe(form, [cut(t) for t in texts])]
    before = failures
    for text, (plain, calls) in zip(texts, got):
        want = FunctionCallParser(TOOLS, PARSER[form]).parse_non_stream(text)
        # upstream's two parsers keep different line breaks around the calls
        expected = [(c.name, json.loads(c.parameters)) for c in want.calls]
        if [(n, json.loads(a)) for n, a in calls] != expected or plain.split() != (want.normal_text or "").split():
            report("upstream", text, (plain, calls), (want.normal_text, expected))
    print(f"{PARSER[form]}: {len(texts)} answers, {failures - before} different from upstream")

    # answers that are cut off or damaged: only the parser itself is the measure
    odd = []
    for _ in range(3000):
        text = answer(form)
        kind = random.random()
        if kind < 0.5:
            text = text[:random.randrange(len(text) + 1)]
        else:
            for _ in range(random.randint(1, 4)):
                at = random.randrange(len(text) + 1)
                more = random.choice(["", "<tool_call>", "</tool_call>", "<function=", "</function>", "\"", "}", "{", "\\",
                                      "</parameter>", "<parameter=x>", ",", "'", "\n"])
                text = text[:at] + more + text[at + random.randrange(0, 6):]
        odd.append(text)
    once = [joined(e) for e in probe(form, [[t] if t else [] for t in odd])]
    again = [joined(e) for e in probe(form, [cut(t) for t in odd])]
    for text, a, b in zip(odd, once, again):
        if a != b:
            report("depends on the pieces", text, a, b)
    print(f"{PARSER[form]}: {len(odd)} damaged answers")

# reasoning that ends with </think>, with a call instead of it, or not at all, cut the same way for both
before, cases = failures, []
for _ in range(1500):
    parts = random.choices(["Let me see. ", "a < b", "<", "\n\n", "é😀", "x" * 300, "<tool_call>", "</tool_call>", "</think>",
                            "<think>"], [6, 3, 2, 3, 2, 2, 2, 1, 1, 1], k=random.randrange(0, 12))
    cases.append(cut("".join(parts)))
with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8") as f:
    json.dump(cases, f)
    f.flush()
    run = subprocess.run([ROOT / "build/probe", "reasoning", f.name], capture_output=True, check=True)
for case, line in zip(cases, run.stdout.decode().splitlines(), strict=True):
    parser = Qwen3ReasoningParser(force_reasoning=True)
    found = [parser.parse_streaming_increment(c) for c in case] + [parser.flush()]
    want = ["".join(r.reasoning_text for r in found), "".join(r.normal_text for r in found)]
    if json.loads(line) != want:
        report("reasoning", case, json.loads(line), want)
print(f"reasoning: {len(cases)} answers, {failures - before} different from upstream")

print("failed" if failures else "all passed")
sys.exit(1 if failures else 0)
