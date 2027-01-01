"""Compare how requests of Anthropic's protocol are understood with upstream's conversion.

    python tests/parity/messages.py FREETOKEN_CHECKOUT

Needs pydantic. Random conversations of texts, thinking, tool calls, their results and late instructions have to become the
same messages, tools and switches as in upstream's anthropic_api.py. What is refused is tested in server.py.
"""
import json
import pathlib
import random
import subprocess
import sys
import tempfile
import types
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[2]
python = pathlib.Path(sys.argv[1]) / "python" / "freetoken"
# the packages themselves import the engine; only these modules are wanted
for name, path in (("freetoken", python), ("freetoken.server", python / "server"), ("freetoken.tokenizer", python / "tokenizer")):
    sys.modules[name] = types.ModuleType(name)
    sys.modules[name].__path__ = [str(path)]
for name in ("fastapi", "fastapi.exception_handlers", "fastapi.exceptions", "fastapi.responses", "freetoken.server.request_logger"):
    sys.modules[name] = mock.MagicMock()
generation = mock.MagicMock()
generation.render_messages = lambda messages: messages
generation.split_tool_lists = lambda tools, only: ([t for t in tools if only in (None, t["function"]["name"])],) * 2
sys.modules["freetoken.server.generation"] = generation
from freetoken.server.anthropic_api import convert_anthropic_prompt  # noqa: E402
from freetoken.server.anthropic_models import AnthropicMessagesRequest  # noqa: E402
from freetoken.tokenizer.inline_system import normalize_inline_system  # noqa: E402

random.seed(7)
TEXTS = ["", "Hello", "a \"b\" \\ c", "line\nline\n", "é😀 世界", "  spaces  ", "{\"x\": [1]}", "\x01\x7f"]
NAMES = ["get_weather", "f", "Read"]


def some(few=3):
    return random.randrange(few)


def value(depth=0):
    kind = random.randrange(7 if depth < 2 else 5)
    if kind == 5:
        return [value(depth + 1) for _ in range(some())]
    if kind == 6:
        return {random.choice(TEXTS) + str(i): value(depth + 1) for i in range(some())}
    return [random.choice(TEXTS), some(), 0.5, None, True][kind]


def arguments():
    return {f"k{i}": value() for i in range(some())}


def text():
    block = {"type": "text", "text": random.choice(TEXTS)}
    if random.random() < 0.3:
        block["cache_control"] = {"type": "ephemeral"}
    return block


def content():
    return random.choice(TEXTS) if random.random() < 0.4 else [text() for _ in range(some())]


def conversation():
    messages = [{"role": "system", "content": content()} for _ in range(some(2))]
    for turn in range(1 + some(4)):
        messages.append({"role": "user", "content": content()})
        calls = [{"type": "tool_use", "id": f"{turn}-{i}", "name": random.choice(NAMES), "input": arguments()} for i in range(some())]
        blocks = [{"type": "thinking", "thinking": random.choice(TEXTS), "signature": ""} for _ in range(some())]
        blocks += [{"type": "redacted_thinking", "data": "x"}] * some(2) + [text() for _ in range(some())] + calls
        messages.append({"role": "assistant", "content": blocks if calls or random.random() < 0.7 else content()})
        if random.random() < 0.3:
            messages.append({"role": "system", "content": content()})
        if calls:
            results = [{"type": "tool_result", "tool_use_id": c["id"], "content": random.choice([content(), None])} for c in calls]
            results[0]["is_error"] = random.random() < 0.5
            messages.append({"role": "user", "content": results + [text() for _ in range(some())]})
            if random.random() < 0.3:
                messages.append({"role": "system", "content": content()})
    return messages + [{"role": "user", "content": "Go on."}]


def request():
    body = {"model": random.choice(TEXTS), "max_tokens": 1 + some(), "messages": conversation()}
    if random.random() < 0.7:
        body["system"] = content()
    if random.random() < 0.7:
        body["tools"] = [{"name": n, "input_schema": random.choice([{}, {"type": "object", "properties": arguments()}, arguments()])}
                         for n in NAMES]
        body["tools"][0]["description"] = random.choice(TEXTS)
        if random.random() < 0.7:
            body["tool_choice"] = random.choice([{"type": t} for t in ("auto", "any", "none")] + [{"type": "tool", "name": "f"}])
    if random.random() < 0.7:
        body["thinking"] = {"type": random.choice(["enabled", "disabled", "adaptive"]), "budget_tokens": 1024}
    for key, v in (("temperature", 0.5), ("top_k", 20), ("top_p", 0.9), ("stop_sequences", ["a", "b\n"]), ("stream", True)):
        if random.random() < 0.3:
            body[key] = v
    return body


def plain(messages):
    """Messages without what makes no difference to a template."""
    out = []
    for m in messages:
        m = dict(m)
        if isinstance(m.get("content"), list):
            m["content"] = "".join(p["text"] for p in m["content"])
        for c in m.get("tool_calls", []):
            if isinstance(c["function"]["arguments"], str):
                c["function"]["arguments"] = json.loads(c["function"]["arguments"])
        out.append(m)
    return out


def expected(body):
    messages, tools, _, switches = convert_anthropic_prompt(AnthropicMessagesRequest(**json.loads(json.dumps(body))))
    # a first message that is no system message makes upstream fold later ones; Qwen's templates do not need that
    lead = [] if messages[0]["role"] == "system" else [{"role": "system", "content": "lead"}]
    messages = normalize_inline_system(lead + messages, "preserve")[len(lead):]
    return plain(messages), tools or [], switches.get("enable_thinking")


def seen(body):
    tools, choice = body.get("tools", []), body.get("tool_choice")
    for t in tools:
        t["function"].setdefault("description", None)
    if choice == "none":
        tools = []
    elif isinstance(choice, dict):
        tools = [t for t in tools if t["function"]["name"] == choice["function"]["name"]]
    thinking = {"enabled": True, "disabled": False, None: None}[body.get("thinking", {}).get("type")]
    return plain(body["messages"]), tools, thinking


requests = [request() for _ in range(2000)]
with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
    json.dump(requests, f)
    f.flush()
    lines = subprocess.run([ROOT / "build/probe", "messages", f.name], capture_output=True, check=True).stdout.decode().split("\n")[:-1]
assert len(lines) == len(requests), (len(lines), len(requests))
failures = 0
for body, line in zip(requests, lines):
    got = None if line.startswith("error") else json.loads(line)
    good = got is not None and seen(got) == expected(body) and all(
        got.get(new) == body.get(old) for old, new in (
            ("model", "model"), ("max_tokens", "max_tokens"), ("temperature", "temperature"), ("top_k", "top_k"),
            ("top_p", "top_p"), ("stop_sequences", "stop"), ("stream", "stream")))
    if not good:
        failures += 1
        if failures < 4:
            print("FAIL ", json.dumps(body), "\n  got ", line, "\n  want", json.dumps(expected(body)))
print(f"{failures} of {len(requests)} differ" if failures else f"ok    {len(requests)} requests\nall passed")
sys.exit(1 if failures else 0)
