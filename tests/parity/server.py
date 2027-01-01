#!/usr/bin/env python3
"""Drive `ft serve` over HTTP: tests/parity/server.py QWEN3_DIR [constrained] (needs `tools/build.sh` first; no packages)."""

import http.client
import json
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

FT = Path(__file__).resolve().parents[2] / "build/ft"
failures = 0


def check(name: str, good: bool, seen="") -> None:
    global failures
    failures += not good
    print(("ok    " if good else "FAIL  ") + name + ("" if good else f"\n      {seen!r}"[:600]), flush=True)


def call(method: str, path: str, body=None, raw: bytes | None = None):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=60)
    c.request(method, path, raw if raw is not None else json.dumps(body) if body is not None else None)
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def post(path: str, **body):
    status, data = call("POST", path, {"model": "m", "temperature": 0, **body})
    return status, json.loads(data)


def events(path: str, **body) -> list:
    status, data = call("POST", path, {"model": "m", "temperature": 0, "stream": True, **body})
    parts = data.decode().split("\n\n")
    assert status == 200 and parts[-1] == "" and all(p.startswith("data: ") for p in parts[:-1]), data
    return [p[6:] if p == "data: [DONE]" else json.loads(p[6:]) for p in parts[:-1]]


def raw(data: bytes, wait: float = 5) -> bytes:
    with socket.create_connection(("127.0.0.1", PORT), timeout=wait) as s:
        s.sendall(data)
        out = b""
        try:
            while chunk := s.recv(65536):
                out += chunk
        except (TimeoutError, ConnectionResetError):
            pass
    return out


def resident(pid: int) -> int:
    return int(next(l for l in open(f"/proc/{pid}/status") if l.startswith("VmRSS")).split()[1])


def message_events(**body) -> list:
    """The events of a streamed message; fails unless they have the form and the order of the protocol."""
    status, data = call("POST", "/v1/messages", {"model": "m", "temperature": 0, "stream": True, **body})
    out = []
    for part in data.decode().split("\n\n")[:-1]:
        name, line = part.split("\n")
        out.append(json.loads(line.removeprefix("data: ")))
        assert status == 200 and name == "event: " + out[-1]["type"], part
    assert out[0]["type"] == "message_start" and [e["type"] for e in out[-2:]] == ["message_delta", "message_stop"], out
    opened = -1
    inside = False
    for e in out[1:-2]:
        if e["type"] == "content_block_start":
            opened += 1
        assert inside == (e["type"] != "content_block_start") and e["index"] == opened, out
        inside = e["type"] != "content_block_stop"
    assert not inside, out
    return out


def message_of(events: list) -> tuple:
    """(content, stop_reason, stop_sequence, output_tokens) as a client puts them together."""
    content = []
    for e in events:
        if e["type"] == "content_block_start":
            content.append(dict(e["content_block"]))
            inputs = ""
        elif e["type"] == "content_block_delta":
            for key, piece in e["delta"].items():
                if key == "partial_json":
                    inputs += piece
                elif key != "type":
                    content[-1][key] += piece
        elif e["type"] == "content_block_stop" and content[-1]["type"] == "tool_use":
            content[-1]["input"] = json.loads(inputs)
    end = events[-2]
    return content, end["delta"]["stop_reason"], end["delta"]["stop_sequence"], end["usage"]["output_tokens"]


def same_message(whole: dict, events: list) -> bool:
    """Whether both kinds of answer say the same, but for the blanks around texts and the random ids."""
    def plain(content):
        return [{k: v.strip() if k in ("text", "thinking") else v for k, v in b.items() if k != "id"} for b in content]
    content, *rest = message_of(events)
    return plain(content) == plain(whole["content"]) and rest == [
        whole["stop_reason"], whole["stop_sequence"], whole["usage"]["output_tokens"]]


def run_messages() -> None:
    """Anthropic's protocol."""
    path, calm = "/v1/messages", {"thinking": {"type": "disabled"}}
    ask = [{"role": "user", "content": "What is the capital of France? One word."}]
    s, a = post(path, messages=ask, max_tokens=20, **calm)
    check("message", s == 200 and a["type"] == "message" and a["role"] == "assistant" and a["model"] == "m"
          and a["content"] == [{"type": "text", "text": "Paris."}] and a["stop_reason"] == "end_turn"
          and a["stop_sequence"] is None and a["usage"]["output_tokens"] == 3, a)
    parts = message_events(messages=ask, max_tokens=20, **calm)
    check("message stream", same_message(a, parts), parts)
    chat = post("/v1/chat/completions", messages=ask, max_tokens=20, **calm)[1]
    s, count = post(path + "/count_tokens", messages=ask, **calm)
    check("count_tokens", s == 200 and count == {"input_tokens": chat["usage"]["prompt_tokens"]}, count)

    for name, body, reason in (("thinking", dict(max_tokens=300), "end_turn"), ("thinking is cut", dict(max_tokens=24), "max_tokens")):
        s, a = post(path, messages=ask, **body)
        parts = message_events(messages=ask, **body)
        check(f"message: {name}", s == 200 and a["content"][0]["type"] == "thinking" and a["content"][0]["signature"] == ""
              and a["stop_reason"] == reason and same_message(a, parts), (a, parts[-6:]))
    body = dict(messages=[{"role": "user", "content": "Count from 1 to 9 with commas."}], max_tokens=40, stop_sequences=["5", "x"], **calm)
    s, a = post(path, **body)
    check("message: stop sequence", a["stop_reason"] == "stop_sequence" and a["stop_sequence"] == "5"
          and "4" in a["content"][0]["text"] and "5" not in a["content"][0]["text"] and same_message(a, message_events(**body)), a)

    tools = [{"name": "get_weather", "description": "Get the current weather of a city",
              "input_schema": {"properties": {"city": {"type": "string"}}, "required": ["city"]}}]
    talk = [{"role": "user", "content": [{"type": "text", "text": "What is the weather in Paris?", "cache_control": {"type": "ephemeral"}}]}]
    s, a = post(path, messages=talk, tools=tools, max_tokens=60, **calm)
    made = a["content"][-1]
    check("message: tool use", s == 200 and a["stop_reason"] == "tool_use" and len(a["content"]) == 1 and made["name"] == "get_weather"
          and made["input"] == {"city": "Paris"} and made["id"].startswith("toolu_")
          and same_message(a, message_events(messages=talk, tools=tools, max_tokens=60, **calm)), a)
    s, a = post(path, messages=talk, tools=tools, max_tokens=300)
    parts = message_events(messages=talk, tools=tools, max_tokens=300)
    check("message: tool use after thinking", [b["type"] for b in a["content"]] == ["thinking", "tool_use"] and same_message(a, parts), a)
    back = talk + [{"role": "assistant", "content": a["content"]}, {"role": "system", "content": "Be brief."}, {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": a["content"][-1]["id"], "content": [{"type": "text", "text": "17 degrees, rain"}]}]}]
    s, b = post(path, messages=back, tools=tools, max_tokens=60, **calm)
    check("message: answer from the result", s == 200 and "17" in b["content"][-1]["text"] and b["stop_reason"] == "end_turn", b)
    both = tools + [{"name": "f", "input_schema": {"type": "object"}}]
    one = post(path, messages=talk, tools=both, tool_choice={"type": "tool", "name": "get_weather"}, max_tokens=60, **calm)[1]
    check("message: tool_choice", one["stop_reason"] == "tool_use" and one["content"][0]["input"] == {"city": "Paris"}, one)
    none = [post(path + "/count_tokens", messages=talk, **m)[1] for m in ({}, dict(tools=tools, tool_choice={"type": "none"}))]
    check("message: tool_choice none", none[0] == none[1], none)

    long = "The quick brown fox jumps over the lazy dog. " * 20
    seen = []
    for stamp in ("a", "b"):
        seen.append(post(path, messages=ask, max_tokens=1, system=[
            {"type": "text", "text": f"x-anthropic-billing-header: {stamp};"}, {"type": "text", "text": long}])[1]["usage"])
    check("message: accounting is no part of the prompt", seen[0]["input_tokens"] == seen[1]["input_tokens"]
          + seen[1]["cache_read_input_tokens"] - seen[0]["cache_read_input_tokens"] and seen[1]["cache_read_input_tokens"] >= 192, seen)

    def user(*blocks):
        return dict(messages=[{"role": "user", "content": list(blocks)}])
    for name, body in {
        "no max_tokens": dict(messages=ask, max_tokens=None),
        "no messages": dict(messages=[]),
        "nothing in the messages": user({"type": "text", "text": ""}),
        "unknown role": dict(messages=[{"role": "tool", "content": "x"}]),
        "image": user({"type": "image", "source": {"type": "url", "url": "x"}}),
        "document": user({"type": "document"}),
        "image in a result": user({"type": "tool_result", "tool_use_id": "1", "content": [{"type": "image"}]}),
        "tool use by the user": user({"type": "tool_use", "name": "f", "input": {}}),
        "input of a wrong type": dict(messages=[{"role": "assistant", "content": [{"type": "tool_use", "name": "f", "input": [1]}]}]),
        "content of a wrong type": dict(messages=[{"role": "user", "content": 3}]),
        "a block that is no object": user("x"),
        "a tool of Anthropic's": dict(messages=ask, tools=[{"type": "web_search_20250305", "name": "web_search"}]),
        "a tool without a schema": dict(messages=ask, tools=[{"name": "f"}]),
        "a tool without a name": dict(messages=ask, tools=[{"input_schema": {}}]),
        "tool_choice type": dict(messages=ask, tools=tools, tool_choice={"type": "maybe"}),
        "tool_choice of an unknown tool": dict(messages=ask, tools=tools, tool_choice={"type": "tool", "name": "g"}),
        "stop_sequences": dict(messages=ask, stop_sequences="x"),
        "output format": dict(messages=ask, output_config={"format": {"type": "json_schema"}}),
        "mcp_servers": dict(messages=ask, mcp_servers=[{}]),
        "too long": dict(messages=[{"role": "user", "content": "word " * 5000}]),
        "too long, streamed": dict(messages=[{"role": "user", "content": "word " * 5000}], stream=True),
    }.items():
        s, a = post(path, **{"max_tokens": 9, **body})
        check(f"message, 400: {name}", s == 400 and a["type"] == "error" and a["error"]["type"] == "invalid_request_error"
              and a["error"]["message"], a)
    s, a = post(path, messages=[{"role": "user", "content": "word " * 5000}], max_tokens=9)
    check("message: clients know the words for too long", a["error"]["message"].startswith("prompt is too long: 50"), a)
    s, data = call("POST", path, raw=b'{"a":')
    check("message, 400: broken JSON", s == 400 and json.loads(data)["type"] == "error", data)
    s, data = call("GET", path)
    check("message, 405", s == 405 and json.loads(data)["type"] == "error", data)


def run(pid: int) -> None:
    chat, text = "/v1/chat/completions", "/v1/completions"
    ask = [{"role": "user", "content": "What is the capital of France? One word."}]
    calm = {"chat_template_kwargs": {"enable_thinking": False}}

    check("health", call("GET", "/health")[0] == 200)
    models = json.loads(call("GET", "/v1/models")[1])
    check("models", models["data"][0]["id"] == "tiny" and models["data"][0]["context_length"] == 512, models)

    s, a = post(chat, messages=ask, max_tokens=20, **calm)
    check("chat", s == 200 and a["choices"][0]["message"] == {"role": "assistant", "content": "Paris."}
          and a["choices"][0]["finish_reason"] == "stop" and a["usage"]["completion_tokens"] == 3, a)
    parts = events(chat, messages=ask, max_tokens=20, stream_options={"include_usage": True}, **calm)
    joined = "".join(p["choices"][0]["delta"].get("content", "") for p in parts[:-1] if p["choices"])
    check("chat stream", joined == "Paris." and parts[-1] == "[DONE]" and parts[-2]["usage"]["completion_tokens"] == 3
          and parts[-3]["choices"][0]["finish_reason"] == "stop", parts)

    s, a = post(chat, messages=ask, max_tokens=24)
    m = a["choices"][0]["message"]
    check("thinking is cut by max_tokens", s == 200 and m["content"] == "" and m["reasoning_content"]
          and a["choices"][0]["finish_reason"] == "length" and "<think>" not in m["reasoning_content"], a)
    parts = events(chat, messages=ask, max_tokens=24)
    joined = "".join(p["choices"][0]["delta"].get("reasoning_content", "") for p in parts[:-1])
    check("thinking stream", joined.strip() == m["reasoning_content"], (joined, m))

    s, a = post(text, prompt="1, 2, 3, 4,", max_tokens=12)
    full = a["choices"][0]["text"]
    check("completion", s == 200 and full.startswith(" 5, 6"), a)
    s, a = post(text, prompt="1, 2, 3, 4,", max_tokens=12, stop=[", 7", "nothing"])
    check("stop string", a["choices"][0]["text"] == " 5, 6" and a["choices"][0]["finish_reason"] == "stop", a)
    parts = events(text, prompt="1, 2, 3, 4,", max_tokens=12, stop=", 7")
    check("stop string stream", "".join(p["choices"][0]["text"] for p in parts[:-1]) == " 5, 6", parts)
    parts = events(text, prompt="Emoji only: 😀 😃 😄 😁", max_tokens=16)
    check("no split characters", "\ufffd" not in "".join(p["choices"][0]["text"] for p in parts[:-1]), parts)
    long = "The quick brown fox jumps over the lazy dog. " * 30
    post(text, prompt=long, max_tokens=1)
    s, a = post(text, prompt=long, max_tokens=1)
    check("cached tokens", a["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0) >= 256, a)
    one = post(text, prompt="Once", max_tokens=8, temperature=1, seed=4)[1]["choices"][0]["text"]
    two = post(text, prompt="Once", max_tokens=8, temperature=1, seed=4)[1]["choices"][0]["text"]
    check("seed repeats", one == two, (one, two))

    s, a = post(chat, max_tokens=20, thinking={"type": "disabled"}, messages=[
        {"role": "user", "content": [{"type": "text", "text": "Weather in Paris?"}]},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "1", "type": "function", "function": {"name": "weather", "arguments": '{"city": "Paris"}'}}]},
        {"role": "tool", "tool_call_id": "1", "content": "17 degrees, rain"}])
    check("tool result in the history", s == 200 and "17" in a["choices"][0]["message"]["content"], a)

    tools = [{"type": "function", "function": {
        "name": "get_weather", "description": "Get the current weather of a city", "strict": True,
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    talk = [{"role": "user", "content": "What is the weather in Paris?"}]
    s, a = post(chat, messages=talk, tools=tools, max_tokens=60, **calm)
    m = a["choices"][0]["message"]
    made = m.get("tool_calls", [{}])
    check("tool call", s == 200 and a["choices"][0]["finish_reason"] == "tool_calls" and len(made) == 1
          and made[0]["type"] == "function" and made[0]["function"]["name"] == "get_weather" and made[0]["id"]
          and json.loads(made[0]["function"]["arguments"]) == {"city": "Paris"} and m["content"] == "", a)
    parts = events(chat, messages=talk, tools=tools, max_tokens=60, **calm)
    deltas = [c for p in parts[:-1] for c in p["choices"][0]["delta"].get("tool_calls", [])]
    check("tool call stream", parts[-2]["choices"][0]["finish_reason"] == "tool_calls" and deltas[0]["id"]
          and deltas[0]["function"] == {"name": "get_weather", "arguments": ""} and len(deltas) > 2
          and "".join(d["function"]["arguments"] for d in deltas) == made[0]["function"]["arguments"]
          and not any(p["choices"][0]["delta"].get("content") for p in parts[:-1]), parts)
    s, a = post(chat, tools=tools, max_tokens=40, **calm, messages=talk + [
        m, {"role": "tool", "tool_call_id": made[0].get("id"), "content": "17 degrees, rain"}])
    check("answer from the result of the call", s == 200 and "17" in a["choices"][0]["message"]["content"]
          and "tool_calls" not in a["choices"][0]["message"], a)
    s, a = post(chat, messages=talk, tools=tools, max_tokens=250)
    m = a["choices"][0]["message"]
    check("tool call after thinking", m.get("tool_calls") and m["reasoning_content"]
          and "<tool_call>" not in m["reasoning_content"] + m["content"], a)
    s, a = post(chat, messages=talk, tools=tools, max_tokens=16, **calm)
    made = a["choices"][0]["message"].get("tool_calls")
    check("tool call that is cut off", a["choices"][0]["finish_reason"] == "length" and made
          and isinstance(json.loads(made[0]["function"]["arguments"]), dict), a)
    bare = post(chat, messages=talk, max_tokens=8, **calm)[1]
    none = post(chat, messages=talk, tools=tools, tool_choice="none", max_tokens=8, **calm)[1]
    check("tool_choice none", none["choices"][0]["message"] == bare["choices"][0]["message"], (bare, none))
    other = {"type": "function", "function": {"name": "f"}}
    one = {"type": "function", "function": {"name": "get_weather"}}
    s, a = post(chat, messages=talk, tools=tools + [other], tool_choice=one, max_tokens=60, **calm)
    alone = post(chat, messages=talk, tools=tools, max_tokens=60, **calm)[1]
    check("tool_choice names a function", s == 200 and a["usage"]["prompt_tokens"] == alone["usage"]["prompt_tokens"], a)

    run_messages()

    refused = {
        "tools of a wrong type": dict(messages=ask, tools="f"),
        "tool without a function": dict(messages=ask, tools=[{"type": "function"}]),
        "tool without a name": dict(messages=ask, tools=[{"type": "function", "function": {}}]),
        "tool of another type": dict(messages=ask, tools=[{"type": "web_search", "function": {"name": "f"}}]),
        "tool parameters": dict(messages=ask, tools=[{"function": {"name": "f", "parameters": [1]}}]),
        "tool_choice word": dict(messages=ask, tools=tools, tool_choice="maybe"),
        "tool_choice of an unknown function": dict(messages=ask, tools=tools, tool_choice=other),
        "functions": dict(messages=ask, functions=[{"name": "f"}]),
        "n": dict(messages=ask, n=2),
        "no messages": dict(messages=[]),
        "messages of a wrong type": dict(messages=[1]),
        "tool calls of a wrong shape": dict(messages=[{"role": "assistant", "tool_calls": {"id": ""}}]),
        "tool call without a function": dict(messages=[{"role": "assistant", "tool_calls": ["x"]}]),
        "content object": dict(messages=[{"role": "user", "content": {"a": 1}}]),
        "template arguments of a wrong shape": dict(messages=ask, chat_template_kwargs=["x"]),
        "unknown role": dict(messages=[{"role": "robot", "content": "x"}]),
        "template override": dict(messages=ask, chat_template_kwargs={"chat_template": "x"}),
        "thinking type": dict(messages=ask, thinking={"type": "maybe"}),
        "image": dict(messages=[{"role": "user", "content": [{"type": "image_url"}]}]),
        "max_tokens 0": dict(messages=ask, max_tokens=0),
        "max_tokens text": dict(messages=ask, max_tokens="9"),
        "max_tokens huge": dict(messages=ask, max_tokens=10**30),
        "penalty": dict(messages=ask, presence_penalty=3),
        "too long": dict(messages=[{"role": "user", "content": "word " * 5000}]),
    }
    for name, body in refused.items():
        s, a = post(chat, **body)
        check(f"400: {name}", s == 400 and a["error"]["message"], a)
    for name, data in {"empty body": b"", "broken JSON": b'{"a":', "not UTF-8": b'{"messages": "\xff\xfe"}',
                       "deep": b"[" * 100000, "a number": b"3"}.items():
        check(f"400: {name}", call("POST", chat, raw=data)[0] == 400)
    check("404", call("GET", "/nope")[0] == 404)
    check("405", call("GET", chat)[0] == 405)

    head = b"POST /v1/completions HTTP/1.1\r\n"
    check("malformed head", raw(b"hello\r\n\r\n").startswith(b"HTTP/1.1 400"))
    check("negative length", raw(head + b"Content-Length: -5\r\n\r\n").startswith(b"HTTP/1.1 400"))
    check("huge length", raw(head + b"Content-Length: 99999999999\r\n\r\n").startswith(b"HTTP/1.1 413"))
    check("chunked", raw(head + b"Transfer-Encoding: chunked\r\n\r\n").startswith(b"HTTP/1.1 411"))
    check("endless head", raw(b"GET / HTTP/1.1\r\nX: " + b"a" * 70000).startswith((b"HTTP/1.1 431", b"")))
    body = json.dumps({"prompt": "a", "max_tokens": 1}).encode()
    whole = head + b"Content-Length: %d\r\n\r\n" % len(body) + body
    with socket.create_connection(("127.0.0.1", PORT)) as c:
        for i in range(0, len(whole), 7):
            c.sendall(whole[i:i + 7])
            time.sleep(0.002)
        check("request in small pieces", c.recv(100).startswith(b"HTTP/1.1 200"))

    # a client that leaves must not keep the server busy
    for stream in (True, False):
        body = json.dumps({"prompt": "a", "max_tokens": 900, "ignore_eos": True, "stream": stream}).encode()
        c = socket.create_connection(("127.0.0.1", PORT))
        c.sendall(head + b"Content-Length: %d\r\n\r\n" % len(body) + body)
        time.sleep(0.5)
        c.close()
        start = time.time()
        s, _ = call("GET", "/health")
        check(f"client left, stream {stream}", s == 200 and time.time() - start < 3, time.time() - start)

    # touch every KV page and activation first: that memory is only counted once it is used
    for i in range(2):
        post(text, prompt=f"{i} " * 230, max_tokens=1)
    small = [{"role": "user", "content": "hello"}]
    for i in range(50):
        if i == 10:
            before = resident(pid)
        post(chat, messages=small, max_tokens=1)
        events(chat, messages=small, max_tokens=1)
        post(chat, messages=small, tools=tools, max_tokens=1)
        call("POST", chat, raw=b'{"a":')
        post("/v1/messages", messages=small, tools=[{"name": "f", "input_schema": {}}], max_tokens=1)
        message_events(messages=small, max_tokens=1)
        post("/v1/messages/count_tokens", messages=small)
        call("POST", "/v1/messages", raw=b'{"messages": [3]}')
    grown = resident(pid) - before
    check("memory stays level over 320 requests", grown < 400, f"{grown} KiB")


def run_constrained(pid: int) -> None:
    """Calls that must be made, and answers that must be JSON."""
    chat, path = "/v1/chat/completions", "/v1/messages"
    calm, off = {"chat_template_kwargs": {"enable_thinking": False}}, {"thinking": {"type": "disabled"}}
    hello = [{"role": "user", "content": "Hello! Who are you?"}]
    weather = {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"enum": ["C", "F"]}, "days": {"type": "integer"}},
               "required": ["city", "unit", "days"], "additionalProperties": False}
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": weather}},
             {"type": "function", "function": {"name": "note", "parameters": {"type": "object", "properties": {"text": {"type": "string"}},
                                                                              "required": ["text"]}}}]

    def made(a):
        return [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in a["choices"][0]["message"].get("tool_calls", [])]

    def is_weather(v):
        return set(v) == {"city", "unit", "days"} and v["unit"] in "CF" and type(v["days"]) is int and type(v["city"]) is str

    one = {"type": "function", "function": {"name": "get_weather"}}
    for name, more in (("", calm), (" after thinking", {"max_tokens": 700})):
        body = {"messages": hello, "tools": tools, "max_tokens": 120, **more}
        a = post(chat, **body, tool_choice="auto")[1]
        check("nobody asks for a call" + name, not made(a), a)
        s, a = post(chat, **body, tool_choice="required")
        check("required" + name, s == 200 and made(a) and a["choices"][0]["finish_reason"] == "tool_calls"
              and a["choices"][0]["message"]["content"] == "" and bool(a["choices"][0]["message"].get("reasoning_content")) == bool(name), a)
        s, a = post(chat, **body, tool_choice=one)
        check("a function by its name" + name, len(made(a)) == 1 and is_weather(made(a)[0][1]), a)
        parts = events(chat, **body, tool_choice=one)
        pieces = [c["function"].get("arguments", "") for p in parts[:-1] for c in p["choices"][0]["delta"].get("tool_calls", [])]
        check("the same in a stream" + name, "".join(pieces) == a["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"], parts)
    good = [made(post(chat, messages=hello, tools=tools, tool_choice=one, temperature=1.5, seed=i, max_tokens=300, **calm)[1]) for i in range(12)]
    check("calls fit the schema at a high temperature", all(len(c) == 1 and is_weather(c[0][1]) for c in good), good)
    two = [{"role": "user", "content": "What is the weather in Paris and in Rome, in C, for 1 day? Call get_weather for each of the two cities."}]
    both, single = [post(chat, messages=two, tools=tools, tool_choice="required", max_tokens=200, parallel_tool_calls=p, **calm)[1] for p in (True, False)]
    check("parallel_tool_calls", len(made(both)) == 2 and len(made(single)) == 1, (both, single))
    strict = [{**t, "function": {**t["function"], "strict": True}} for t in tools]
    a = post(chat, messages=two, tools=strict, max_tokens=200, **calm)[1]
    check("strict functions", made(a) and all(is_weather(v) for _, v in made(a)), a)
    a = post(chat, messages=hello, tools=strict, max_tokens=60, **calm)[1]
    check("strict functions leave text alone", not made(a) and len(a["choices"][0]["message"]["content"]) > 20, a)

    person = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}, "tags": {
        "type": "array", "items": {"type": "string", "maxLength": 12}, "minItems": 2, "maxItems": 3}}, "required": ["name", "age", "tags"]}
    ask = [{"role": "user", "content": "Describe Ada Lovelace, aged 36, as JSON with name, age and tags."}]

    def is_person(text):
        v = json.loads(text)
        return v["name"] and type(v["age"]) is int and 2 <= len(v["tags"]) <= 3 and all(len(t) <= 12 for t in v["tags"]) and len(v) == 3

    form = {"type": "json_schema", "json_schema": {"name": "person", "strict": True, "schema": person}}
    for name, more in (("", calm), (" after thinking", {"max_tokens": 900})):
        body = {"messages": ask, "max_tokens": 120, **more}
        s, a = post(chat, **body, response_format=form)
        check("json_schema" + name, s == 200 and is_person(a["choices"][0]["message"]["content"]) and a["choices"][0]["finish_reason"] == "stop", a)
        text = "".join(p["choices"][0]["delta"].get("content") or "" for p in events(chat, **body, response_format=form)[:-1])
        check("the same JSON in a stream" + name, json.loads(text) == json.loads(a["choices"][0]["message"]["content"]), text)
    event = {"type": "object", "properties": {"date": {"type": "string", "pattern": "^\\d{4}-(0[1-9]|1[0-2])-\\d{2}$"}, "code": {
        "type": "string", "pattern": "^[A-Z]{3}-\\d+$", "maxLength": 7}, "share": {"type": "number", "minimum": 0, "maximum": 1},
        "guests": {"type": "integer", "minimum": 20, "maximum": 35}}, "required": ["date", "code", "share", "guests"]}

    def is_event(v):
        return bool(re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])-\d{2}", v["date"]) and re.fullmatch(r"[A-Z]{3}-\d{1,3}", v["code"])
                    and 0 <= v["share"] <= 1 and type(v["guests"]) is int and 20 <= v["guests"] <= 35)

    party = [{"role": "user", "content": "Invent a party for 500 guests on the 5th of May 2031, as JSON: date, code, share, guests."}]
    got = [json.loads(post(chat, messages=party, max_tokens=300, temperature=1.5 * (i > 0), seed=i, **calm, response_format={
        "type": "json_schema", "json_schema": {"strict": True, "schema": event}})[1]["choices"][0]["message"]["content"]) for i in range(8)]
    check("patterns and bounds", all(map(is_event, got)) and got[0]["date"] == "2031-05-05", got)
    call_it = [{"type": "function", "function": {"name": "party", "parameters": event}}]
    a = post(chat, messages=party, tools=call_it, tool_choice="required", max_tokens=200, **calm)[1]
    check("patterns and bounds in calls", made(a) and all(is_event(v) for _, v in made(a)), a)
    a = post(chat, messages=ask, max_tokens=200, response_format={"type": "json_object"}, **calm)[1]
    check("json_object", type(json.loads(a["choices"][0]["message"]["content"])) is dict, a)
    a = post(chat, messages=[{"role": "user", "content": "Repeat: <think>x</think>"}], max_tokens=60, **calm, response_format={
        "type": "json_schema", "json_schema": {"schema": {"const": {"a": "<think>x</think> <tool_call>"}}}})[1]
    check("tags in JSON stay", json.loads(a["choices"][0]["message"]["content"]) == {"a": "<think>x</think> <tool_call>"}, a)
    a = post(chat, messages=ask, max_tokens=120, ignore_eos=True, response_format=form, **calm)[1]
    check("JSON ends without an end token", is_person(a["choices"][0]["message"]["content"]), a)
    a = post("/v1/completions", prompt="Ada Lovelace as JSON:", max_tokens=120, response_format=form)[1]
    check("completion with a schema", is_person(a["choices"][0]["text"]), a)
    a = post(chat, messages=ask, tools=strict, max_tokens=150, response_format=form, **calm)[1]
    check("JSON or calls", made(a) or is_person(a["choices"][0]["message"]["content"]), a)

    mine = [{"name": "get_weather", "input_schema": weather}, {"name": "note", "input_schema": {"type": "object"}}]
    body = dict(messages=hello, tools=mine, max_tokens=120, **off)
    s, a = post(path, **body, tool_choice={"type": "any", "disable_parallel_tool_use": True})
    check("message: any", s == 200 and [b["type"] for b in a["content"]] == ["tool_use"] and a["stop_reason"] == "tool_use", a)
    s, a = post(path, **body, tool_choice={"type": "tool", "name": "get_weather"})
    check("message: tool", [b["type"] for b in a["content"]] == ["tool_use"] and is_weather(a["content"][0]["input"])
          and same_message(a, message_events(**body, tool_choice={"type": "tool", "name": "get_weather"})), a)
    for name, more in (("output_config", {"output_config": {"format": {"type": "json_schema", "schema": person}}}),
                       ("output_format", {"output_format": {"type": "json_schema", "schema": person}})):
        s, a = post(path, messages=ask, max_tokens=120, **off, **more)
        check("message: " + name, s == 200 and is_person(a["content"][0]["text"]) and a["stop_reason"] == "end_turn", a)

    def schema(s, strict=True):
        return {"response_format": {"type": "json_schema", "json_schema": {"strict": strict, "schema": s}}}

    wide = {"type": "object", "properties": {f"p{i}": {"type": "object", "properties": {f"q{j}": {"enum": [f"v{k}" for k in range(60)]}
            for j in range(40)}} for i in range(40)}, "additionalProperties": False}
    doubled = {"$defs": {f"d{i}": {"anyOf": [{"$ref": f"#/$defs/d{i + 1}"}] * 2} for i in range(30)}, "$ref": "#/$defs/d0"}
    doubled["$defs"]["d30"] = {"type": "null"}
    refused = {
        "required without tools": dict(tool_choice="required"),
        "response_format type": dict(response_format={"type": "xml"}),
        "json_schema without a schema": dict(response_format={"type": "json_schema"}),
        "a keyword that is not supported": schema({"type": "array", "uniqueItems": True}),
        "looking ahead": schema({"type": "string", "pattern": "^(?=a)b"}),
        "a broken pattern": schema({"type": "string", "pattern": "(a"}),
        "a pattern that nothing matches": schema({"type": "string", "pattern": "^a{3}$", "maxLength": 2}),
        "a pattern of too many parts": schema({"type": "string", "pattern": "((a{1000}){1000}){1000}"}),
        "a pattern of empty parts": schema({"type": "string", "pattern": "((((){1000}){1000}){1000}){1000}"}),
        "a deep pattern": schema({"type": "string", "pattern": "(" * 20000}),
        "a pattern with a great length": schema({"type": "string", "pattern": "a", "maxLength": 10**12}),
        "no number between the bounds": schema({"type": "integer", "exclusiveMinimum": 3, "exclusiveMaximum": 4}),
        "a bound of many digits": schema({"type": "number", "minimum": 1e300}),
        "a bound that is no number": schema({"type": "number", "minimum": "3"}),
        "a $ref to itself": schema({"$ref": "#"}),
        "alternatives that are themselves": schema({"anyOf": [{"$ref": "#"}]}),
        "a $ref to nothing": schema({"$ref": "#/$defs/x"}),
        "a $ref elsewhere": schema({"$ref": "http://x/y"}),
        "a schema of nothing": schema({"type": "array", "items": {"enum": []}, "not": {}}),
        "alternatives that double": schema(doubled),
        "a schema of too many parts": schema(wide),
        "lengths that exclude each other": schema({"type": "string", "minLength": 3, "maxLength": 2}),
        "a negative length": schema({"type": "string", "maxLength": -2}),
        "a long name": schema({"type": "object", "properties": {"x" * 5000: {}}, "additionalProperties": True}),
        "a keyword in a strict function": dict(tools=[{"type": "function", "function": {
            "name": "f", "strict": True, "parameters": {"type": "object", "properties": {"a": {"type": "integer", "multipleOf": 3}}}}}]),
    }
    for name, body in refused.items():
        start = time.time()
        s, a = post(chat, messages=ask, max_tokens=4, **body)
        check(f"400: {name}", s == 400 and a["error"]["message"] and time.time() - start < 3, (s, a, time.time() - start))
    for name, body in {"many values": schema({"enum": [f"value {i}" for i in range(20000)]}), "a pattern that is not strict":
                       schema({"type": "string", "pattern": "(?=a)a", "maxLength": 3}, False), "a long pattern":
                       schema({"type": "string", "pattern": "^" + "ab?" * 1500 + "$"})}.items():
        s, a = post(chat, messages=ask, max_tokens=8, **body, **calm)
        check(f"allowed: {name}", s == 200, a)

    for i in range(30):
        if i == 6:
            before = resident(pid)
        post(chat, messages=hello, tools=tools, tool_choice=one, max_tokens=12, temperature=1, seed=i, **calm)
        post(chat, messages=ask, response_format=form, max_tokens=12, temperature=1, seed=i, **calm)
        post(chat, messages=ask, max_tokens=12, temperature=1, seed=i, **calm, **schema(event))
        post(chat, messages=ask, max_tokens=4, **schema({"type": "string", "pattern": "(?=a)"}))
    grown = resident(pid) - before
    check("memory stays level over 120 requests with grammars", grown < 1500, f"{grown} KiB")


def abandon(body: dict, seconds: float) -> float:
    """Leave after some seconds; how long the server then takes to answer someone else."""
    data = json.dumps({"model": "m", "temperature": 0, **body}).encode()
    c = socket.create_connection(("127.0.0.1", PORT))
    c.sendall(b"POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % len(data) + data)
    time.sleep(seconds)
    c.close()
    start = time.time()
    call("GET", "/health")
    return time.time() - start


def run_long(pid: int) -> str:
    """Clients that leave while a long prompt is read. Returns the answer to it."""
    ask = {"prompt": "".join(f"Line {i}: the number is {i * 7919 % 1000}.\n" for i in range(160)) + "Line", "max_tokens": 16}
    for stream in (True, False):
        waited = abandon({**ask, "prompt": ("" if stream else "A list.\n") + ask["prompt"], "stream": stream}, 1.5)
        check(f"client left while its prompt was read, stream {stream}", waited < 1.5, waited)
    s, a = post("/v1/completions", **ask)
    cached = a["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
    if PASS == "4096":
        check("nothing stays of a pass that was not finished", s == 200 and cached == 0, a)
    else:
        check("the next request goes on where reading ended", s == 200 and 0 < cached < 1900 and cached % 64 == 0, a)
    if PASS == "256":
        # two prompts without a common beginning use every KV page, which is only counted then
        for i in range(2):
            post("/v1/completions", prompt=f"{i} " * 1200, max_tokens=1)
        for i in range(16):
            if i == 4:
                before = resident(pid)
            abandon({**ask, "prompt": f"{i} " + ask["prompt"]}, 0.6)
        grown = resident(pid) - before
        check("memory stays level when clients leave", grown < 400, f"{grown} KiB")
    return a["choices"][0]["text"]


def serve(test, *options: str):
    global PORT
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        PORT = probe.getsockname()[1]
    server = subprocess.Popen([FT, "serve", "--model", sys.argv[1], "--port", str(PORT), "--served-model-name", "tiny",
                               *options], stderr=subprocess.PIPE, text=True)
    try:
        for line in server.stderr:
            if "ready" in line:
                break
        # keep the pipe empty
        threading.Thread(target=lambda: [None for _ in server.stderr], daemon=True).start()
        seen = test(server.pid)
        check("the server still runs", server.poll() is None)
        return seen
    finally:
        server.kill()
        server.wait()


serve(run_constrained, "--max-seq-len-override", "2048")
if sys.argv[2:] == ["constrained"]:
    sys.exit(1 if failures else 0)
serve(run, "--max-seq-len-override", "512")
answers = []
for PASS in ("4096", "256"):
    answers.append(serve(run_long, "--max-seq-len-override", "4096", "--max-prefill-length", PASS))
check("the same answer after a prompt was abandoned in either way", answers[0] == answers[1], answers)
print("failed" if failures else "all passed")
sys.exit(1 if failures else 0)
