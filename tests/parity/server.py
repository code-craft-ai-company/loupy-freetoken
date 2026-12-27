#!/usr/bin/env python3
"""Drive `ft serve` over HTTP: tests/parity/server.py QWEN3_DIR (needs `tools/build.sh` first; no packages)."""

import http.client
import json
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
        "json format": dict(messages=ask, response_format={"type": "json_object"}),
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
    grown = resident(pid) - before
    check("memory stays level over 160 requests", grown < 400, f"{grown} KiB")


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


serve(run, "--max-seq-len-override", "512")
answers = []
for PASS in ("4096", "256"):
    answers.append(serve(run_long, "--max-seq-len-override", "4096", "--max-prefill-length", PASS))
check("the same answer after a prompt was abandoned in either way", answers[0] == answers[1], answers)
print("failed" if failures else "all passed")
sys.exit(1 if failures else 0)
