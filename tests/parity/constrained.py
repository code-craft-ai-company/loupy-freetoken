"""Check answers that are kept to a grammar: structured output and calls of tools.

    python tests/parity/constrained.py MODEL [CASES [SEED]]

Needs jsonschema, and of MODEL only the tokenizer. Upstream has nothing to compare with. For random schemas, tokens are
chosen from noise, as the worst of models would; when such an answer ends, it must fit the schema. Values that fit a
schema must be allowed, and others not. Set FREETOKEN_SEED or the last argument for other cases.
"""
import json
import pathlib
import random
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal

import jsonschema

ROOT = pathlib.Path(__file__).resolve().parents[2]
model = sys.argv[1]
cases = int(sys.argv[2]) if len(sys.argv) > 2 else 1600
random.seed(int(sys.argv[3]) if len(sys.argv) > 3 else 5)
JSON, XML = 0, 1
NAMES = ["a", "ab", "city", "b c", "é", "éa", "x\"y", "n_1", "a.b"]
TAGS = ["a", "ab", "city", "n_1", "a.b", "é"]
STRINGS = ["", "Paris", "a \"b\" \\ c", "line\nline\n\n", "é😀 世界", "</parameter", "<tool_call>", "<think>", "\n", "x\ty", "null", "5"]
# patterns with strings that match; none that Python reads otherwise than ECMAScript
PATTERNS = {"^[a-z]+$": ["a", "zq"], "^\\d{4}-\\d{2}-\\d{2}$": ["2026-01-31"], "a|b": ["a", "xxb\n"], "^(é|世)+$": ["é", "世é"],
            "^[A-Z][a-z]*( [A-Z][a-z]*)*$": ["Ada Lovelace"], "^$|^x": ["", "xy"], "\\.py$": ["a.py"], "^[^/<]{2,5}$": ["a\"\\", "q\n\t"],
            "^(?:\\+\\d{1,3} )?\\(\\d{3}\\)$": ["+49 (123)", "(555)"], "</parameter": ["</parameter"]}
failures = 0


def report(what, *details):
    global failures
    failures += 1
    if failures < 12:
        print("FAIL", what, *(json.dumps(d, ensure_ascii=False)[:1500] for d in details), sep="\n   ")


def schema(depth=0, refs=(), names=NAMES):
    kind = random.random()
    deep = depth >= 3
    if refs and kind < 0.15:
        return {"$ref": random.choice(refs)}
    if kind < 0.3:
        s = {"type": "string"}
        if random.random() < 0.3:
            return {**s, "pattern": random.choice(list(PATTERNS))}
        if random.random() < 0.4:
            s["minLength"] = random.randrange(0, 4)
        if random.random() < 0.4:
            s["maxLength"] = s.get("minLength", 0) + random.randrange(0, 6)
        return s
    if kind < 0.35:
        low = random.choice([-20, -1, 0, 0.5, 3, 17])
        s = {"type": random.choice(["integer", "number"])}
        if random.random() < 0.7:
            s[random.choice(["minimum", "exclusiveMinimum"])] = low
        if random.random() < 0.7:
            s[random.choice(["maximum", "exclusiveMaximum"])] = low + random.choice([1.5, 2, 100])
        return s
    if kind < 0.4:
        return {"type": random.choice(["integer", "number", "boolean", "null"])}
    if kind < 0.47:
        return {"enum": random.sample([*STRINGS, 1, -2.5, None, True, [1, "x"], {"k": "é"}], random.randint(1, 4))}
    if kind < 0.5:
        return {"const": random.choice([*STRINGS, 7, None])}
    if kind < 0.53:
        return {"type": random.sample(["string", "integer", "null", "boolean", "object", "array"], 2)}
    if kind < 0.55 or deep:
        return {}
    if kind < 0.65:
        return {"anyOf": [schema(depth + 1, refs) for _ in range(random.randint(1, 3))]}
    if kind < 0.8:
        s = {"type": "array", "items": schema(depth + 1, refs)}
        if random.random() < 0.3:
            s["prefixItems"] = [schema(depth + 1, refs) for _ in range(random.randint(1, 2))]
            if random.random() < 0.5:
                s["items"] = False
        most = len(s.get("prefixItems", ())) if s["items"] is False else 4
        if random.random() < 0.5:
            s["minItems"] = random.randint(0, min(2, most))
        if random.random() < 0.5:
            s["maxItems"] = s.get("minItems", 0) + random.randint(0, 2)
        return s
    return an_object(depth, refs, names)


def an_object(depth=0, refs=(), names=NAMES):
    if random.random() < 0.07:
        return {"type": "object"}
    keys = random.sample(names, random.randint(0, 4))
    s = {"type": "object", "properties": {k: schema(depth + 1, refs) for k in keys}}
    if random.random() < 0.7:
        s["required"] = [k for k in keys if random.random() < 0.6]
    r = random.random()
    if r < 0.4:
        s["additionalProperties"] = False
    elif r < 0.7:
        s["additionalProperties"] = random.choice([True, schema(depth + 1, refs)])
    return s


def whole(names=NAMES, objects=False):
    """A schema that may refer to itself and to others."""
    if random.random() < 0.3:
        refs = ["#/$defs/T", "#/$defs/U~1v"]
        s = an_object(0, refs, names) if objects else schema(0, refs, names)
        s["$defs"] = {"T": an_object(1, ()), "U/v": an_object(1, ["#/$defs/T"])}
        return s
    return an_object(0, (), names) if objects else schema(0, (), names)


def value(s, root, depth=0):
    """A value that fits, or LookupError when none is found quickly."""
    if depth > 8:
        raise LookupError
    if s is True or s == {}:
        return random.choice(["x", 1, 2.5, None, True, [], {"q": [1, {"r": "s"}]}])
    if "$ref" in s:
        return value(root["$defs"][s["$ref"].split("/", 2)[2].replace("~1", "/")], root, depth + 1)
    if "enum" in s:
        return random.choice(s["enum"])
    if "const" in s:
        return s["const"]
    if "anyOf" in s:
        return value(random.choice(s["anyOf"]), root, depth + 1)
    kind = s["type"] if isinstance(s["type"], str) else random.choice(s["type"])
    if "pattern" in s:
        return random.choice(PATTERNS[s["pattern"]])
    if kind == "string":
        least, most = s.get("minLength", 0), s.get("maxLength", 12)
        return "".join(random.choice("ab é😀\"\\\n/<") for _ in range(random.randint(least, max(least, most))))
    if kind in ("integer", "number"):
        if len(s) > 1:
            return random.choice([n for n in [*range(-25, 130), *([-0.5, 0.25, 0.75, 4.125] * (kind == "number"))] if fits(s, n)])
        return random.choice([0, -1, 42, 12345678901234567890] + [0.5, -1.25, 1e-7] * (kind == "number"))
    if kind in ("boolean", "null"):
        return random.random() < 0.5 if kind == "boolean" else None
    if kind == "array":
        first, rest = s.get("prefixItems", []), s.get("items", {})
        most = min(s.get("maxItems", 4), len(first) if rest is False else 4)
        n = random.randint(s.get("minItems", 0), max(most, s.get("minItems", 0)))
        return [value(first[i] if i < len(first) else rest, root, depth + 1) for i in range(n)]
    keys = [k for k in s.get("properties", {}) if k in s.get("required", ()) or random.random() < 0.5]
    random.shuffle(keys)
    out = {k: value(s["properties"][k], root, depth + 1) for k in keys}
    other = s.get("additionalProperties", "properties" not in s)
    if other is not False and random.random() < 0.5:
        out["zz"] = value({} if other is True else other, root, depth + 1)
    return out


def spoiled(s, v):
    """Something near `v` that does not fit."""
    for _ in range(20):
        w = json.loads(json.dumps(v))
        if isinstance(w, dict) and w and random.random() < 0.8:
            key = random.choice(list(w))
            if random.random() < 0.5:
                del w[key]
            else:
                w[key] = random.choice([None, "qqqqqqqqqq", -3.5, [[]], {"q": 1}])
        else:
            w = random.choice([None, "qqqqqqqqqq", -3.5, [[], 1, None, 2, 3], {"q": 1}, [v]])
        if not fits(s, w):
            return w
    return None


def fits(s, v):
    return jsonschema.Draft202012Validator(s).is_valid(v)


def written(v, s):
    # names and the values of enums must be written without \\u
    style = dict(ensure_ascii=json.dumps(s).isascii() and "\\u" not in json.dumps(s) and random.random() < 0.3, indent=random.choice([None, None, 2]))
    return json.dumps(v, **style)


def run(batch):
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8") as f:
        json.dump(batch, f)
        f.flush()
        done = subprocess.run([ROOT / "build/probe", "constrained", model, f.name], capture_output=True)
    if done.returncode:
        sys.exit(f"the probe failed: {done.stderr.decode()[-2000:]}")
    return [json.loads(line) for line in done.stdout.decode().splitlines()]


def probe(all_cases):
    parts = [all_cases[i::4] for i in range(4)]
    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(run, parts))
    return [got[i % 4][i // 4] for i in range(len(all_cases))]


def calls_of(events):
    calls, text = [], ""
    for kind, piece in events:
        if kind == 0:
            text += piece
        elif kind == 1:
            calls.append([piece, ""])
        elif kind == 2:
            calls[-1][1] += piece
    return text, calls


ENDS = ["\"", "}", "]", "\"}", "]}", "0", "1", "\n"]

# --- structured output ---
todo, kept = [], []
for _ in range(cases // 2):
    s = whole()
    good, bad = [], []
    for _ in range(4):
        try:
            v = value(s, s)
        except LookupError:
            continue
        good.append(written(v, s))
        # keys without a word about others are allowed by the schema, but not here
        w = spoiled(s, v)
        if w is not None:
            bad.append(written(w, s))
    inside, thinks = random.random() < 0.2, random.random() < 0.2
    front = "so\n</think>\n\n" if inside else ""
    todo.append(dict(request={"response_format": {"type": "json_schema", "json_schema": {"strict": True, "schema": s}}},
                     texts=[front + t for t in good + bad + [t[:-1] for t in good if t[-1] in "}]\""]],
                     inside=inside, thinks=thinks, favour=ENDS + ["</think>"] * inside, most=120,
                     states=random.choice([20, 16384])))
    kept.append((s, good, len(bad)))
ended = 0
for case, (s, good, _), got in zip(todo, kept, probe(todo), strict=True):
    if "error" in got:
        report("error", s, got)
        continue
    want = [True] * len(good) + [False] * (len(got["allowed"]) - len(good))
    for text, a, b in zip(case["texts"], got["allowed"], want):
        if a != b:
            report("allowed" if a else "not allowed", s, text)
    if got["masks"] != "same":
        report("masks", s)
    if got["ended"]:
        ended += 1
        try:
            if not fits(s, json.loads(got["content"])):
                report("does not fit", s, got["answer"])
        except ValueError:
            report("no JSON", s, got["answer"])
print(f"structured output: {len(todo)} schemas, {ended} answers from noise ended, {sum(len(c['texts']) for c in todo)} texts tried")

# --- patterns and bounds, where every verdict is known ---


def expression(depth=0):
    """A random pattern that Python and ECMAScript read in the same way."""
    parts = []
    for _ in range(random.randint(0 if depth else 1, 3)):
        r = random.random()
        if r < 0.45 or depth > 2:
            one = random.choice(["a", "b", "<", "/", "é", "\\n", "\\.", "\"", "\\\\", "\\x61", "\\u00e9"])
        elif r < 0.6:
            one = random.choice(["[ab]", "[^a]", "[^\\na-c]", "[a-cé-ü]", "[\\d_-]", "[\\]^]", "[^\\W]", "[^\\s]", "[\\sa]", "[世-界]", "[\\u0100-\\uffff]"])
        elif r < 0.75:
            one = random.choice([".", "\\d", "\\w", "\\S", "\\D", "\\W", "\\s"])
        elif r < 0.8:
            parts.append(random.choice("^$"))
            continue
        else:
            one = random.choice(["(", "(?:"]) + expression(depth + 1) + ")"
        parts.append(one + random.choice(["", "", "", "*", "+", "?", "{2}", "{1,3}", "{2,}", "*?", "{0,2}"]))
    text = "".join(parts)
    return text + "|" + expression(depth + 1) if random.random() < 0.15 and depth < 3 else text


def matches(pattern, least, most, text):
    # Python's $ also matches before a line break at the end
    pattern = re.sub(r"(\\.)|\$", lambda m: m[1] or r"(?!\n)\Z", pattern, flags=re.S)
    return len(text) >= least and (most is None or len(text) <= most) and bool(re.compile(pattern, re.ASCII).search(text))


def near(pattern):
    return "".join(random.choice(["a", "b", "a", "b", "<", "/", "é", "\n", ".", "\"", "\\", "c", "1", "_", " ", "世", "😀", "]", "\t"])
                   for _ in range(random.choice([0, 1, 1, 2, 2, 3, 4, 5, 7])))


todo, kept = [], []
for i in range(cases // 2):
    pattern, raw = expression(), i % 2 == 1
    least = random.choice([0, 0, 0, 1, 2, 4])
    most = random.choice([None, None, least, least + 1, least + 4, 40])
    s = {"type": "string", "pattern": pattern, "minLength": least, **({} if most is None else {"maxLength": most})}
    texts = [near(pattern) for _ in range(24)]
    want = [matches(pattern, least, most, t) for t in texts]
    if raw:
        request = {"tools": [{"type": "function", "function": {"name": "f", "parameters": {
            "type": "object", "properties": {"a": s}, "required": ["a"]}, "strict": True}}], "tool_choice": "required"}
        front, back = "<tool_call>\n<function=f>\n<parameter=a>\n", "\n</parameter>\n</function>\n</tool_call>"
        tried = [front + t + back for t in texts]
    else:
        request = {"response_format": {"type": "json_schema", "json_schema": {"strict": True, "schema": s}}}
        tried = [json.dumps(t, ensure_ascii=False) for t in texts]
    todo.append(dict(request=request, format=XML if raw else JSON, tools=raw, texts=tried, most=80, states=random.choice([20, 16384]),
                     favour=ENDS + ["a", "b", "é", "</", "parameter", ">", "function", "tool", "_call", "<"]))
    kept.append((s, texts, want))
ended = none = large = 0
for case, (s, texts, want), got in zip(todo, kept, probe(todo), strict=True):
    if "too large" in got.get("error", ""):
        # a limit that keeps requests from using up the server; few patterns may come near it
        large += 1
        continue
    if "error" in got:
        none += 1
        if any(want) or "no string matches" not in got["error"]:
            report("error", s, got, [t for t, w in zip(texts, want) if w])
        continue
    for text, a, b in zip(texts, got["allowed"], want, strict=True):
        if a != b:
            report("allowed" if a else "not allowed", s, text, case["format"])
    if got["ended"]:
        ended += 1
        try:
            text = json.loads(calls_of(got["events"])[1][0][1])["a"] if case["tools"] else json.loads(got["content"])
        except (ValueError, IndexError):
            report("no string", s, got)
            continue
        if not matches(s["pattern"], s["minLength"], s.get("maxLength"), text):
            report("does not match", s, text)
if large > len(todo) / 100:
    report("too many patterns are too large", large)
print(f"patterns: {len(todo)}, {none} that nothing matches, {large} too large, {ended} answers from noise ended, {sum(map(sum, (k[2] for k in kept)))} of "
      f"{sum(len(k[1]) for k in kept)} strings match")

todo, kept = [], []
for _ in range(cases // 4):
    def some():
        return random.choice([str(random.randint(-12, 12)), str(random.randint(-1200, 1200)), f"{random.uniform(-3, 3):.{random.randint(1, 4)}f}",
                              "0", "1e2", "-2.5e-3", "0.10", "-0.0", "1E+3"])
    bounds = {k: some() for k in random.sample(["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"], random.randint(1, 3))}
    kind = random.choice(["integer", "number"])
    texts = []
    for _ in range(30):
        near_by = Decimal(random.choice(list(bounds.values()))) + Decimal(random.choice(["0", "0", "1", "-1", "0.1", "-0.01", "0.0001", "9", "-90", "500"]))
        texts.append(format(near_by, "f") if random.random() < 0.8 else str(random.randint(-2000, 2000)))
    texts = [t for t in texts if Decimal(t) or t[0] != "-"]
    test = {"minimum": Decimal.__ge__, "maximum": Decimal.__le__, "exclusiveMinimum": Decimal.__gt__, "exclusiveMaximum": Decimal.__lt__}
    want = [(kind == "number" or "." not in t) and all(test[k](Decimal(t), Decimal(b)) for k, b in bounds.items()) for t in texts]
    # the texts of the bounds have to arrive as they are written
    s = {"type": kind, **{k: float(b) if set(b) & set(".eE") else int(b) for k, b in bounds.items()}}
    todo.append(dict(request={"response_format": {"type": "json_schema", "json_schema": {"strict": True, "schema": s}}}, texts=texts, most=60,
                     favour=["1", "0", "-", "2", "9", "."]))
    kept.append((s, texts, want))
ended = none = 0
for (s, texts, want), got in zip(kept, probe(todo), strict=True):
    if "error" in got:
        none += 1
        if any(want) or "no number lies" not in got["error"]:
            report("error", s, got)
        continue
    for text, a, b in zip(texts, got["allowed"], want, strict=True):
        if a != b:
            report("allowed" if a else "not allowed", s, text)
    if got["ended"]:
        ended += 1
        if not fits(s, json.loads(got["content"], parse_float=Decimal)) and not fits(s, json.loads(got["content"])):
            report("out of bounds", s, got["content"])
print(f"bounds: {len(todo)}, {none} without a number, {ended} answers from noise ended")

# --- tool calls ---
for form in (JSON, XML):
    todo, kept = [], []
    for _ in range(cases // 4):
        tools = {n: whole(TAGS if form == XML else NAMES, objects=True) for n in random.sample(["f", "fg", "get_weather"], random.randint(1, 3))}
        body = {"tools": [{"type": "function", "function": {"name": n, "parameters": s, "strict": True}} for n, s in tools.items()]}
        kind = random.choice(["required", "named", "auto"])
        only = random.choice(list(tools))
        if kind != "auto":
            body["tool_choice"] = "required" if kind == "required" else {"type": "function", "function": {"name": only}}
        single = random.random() < 0.3
        if single:
            body["parallel_tool_calls"] = False
        favour = ENDS + ["<tool_call>", "</tool_call>", "</", "parameter", ">", "<", "</think>", "=", "function", "{\""] * 2
        inside = random.random() < 0.3
        texts, want = [], []
        if form == JSON:
            for _ in range(3):
                try:
                    v = value(tools[only], tools[only])
                except LookupError:
                    continue
                one = f'<tool_call>\n{{"name": "{only}", "arguments": {written(v, tools[only])}}}\n</tool_call>'
                front = "hm</think>\n" if inside else ""
                texts += [front + one, front + one + "\n" + one, front + one.replace(only, "other", 1), "Hello."]
                want += [True, kind != "named" and not single, False, kind == "auto"]
        todo.append(dict(request=body, format=form, tools=True, inside=inside, favour=favour, most=250, texts=texts,
                         states=random.choice([20, 16384])))
        kept.append((tools, kind, only, single, want))
    made = ended = 0
    for case, (tools, kind, only, single, want), got in zip(todo, kept, probe(todo), strict=True):
        if "error" in got:
            report("error", case["request"], got)
            continue
        for text, a, b in zip(case["texts"], got["allowed"], want):
            if a != b:
                report("allowed" if a else "not allowed", case["request"], text)
        if got["masks"] != "same":
            report("masks", case["request"])
        if not got["ended"]:
            continue
        ended += 1
        text, calls = calls_of(got["events"])
        if kind != "auto" and (not calls or text.strip()) or single and len(calls) > 1 or kind == "named" and len(calls) != 1:
            report("calls", case["request"], got)
        for name, arguments in calls:
            made += 1
            if name not in tools or kind == "named" and name != only or not fits(tools[name], json.loads(arguments)):
                report("call does not fit", tools.get(name), name, arguments, got["answer"])
    print(f"{'XML' if form else 'JSON'} calls: {len(todo)} requests, {ended} answers from noise ended, {made} calls")

# a closing tag inside a string of JSON does not end the parameter
held = {"k": ["a</parameter>\"</function>", "\\", "</tool_call>"]}
got = probe([dict(request={"tools": [{"type": "function", "function": {"name": "f", "strict": True, "parameters": {
    "type": "object", "properties": {"a": {"const": held}}, "required": ["a"]}}}], "tool_choice": "required", "parallel_tool_calls": False},
    format=XML, tools=True, texts=[], most=400, favour=ENDS)])[0]
if "error" in got or [(n, json.loads(a)) for n, a in calls_of(got["events"])[1]] != [("f", {"a": held})]:
    report("tags in JSON", got)

print("failed" if failures else "all passed")
sys.exit(1 if failures else 0)
