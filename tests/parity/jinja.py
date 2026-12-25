#!/usr/bin/env python3
"""Compare source/jinja with Jinja2 as transformers sets it up: tests/parity/jinja.py [TEMPLATE_DIR]

Runs snippets, random expressions, and with TEMPLATE_DIR every *.jinja file in it on a set of conversations. Needs
transformers and jinja2, and `tools/build.sh tests/parity/probe.lphc build/probe` first.
"""

import json
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from transformers.utils.chat_template_utils import render_jinja_template

PROBE = Path(__file__).resolve().parents[2] / "build/probe"
failures = 0

CONTEXT = {"s": "Hello, World", "e": "", "u": "é 日本 \U0001f600", "w": "  pad\n", "n": 7, "z": 0, "f": 2.5, "t": True,
           "o": None, "l": [3, 1, 2], "m": ["b", "A", "c", "b"], "d": {"b": 1, "a": [1, {"x": "y"}], "items": "I"},
           "r": [{"k": "x", "v": 1, "on": True}, {"k": "y", "v": 2, "on": False}, {"k": "z", "v": 2}], "q": "it's \"q\"\t\x01"}

SNIPPETS = r"""
a {%- if t %} b {%- endif -%} c
  {% if t %}
    x
  {% endif %}
y
{# c #}
a {#- c -#} b
x {%+ if t %}y{% endif +%}
z
{{- 'a' }} b {{ 'c' -}}  d
{% for i in l %}{{ i }}{{ loop.index }}{{ loop.index0 }}{{ loop.revindex }}{{ loop.revindex0 }}{{ loop.first }}{{ loop.last }}{{ loop.length }};{% endfor %}
{% for i in l %}{{ loop.previtem }}<{{ i }}>{{ loop.nextitem }}{{ loop.cycle('a', 'b') }}{% endfor %}
{% for i in [] %}x{% else %}none{% endfor %}{% for i in l if i > 1 %}{{ loop.index }}{{ i }}{% endfor %}
{% for i in l %}{% if i == 1 %}{% continue %}{% endif %}{{ i }}{% if i == 2 %}{% break %}{% endif %}{% endfor %}
{% set x = 1 %}{% for i in l %}{% set x = x + i %}{{ x }},{% endfor %}{{ x }}
{% set ns = namespace(a=1, b='q') %}{% for i in l %}{% set ns.a = ns.a + i %}{% endfor %}{{ ns.a }}{{ ns.b }}{% set ns.c = 5 %}{{ ns.c }}{{ ns.zz }}
{% set a, b = 1, 'x' %}{{ a }}{{ b }}{% set x %}cap {{ n }}{% endset %}[{{ x }}]
{% macro f(a, b=2, c='z') %}<{{ a }}|{{ b }}|{{ c }}>{% endmacro %}{{ f(1) }}{{ f(1, c=3) }}{{ f() }}{{ f(b=l, a=d) }}
{% macro f(x) %}{% if x > 0 %}{{ x }}{{ f(x - 1) }}{% endif %}{% endmacro %}{{ f(5) }}
{% set g = 1 %}{% macro f() %}{{ g }}{{ i }}{% endmacro %}{% for i in l %}{{ f() }}{% endfor %}{% set g = 2 %}{{ f() }}
{% for k, v in d.items() %}{{ k }}={{ v }};{% endfor %}{{ d.keys() | list }}{{ d.values() | list }}{{ d | items | list }}
{% for k in d %}{{ k }}{% endfor %}{% for c in u %}[{{ c }}]{% endfor %}
{{ d['items'] }}{{ d.get('b') }}{{ d.get('q', 5) }}{{ d.get('q') }}{{ d.a[1].x }}{{ d['a'][0] }}{{ d.nope }}{{ d['nope'] }}
{{ d | tojson }}|{{ r | tojson(indent=2) }}|{{ q | tojson }}|{{ [] | tojson(indent=2) }}{{ f | tojson }}{{ u | tojson }}{{ o | tojson }}{{ t | tojson }}
{{ r[0] | tojson(separators=(",", ":")) }}{{ r | tojson(indent=1, separators=(" ,", "=")) }}
{{ d }}{{ q }}{{ [q, u, 1.0, 1e3, none, true] }}{{ (1,) }}{{ (1, 2) }}{{ () }}{{ {} }}{{ {'a': 1, 2: 'b'} }}
{{ l[0] }}{{ l[-1] }}{{ l[1:] }}{{ l[:-1] }}{{ l[::-1] }}{{ l[::2] }}{{ s[1:4] }}{{ s[-3:] }}{{ s[::-1] }}{{ l[9] }}|{{ s[0] }}{{ l[5:2] }}{{ l[-2:9] }}{{ s[8:2:-2] }}
{{ s.split(',') }}{{ 'a b  c '.split() }}{{ 'a,b,c'.split(',', 1) }}{{ 'a--b'.split('--')[-1] }}{{ ''.split(',') }}{{ 'a\nb\n'.splitlines() }}
{{ w.strip() }}|{{ w.lstrip() }}|{{ w.rstrip() }}|{{ 'xxaxx'.strip('x') }}{{ 'xyayx'.lstrip('yx') }}{{ '\n\na\n'.rstrip('\n') }}
{{ s.startswith('He') }}{{ s.endswith('x') }}{{ s.upper() }}{{ s.lower() }}{{ s.replace('l', 'L') }}{{ s.replace('l', 'L', 2) }}{{ 'heLLo wOrld-x y2k'.title() }}{{ 'hELLO'.capitalize() }}
{{ s.find('o') }}{{ s.find('q') }}{{ s.count('l') }}{{ ', '.join(m) }}{{ '12'.isdigit() }}{{ s.startswith(('x', 'He')) }}
{{ m | join(', ') }}{{ r | map(attribute='k') | join('-') }}{{ m | map('upper') | list }}{{ r | selectattr('on') | list | length }}{{ r | selectattr('v', 'equalto', 2) | map(attribute='k') | list }}{{ r | rejectattr('on', 'defined') | list }}
{{ l | select('odd') | list }}{{ l | reject('gt', 1) | list }}{{ l | sort }}{{ l | sort(reverse=true) }}{{ m | sort }}{{ m | unique | list }}{{ d | dictsort }}{{ r | sort(attribute='v', reverse=true) | map(attribute='k') | list }}
{{ l | sum }}{{ l | min }}{{ l | max }}{{ m | max }}{{ l | first }}{{ l | last }}{{ [] | first }}|{{ l | reverse | list }}{{ s | reverse }}{{ s | length }}{{ u | length }}{{ d | count }}
{{ x | default('dd') }}{{ e | default('ee') }}{{ e | default('ee', true) }}{{ o | default('oo') }}{{ x | d }}|{{ d.q | default(d.b) }}
{{ '12' | int }}{{ 'x' | int }}{{ 'x' | int(4) }}{{ 2.9 | int }}{{ '-3.7' | int }}{{ '2.5' | float }}{{ 3 | float }}{{ -4 | abs }}{{ n | string + 'a' }}{{ w | trim }}|{{ ' x ' | trim | upper }}
{{ 7 // 2 }}{{ -7 // 2 }}{{ 7 % 3 }}{{ -7 % 3 }}{{ 7 / 2 }}{{ 2 * 3 + 4 }}{{ 2 + 3 * 4 }}{{ (2 + 3) * 4 }}{{ 1 - 2 - 3 }}{{ 'ab' * 3 }}{{ [1] + [2] }}{{ 1 ~ 2 ~ 'x' }}{{ 1.5 + 1 }}{{ 0.1 + 0.2 }}
{{ 1e3 }}
{{ 0.00001 * 1 }}{{ 12345678901234567.0 * 100 }}{{ 0.0001 * 1 }}{{ 100000.0 * 1 }}{{ 1.5 * 100000000000000000 }}
{{ 1 < 2 < 3 }}{{ 1 < 3 < 2 }}{{ 1 == 1.0 }}{{ 1 == true }}{{ '1' == 1 }}{{ [1, 2] == [1, 2] }}{{ 'a' in s }}{{ 'H' in s }}{{ 2 in l }}{{ 9 not in l }}{{ 'b' in d }}{{ 'a' < 'b' }}{{ none == x }}{{ (1,) == [1] }}
{{ not t }}{{ not t or t }}{{ t and 0 }}{{ e or 'alt' }}{{ 1 if z else 2 }}{{ 'q' if z }}|{{ 1 if t else 2 if z else 3 }}
{{ x is defined }}{{ s is defined }}{{ x is undefined }}{{ x is not defined }}{{ o is none }}{{ s is string }}{{ d is mapping }}{{ l is sequence }}{{ d is sequence }}{{ s is iterable }}{{ n is number }}{{ f is integer }}{{ f is float }}{{ t is boolean }}{{ t is true }}{{ z is false }}{{ n is odd }}{{ n is even }}{{ n is divisibleby 7 }}{{ n is divisibleby(2) }}{{ n is eq 7 }}{{ 3 is in l }}{{ n is not none and s is string }}{{ t is number }}{{ t is integer }}
{{ d.b is defined and d.b == 1 }}{{ s is string and s | length > 3 }}{{ (s | trim).startswith('H') }}{{ d.a | length + 1 }}{{ -n }}{{ - n | string }}
{{ raise_exception('boom') }}
{{ x.y }}
{{ x() }}
{{ l + 'a' }}
{{ s + 1 }}
{{ 1 < 'a' }}
{{ range(3) | list }}{{ range(1, 7, 2) | list }}{{ range(3, 0, -1) | list }}{% for i in range(2) %}{{ i }}{% endfor %}{{ dict(a=1) }}
{{ 'a' 'b' }}{{ "x\ty\\z\'" }}{{ '\u00e9\x41' }}{{ 'a\qb' }}
{% generation %}g{{ n }}{% endgeneration %}|{{ l.0 }}{{ d.a.0 }}
{% if z %}a{% elif n == 7 %}b{% elif t %}c{% else %}d{% endif %}{% if x %}u{% endif %}{% if l and d and not e %}y{% endif %}
{%- for i in l -%}
   {{ i }}
{%- endfor %}
{% for i in l %}{% for j in m if j != 'b' %}{{ loop.index }}{{ i }}{{ j }}{% endfor %}{{ loop.index }}{% endfor %}
{% set q = q | tojson | safe if q is mapping else q | string %}{{ q }}{{ {'a': 1}['a'] }}{{ [1, 2, 3][1] }}{{ (l | sort)[0] }}
{% set l = l + [9] %}{{ l }}{{ [[1, 'a'], [2, 'b']] | map('first') | list }}{% for a, b in [[1, 'a'], [2, 'b']] %}{{ a }}{{ b }}{% endfor %}
{{ strftime_now('%Y') | length }}{{ strftime_now('%d %b') | length }}{{ messages }}{{ '%' }}{{ 'a}}b' }}{{ {'a': {'b': 1}} }}{{ '{%' }}
"""


def probe(cases) -> list:
    with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
        json.dump(cases, f)
        f.flush()
        done = subprocess.run([PROBE, "jinja", f.name], stdout=subprocess.PIPE, check=True)
    lines = done.stdout.decode().split("\n")[:-1]
    assert len(lines) == len(cases), (len(lines), len(cases))
    return [(None, json.loads(x[5:])) if x.startswith("null ") else (json.loads(x), "") for x in lines]


def reference(template: str, context: dict):
    context = dict(context)
    try:
        out, _ = render_jinja_template([context.pop("messages", [])], tools=context.pop("tools", None),
                                       documents=None, chat_template=template,
                                       add_generation_prompt=context.pop("add_generation_prompt", True), **context)
        return out[0], ""
    except Exception as e:  # noqa: BLE001 -- whatever it raises, the port has to refuse too
        return None, f"{type(e).__name__}: {e}"


# Known difference: `map`, `items`, `unique` and `reverse` give lists here and iterators in Python, which are true even
# when they are empty and print as <generator ...>; the random expressions leave them out.
#
# `lenient`, for expressions that no template has: only different text is a failure, not an error on one side. Python
# and Jinja order lists, hash keys and fold constants in ways that the port refuses or does not check.
def compare(name: str, cases, labels=None, lenient: bool = False) -> None:
    global failures
    full = [[t, {"documents": None, "add_generation_prompt": True, "tools": None, "messages": [], **c}] for t, c in cases]
    wrong, refused, taken, both = [], [], [], 0
    for i, ((t, c), got) in enumerate(zip(cases, probe(full))):
        want = reference(t, c)
        label = labels[i] if labels else repr(t)
        if want[0] and re.search(r"<generator|Markup\(|[Dd]ict_(items|keys|values)\(|<built-in|<bound|<jinja2|0x", want[0]):
            continue  # Python's internals
        both += want[0] is None and got[0] is None
        if got[0] is None and want[0] is not None and (lenient or "not ported" in got[1]):
            refused.append(f"{label[:90]}: {got[1]}")
        elif lenient and want[0] is None and got[0] is not None:
            taken.append(f"{label[:200]} -> {got[0]!r}; reference: {want[1]}")
        elif got[0] != want[0]:
            wrong.append(f"{label[:300]}\n        port      {str(got)[:400]}\n        reference {str(want)[:400]}")
    failures += bool(wrong) + bool(refused and not lenient)
    print(f"{'FAIL ' if wrong or refused and not lenient else 'ok   '} {name}: {len(cases)} cases, {both} that both refuse"
          + (f", {len(refused)} refused here only" if refused else "")
          + (f", {len(taken)} refused by the reference only" if taken else ""), flush=True)
    for line in wrong[:8] + (random.Random(1).sample(refused, min(4, len(refused))) + taken[:4] if "-v" in sys.argv else []):
        print("      " + line)


def expression(rng: random.Random, depth: int) -> str:
    if depth == 0 or rng.random() < 0.15:
        return rng.choice(["s", "e", "u", "w", "n", "z", "f", "t", "o", "l", "m", "d", "r", "q", "x", "1", "0", "-2", "3.5",
                           "'a'", "'l'", "''", "[]", "true", "none", "d.a", "d.b", "l[0]", "r[1].k", "'b, A'"])

    def e() -> str:
        return expression(rng, depth - 1)

    return rng.choice([
        lambda: f"({e()} {rng.choice(['+', '-', '*', '//', '%', '/', '~', '~', '+'])} {e()})",
        lambda: f"({e()} {rng.choice(['==', '!=', '<', '<=', '>', '>=', 'in', 'not in'])} {e()})",
        lambda: f"({e()} {rng.choice(['and', 'or'])} {e()})", lambda: f"(not {e()})",
        lambda: f"({e()} if {e()} else {e()})", lambda: f"[{e()}, {e()}]", lambda: f"({e()}, {e()})", lambda: f"{{'k': {e()}}}",
        lambda: f"({e()})[{rng.choice(['0', '-1', '1:', ':-1', '::-1', '1:3', repr('k'), 'n'])}]",
        lambda: f"({e()}).{rng.choice(['k', 'strip()', 'upper()', 'split()', 'get(1)', 'nope', 'lower()'])}",
        lambda: f"({e()} | {rng.choice(['length', 'string', 'trim', 'tojson', 'list', 'first', 'last', 'upper', 'lower', 'int', 'float', 'abs', 'join', 'sort', 'sum', 'min', 'max', 'title', 'capitalize', 'safe'])})",
        lambda: f"({e()} | {rng.choice(['default', 'join', 'replace(chr, ', 'map', 'select'][:2])}({e()}))",
        lambda: f"({e()} is {rng.choice(['', 'not '])}{rng.choice(['defined', 'none', 'string', 'mapping', 'sequence', 'iterable', 'number', 'integer', 'float', 'boolean', 'true', 'false', 'odd', 'undefined'])})",
        lambda: f"({e()} is {rng.choice(['eq', 'ne', 'in', 'lt'])}({e()}))",
    ])()


def conversations() -> list[tuple[str, dict]]:
    def m(role, content, **more):
        return {"role": role, "content": content, **more}

    call = {"id": "c12345678", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Zürich", "days": 2}}}
    tools = [{"type": "function", "function": {
        "name": "get_weather", "description": "The weather. ", "parameters": {
            "type": "object", "properties": {
                "city": {"type": "string", "description": "A <city>"},
                "unit": {"type": "string", "enum": ["C", "F"]}, "days": {"type": "integer", "default": 1.0}},
            "required": ["city"]}}}]
    hi, brief = m("user", "Hi  "), m("system", "Be brief.")
    talks = {
        "one": [hi], "system": [brief, hi], "turns": [brief, hi, m("assistant", "Hello"), m("user", "é\n")],
        "thinking": [hi, m("assistant", "<think>\nhm\n</think>\n\nHello"), hi],
        "reasoning": [hi, m("assistant", "Hello", reasoning_content="because\n"), hi],
        "assistant last": [hi, m("assistant", "Hello", reasoning_content="because")],
        "tool": [hi, m("assistant", "", tool_calls=[call]), m("tool", "sunny", tool_call_id="c12345678", name="get_weather")],
        "tools": [brief, hi, m("assistant", "Wait", tool_calls=[call, call]), m("tool", "a", tool_call_id="c12345678"),
                  m("tool", "b", tool_call_id="c12345678"), m("assistant", "Done"), hi],
        "two users": [hi, hi], "system only": [brief],
    }
    out = []
    for name, messages in talks.items():
        out.append((name, {"messages": messages}))
        out.append((name + ", tools", {"messages": messages, "tools": tools}))
        out.append((name + ", no thinking", {"messages": messages, "enable_thinking": False, "thinking": False}))
    return out


def main() -> None:
    compare("snippets", [(t, CONTEXT) for t in SNIPPETS.strip("\n").split("\n")] + [(SNIPPETS.split("a {#- c")[0], CONTEXT)])
    rng = random.Random(11)
    compare("random expressions", [("{{ " + expression(rng, rng.randint(1, 3)) + " }}", CONTEXT) for _ in range(20000)], lenient=True)
    if len(sys.argv) > 1:
        special = {"bos_token": "<bos>", "eos_token": "<eos>", "pad_token": "<pad>", "unk_token": "<unk>"}
        for path in sorted(Path(sys.argv[1]).glob("*.jinja")):
            cases = [(name, path.read_text(), {**special, **c}) for name, c in conversations()]
            compare(path.stem, [(t, c) for _, t, c in cases], [n for n, _, _ in cases])
    print("failed" if failures else "all passed")
    sys.exit(1 if failures else 0)


main()
