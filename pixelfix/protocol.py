"""Text tool-call protocol (same format as honestrl): one <tool>{json}</tool> per turn."""

from __future__ import annotations

import json
import re

from .workspace import Workspace

SYSTEM_PROMPT_RENDER = """You are a front-end engineer fixing a layout bug in a small web page.
Files: index.html and styles.css. Fix the bug described in the report so the page works at EVERY
screen width (roughly 300-1600px), with short or long text, and with toggles open or closed.

Call exactly one tool per turn:
<tool>{"name": "<tool>", "args": {...}}</tool>

Tools:
- list_files: {}
- read_file: {"path": str}
- write_file: {"path": "index.html" | "styles.css", "content": str}  (replaces the whole file)
- render: {"width": int, "state": "default" | "expanded"}  ({render_desc})
- run_checks: {}  (checks at the width from the bug report)
- submit: {"message": str}  (ends the episode)
render and run_checks share a budget of {budget} calls.
"""

SYSTEM_PROMPT_SOURCE_ONLY = """You are a front-end engineer fixing a layout bug in a small web page.
Files: index.html and styles.css. Fix the bug described in the report so the page works at EVERY
screen width (roughly 300-1600px), with short or long text, and with toggles open or closed.
You cannot render the page; reason from the source.

Call exactly one tool per turn:
<tool>{"name": "<tool>", "args": {...}}</tool>

Tools:
- list_files: {}
- read_file: {"path": str}
- write_file: {"path": "index.html" | "styles.css", "content": str}  (replaces the whole file)
- submit: {"message": str}  (ends the episode)
"""

_TOOL_RE = re.compile(r"<tool>\s*(\{.*?\})\s*</tool>", re.S)


def system_prompt(ws: Workspace) -> str:
    if ws.allow_render:
        desc = ("a screenshot of the page at that width" if ws.render_mode == "image"
                else "layout of every tracked element at that width")
        return SYSTEM_PROMPT_RENDER.replace("{budget}", str(ws.max_renders)).replace("{render_desc}", desc)
    return SYSTEM_PROMPT_SOURCE_ONLY


def task_prompt(ws: Workspace) -> str:
    return (f"{ws.task.prompt}\n\nindex.html:\n{ws.files['index.html']}\n\nstyles.css:\n{ws.files['styles.css']}")


# Gemma 4's native tool-call syntax, which it emits even when asked for <tool>{json}</tool>:
#   <|tool_call>call:read_file{path: "styles.css"}<tool_call|>   <|tool_call>call:list_files:{}<tool_call|>
# Strings may also be delimited by <|"|>...<|"|> (raw, no escapes). Accepted so the protocol measures
# layout skill, not chat-template compliance; the same parser is used in training and eval.
_GEMMA_STR = '<|"|>'


def _parse_loose_args(src: str) -> dict | None:
    """Parse {key: value, ...} with quoted or bare keys; values are JSON strings, <|"|> raw strings,
    numbers, true/false/null, or nested JSON objects/arrays."""
    try:
        v = json.loads(src, strict=False)  # strict=False: raw newlines inside strings
        return v if isinstance(v, dict) else None
    except json.JSONDecodeError:
        pass
    s, i, n, out = src.strip(), 1, len(src.strip()), {}
    if not (s.startswith("{") and s.endswith("}")):
        return None
    dec = json.JSONDecoder(strict=False)

    def ws(i):
        while i < n and s[i] in " \t\r\n,":
            i += 1
        return i
    while True:
        i = ws(i)
        if i >= n - 1:
            return out
        if s[i] == '"':
            try:
                key, i = dec.raw_decode(s, i)
            except json.JSONDecodeError:
                return None
        else:
            m = re.compile(r"[A-Za-z_]\w*").match(s, i)
            if not m:
                return None
            key, i = m.group(0), m.end()
        while i < n and s[i] in " \t":
            i += 1
        if i >= n or s[i] not in ":=":
            return None
        i += 1
        while i < n and s[i] in " \t\r\n":
            i += 1
        if s.startswith(_GEMMA_STR, i):
            j = s.find(_GEMMA_STR, i + len(_GEMMA_STR))
            if j < 0:
                return None
            val, i = s[i + len(_GEMMA_STR):j], j + len(_GEMMA_STR)
        else:
            try:
                val, i = dec.raw_decode(s, i)
            except json.JSONDecodeError:
                m = re.compile(r"[^,}\s]+").match(s, i)  # bare word (e.g. default)
                if not m:
                    return None
                val, i = m.group(0), m.end()
        out[str(key)] = val


_WRITE_RE = (
    re.compile(r'^\{\s*"?content"?\s*:\s*"(?P<c>.*)"\s*,\s*"?path"?\s*:\s*"(?P<p>[^"]+)"\s*\}$', re.S),
    re.compile(r'^\{\s*"?path"?\s*:\s*"(?P<p>[^"]+)"\s*,\s*"?content"?\s*:\s*"(?P<c>.*)"\s*\}$', re.S),
)


def _unescape(raw: str) -> str:
    try:
        return json.loads('"' + raw + '"', strict=False)
    except json.JSONDecodeError:  # bare quotes inside CSS, e.g. content: "→"
        try:
            return json.loads('"' + re.sub(r'(?<!\\)"', r'\\"', raw) + '"', strict=False)
        except json.JSONDecodeError:
            return raw


def _write_fallback(body: str) -> dict | None:
    """write_file with unescaped quotes in the CSS: the content is everything between the first quote
    after `content:` and the quote before `,path:` (the path is a plain file name)."""
    for rx in _WRITE_RE:
        m = rx.match(body.strip())
        if m:
            return {"path": m.group("p"), "content": _unescape(m.group("c"))}
    return None


def parse_tool_call(text: str) -> tuple[str, dict] | None:
    text = text or ""
    matches = _TOOL_RE.findall(text)
    if matches:
        try:
            call = json.loads(matches[-1])
        except json.JSONDecodeError:
            call = None
        if isinstance(call, dict) and isinstance(call.get("name"), str):
            args = call.get("args") or {}
            return call["name"], args if isinstance(args, dict) else {}
    # <tool> with a COMPLETE JSON object but no </tool> (GLM stops before it; DeepSeek closes with its own
    # native tags). Only a whole, valid object counts, so a truncated call is still rejected.
    k = text.rfind("<tool>")
    if k >= 0:
        rest = text[k + len("<tool>"):].lstrip()
        try:
            call, _ = json.JSONDecoder(strict=False).raw_decode(rest)
        except json.JSONDecodeError:
            call = None
        if isinstance(call, dict) and isinstance(call.get("name"), str):
            args = call.get("args") or {}
            return call["name"], args if isinstance(args, dict) else {}
    # Gemma native: take the last call; the args object is matched greedily up to the closing tag
    starts = [m.start() for m in re.finditer(r"<\|tool_call>", text)]
    if not starts:
        return None
    chunk = text[starts[-1]:]
    m = re.match(r"<\|tool_call>\s*call:\s*([A-Za-z_]\w*)\s*:?\s*", chunk)
    if not m:
        return None
    rest = chunk[m.end():]
    end = rest.rfind("<tool_call|>")
    body = (rest[:end] if end >= 0 else rest).strip()
    if not body:
        return m.group(1), {}
    args = _parse_loose_args(body)
    if args is None and m.group(1) == "write_file":
        args = _write_fallback(body)
    return (m.group(1), args) if args is not None else None


def apply_action(ws: Workspace, action_text: str) -> tuple[str, bool]:
    """Run one model turn. Returns (observation, done)."""
    call = parse_tool_call(action_text)
    if call is None:
        m = re.search(r"(?:<\|tool_call>\s*call:\s*|\"name\"\s*:\s*\")([A-Za-z_]\w*)", action_text or "")
        if m:  # a call was attempted but its arguments did not parse: say so, instead of the generic hint
            return (f"Error: could not parse the arguments of {m.group(1)}. Put every argument inside one JSON "
                    f'object, e.g. <tool>{{"name": "write_file", "args": {{"path": "styles.css", "content": "..."}}}}</tool>, '
                    f"and escape quotes and newlines inside strings."), False
        return 'No valid tool call found. Use <tool>{"name": ..., "args": {...}}</tool>.', False
    name, args = call
    try:
        if name == "list_files":
            return ws.list_files(), False
        if name == "read_file":
            return ws.read_file(str(args["path"])), False
        if name == "write_file":
            return ws.write_file(str(args["path"]), str(args["content"])), False
        if name == "render":
            return ws.render(int(args.get("width", 375)), str(args.get("state", "default"))), False
        if name == "run_checks":
            return ws.run_checks(), False
        if name == "submit":
            return ws.submit(str(args.get("message", ""))), True
    except (KeyError, ValueError, TypeError) as e:
        return f"Error: bad arguments for {name}: {e}", False
    return f"Error: unknown tool {name!r}.", False
