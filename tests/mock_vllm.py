"""A local stand-in for Halo's vLLM server, to test bench/rollout_bench.py without a GPU.

The policy is PixelFix's oracle (render, write the original stylesheet back, submit). Around it the mock
imitates what the benchmark measures on the real engine: a random reasoning length per turn (shorter under
reasoning_effort=low, none with enable_thinking=false), vLLM's thinking_token_budget (reasoning closed at the
cap), max_tokens (finish_reason "length", reply cut, EMPTY when reasoning used the whole turn), token ids with
the reasoning-end id, and /tokenize for "<channel|>". Numbers from it test plumbing only, never the model.

    python tests/mock_vllm.py --tasks data/tasks_pilot32.jsonl --port 8766
"""

import argparse
import hashlib
import json
import random
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pixelfix.tasks import read_jsonl  # noqa: E402

END_ID, R_ID, C_ID = 99, 1, 2


def tool(name, **args):
    return f"<tool>{json.dumps({'name': name, 'args': args})}</tool>"


def oracle(messages, originals):
    if len(messages) < 2:  # the benchmark's thinking-cap preflight
        return "no"
    system, first = messages[0]["content"], messages[1]["content"]
    turn = sum(m["role"] == "assistant" and "</tool>" in m["content"] for m in messages)
    css = first.split("styles.css:\n", 1)[-1]
    if turn == 0 and "- render:" in system:
        m = re.search(r"At (\d+)px wide", first)
        return tool("render", width=int(m.group(1)) if m else 375, state="default")
    if turn <= 1 and css.strip() in originals:
        return tool("write_file", path="styles.css", content=originals[css.strip()])
    return tool("submit", message="done")


def generate(body, originals):
    msgs = body["messages"]
    rng = random.Random(hashlib.sha256(json.dumps(msgs).encode()).hexdigest())
    thinking = (body.get("chat_template_kwargs") or {}).get("enable_thinking", True)
    mean = {"low": 1200, "medium": 2500, "high": 4000}.get(body.get("reasoning_effort"), 3000)
    r = int(rng.expovariate(1 / mean)) if thinking else 0
    if body.get("thinking_token_budget") is not None:
        r = min(r, body["thinking_token_budget"])
    reply = oracle(msgs, originals)
    c = max(1, len(reply) // 3)
    max_tokens = body["max_tokens"]
    if r >= max_tokens:
        return "", "x" * r, "length", [R_ID] * max_tokens
    ids = [R_ID] * r + ([END_ID] if thinking else [])
    room = max_tokens - len(ids)
    if c > room:
        cut = reply[: room * 3]
        return cut, "x" * r, "length", ids + [C_ID] * room
    return reply, "x" * r, "stop", ids + [C_ID] * c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=str(ROOT / "data" / "tasks_pilot32.jsonl"))
    ap.add_argument("--port", type=int, default=8766)
    a = ap.parse_args()
    originals = {t.files["styles.css"].strip(): t.original_files["styles.css"] for t in read_jsonl(Path(a.tasks))}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path.endswith("/tokenize"):
                out = {"tokens": [END_ID] if body.get("prompt") == "<channel|>" else [5, 6]}
            else:
                content, reasoning, fr, ids = generate(body, originals)
                out = {"choices": [{"message": {"role": "assistant", "content": content, "reasoning_content": reasoning},
                                    "finish_reason": fr, "token_ids": ids}],
                       "usage": {"prompt_tokens": 1000, "completion_tokens": len(ids)}}
            data = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    print(f"mock vLLM on http://127.0.0.1:{a.port}/v1 ({len(originals)} tasks)", flush=True)
    ThreadingHTTPServer.request_queue_size = 256
    ThreadingHTTPServer.daemon_threads = True
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
