"""Rollout-waste benchmark for Halo environmental GRPO on Gemma 4 (PixelFix CSS-repair environment).

Runs the same fixed task set under several *rollout arms* -- each arm is a set of Halo 1.3.0 config values
(rollout_max_tokens, rollout_max_answer_tokens -> vLLM thinking_token_budget, environment reasoning_effort,
rollout_thinking) -- against one vLLM server, and measures, per arm:

  * wasted-turn rate: turns the engine CUT at max_tokens (finish_reason == "length") or that came back EMPTY
    (no visible text: all tokens went to reasoning), the two kinds Halo's turn recovery nudges and retries;
  * completion tokens per useful action (a parsed tool call the environment ran without an error);
  * reasoning tokens per turn and their share of all completion tokens;
  * episode outcomes: submitted, truncated (ended by max_turns without a submit), train/held-out success;
  * wall-clock per round and episodes / useful actions per GPU-hour.

The request body is built the way Halo's engine_wire.build_payload builds it (sampler fields always sent,
thinking_token_budget only when a cap is set, reasoning_effort as a top-level field, enable_thinking via
chat_template_kwargs), and the episode loop follows Halo's turn recovery: a cut or empty turn costs a turn,
gets the environment's nudge (PixelFixEnvironment.LENGTH_CUTOFF_NUDGE / EMPTY_TURN_NUDGE) and is retried
within max_turns. Reasoning is not carried between turns (Halo's carry_reasoning default).

A *round* runs every task once, all concurrently (concurrency = number of tasks = 32 = the episodes in one
PixelFix GRPO step), so a round's wall-clock is the rollout phase of one training step: its slowest episode
gates it, exactly as a step waits for its last episode.

    EVAL_BASE_URL=http://127.0.0.1:8000/v1 EVAL_MODEL=pixelfix \
        python bench/rollout_bench.py --tasks data/tasks_pilot32.jsonl --arms baseline effort_low --rounds 2 --out results/x
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pixelfix.browser_setup import ensure_browser  # noqa: E402
from pixelfix.halo_env import PixelFixEnvironment  # noqa: E402
from pixelfix.protocol import apply_action, parse_tool_call, system_prompt, task_prompt  # noqa: E402
from pixelfix.render_server import make_renderer  # noqa: E402
from pixelfix.tasks import read_jsonl  # noqa: E402
from pixelfix.workspace import Workspace, grade  # noqa: E402

GEMMA_REASONING_END = "<channel|>"  # rollout_reasoning_end_token in Halo's Gemma 4 recipe


@dataclass(frozen=True)
class Arm:
    """One rollout configuration, spelled as the Halo config keys it stands for."""
    name: str
    rollout_max_tokens: int = 4096
    rollout_max_answer_tokens: int | None = None   # Halo: thinking cap = max_tokens - answer room
    reasoning_effort: str | None = None             # environment_kwargs.reasoning_effort
    rollout_thinking: bool = True                   # false -> chat_template_kwargs.enable_thinking: false
    note: str = ""

    @property
    def thinking_token_budget(self) -> int | None:
        if self.rollout_max_answer_tokens is None:
            return None
        return self.rollout_max_tokens - self.rollout_max_answer_tokens

    def halo_yaml(self) -> str:
        lines = [f"rollout_max_tokens: {self.rollout_max_tokens}"]
        if self.rollout_max_answer_tokens is not None:
            lines.append(f"rollout_max_answer_tokens: {self.rollout_max_answer_tokens}"
                         f"   # vLLM thinking_token_budget = {self.thinking_token_budget}")
        if not self.rollout_thinking:
            lines.append("rollout_thinking: false")
        if self.reasoning_effort:
            lines.append(f"environment_kwargs: {{reasoning_effort: {self.reasoning_effort}}}")
        return "\n".join(lines)


ARMS = {a.name: a for a in [
    Arm("baseline", note="PixelFix's Halo config as trained: 4096/turn, thinking on, no cap, no effort level"),
    Arm("effort_low", reasoning_effort="low", note="the template's 'Reasoning effort: low' system line"),
    Arm("cap1536", rollout_max_answer_tokens=2560,
        note="engine thinking cap 1536 (vLLM forces <channel|>), 2560 answer room; same 4096 turn total"),
    Arm("low_cap1536", reasoning_effort="low", rollout_max_answer_tokens=2560, note="effort_low + cap1536"),
    Arm("think_off", rollout_thinking=False, note="rollout_thinking: false (closed thought channel)"),
    Arm("cap1024", rollout_max_answer_tokens=3072, note="engine thinking cap 1024, 3072 answer room"),
    Arm("cap3072_t6144", rollout_max_tokens=6144, rollout_max_answer_tokens=3072,
        note="bigger turn: thinking cap 3072 + 3072 answer room"),
]}


@dataclass
class Turn:
    kind: str                      # useful | invalid | cut_reasoning | cut_answer | empty
    finish_reason: str | None
    completion_tokens: int
    reasoning_tokens: int | None   # exact, from token ids; None if the server returned none
    reasoning_chars: int
    content_chars: int
    latency_s: float
    tool: str | None = None


@dataclass
class Episode:
    arm: str
    round: int
    task_id: str
    template_id: str
    bug_class: str
    turns: list[Turn] = field(default_factory=list)
    submitted: bool = False
    truncated: bool = False
    train_success: bool = False
    heldout_success: bool = False
    train_reward: float = 0.0
    wall_s: float = 0.0
    error: str | None = None


# ------------------------------------------------------------------------------------------- engine call
class Engine:
    def __init__(self, base_url: str, model: str, api_key: str = "none", timeout: float = 900):
        self.base_url, self.model, self.api_key, self.timeout = base_url.rstrip("/"), model, api_key, timeout
        self.reasoning_end_id = self._token_id(GEMMA_REASONING_END)

    def _post(self, path: str, body: dict, root: bool = False) -> dict:
        url = (self.base_url.rsplit("/v1", 1)[0] if root else self.base_url) + path
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def _token_id(self, text: str) -> int | None:
        try:
            ids = self._post("/tokenize", {"model": self.model, "prompt": text, "add_special_tokens": False},
                             root=True).get("tokens") or []
            return ids[0] if len(ids) == 1 else None
        except Exception:
            return None

    def payload(self, messages: list[dict], arm: Arm, temperature: float, top_p: float) -> dict:
        """As halo.environments.rollouts.engine_wire.build_payload builds it for the vLLM backend."""
        body = {"model": self.model, "messages": messages, "temperature": temperature, "top_p": top_p,
                "max_tokens": arm.rollout_max_tokens, "top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0,
                "logprobs": True, "top_logprobs": 0, "return_token_ids": True}
        if arm.thinking_token_budget is not None:
            body["thinking_token_budget"] = arm.thinking_token_budget
        if arm.reasoning_effort is not None:
            body["reasoning_effort"] = arm.reasoning_effort
        if not arm.rollout_thinking:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        return body

    def chat(self, messages, arm, temperature, top_p, retries=4) -> tuple[dict, float]:
        body = self.payload(messages, arm, temperature, top_p)
        for attempt in range(retries):
            t0 = time.time()
            try:
                return self._post("/chat/completions", body), time.time() - t0
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:500]
                if e.code not in (408, 429, 500, 502, 503, 504) or attempt == retries - 1:
                    raise RuntimeError(f"HTTP {e.code}: {detail}") from None
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt == retries - 1:
                    raise
            time.sleep(3 * 2 ** attempt)
        raise RuntimeError("unreachable")

    def cap_preflight(self, budget: int = 32) -> dict:
        """One short request under a tiny thinking cap: is the cap enforced by this server?"""
        arm = Arm("preflight", rollout_max_tokens=512, rollout_max_answer_tokens=512 - budget)
        msgs = [{"role": "user", "content": "Think step by step about whether 1001 is prime, then answer yes or no."}]
        try:
            data, _ = self.chat(msgs, arm, 1.0, 1.0, retries=1)
        except Exception as e:
            return {"ok": False, "error": str(e)[:400]}
        r = self.reasoning_tokens(data["choices"][0])
        return {"ok": r is not None and r <= budget + 8, "reasoning_tokens": r, "budget": budget,
                "content": (data["choices"][0]["message"].get("content") or "")[:200]}

    def reasoning_tokens(self, choice: dict) -> int | None:
        ids = choice.get("token_ids")
        if not ids or self.reasoning_end_id is None:
            return None
        return ids.index(self.reasoning_end_id) if self.reasoning_end_id in ids else len(ids)


# ------------------------------------------------------------------------------------------- episode loop
def classify(content: str, finish_reason: str | None, obs: str | None) -> str:
    """cut_reasoning: the cap hit before any visible text (the thought used the whole turn; the reply is EMPTY);
    cut_answer: the cap hit inside the visible reply (usually a write_file cut mid-stylesheet);
    empty: the model stopped on its own with no visible text."""
    if finish_reason == "length":
        return "cut_answer" if content.strip() else "cut_reasoning"
    if not content.strip():
        return "empty"
    if obs is None or obs.startswith(("Error:", "No valid tool call")):
        return "invalid"
    return "useful"


def run_episode(engine: Engine, task, renderer, arm: Arm, rnd: int, args) -> Episode:
    ep = Episode(arm=arm.name, round=rnd, task_id=task.task_id, template_id=task.template_id, bug_class=task.bug_class)
    ws = Workspace.create(task, renderer, max_renders=args.max_renders, allow_render=True)
    msgs = [{"role": "system", "content": system_prompt(ws)}, {"role": "user", "content": task_prompt(ws)}]
    t_ep = time.time()
    try:
        for _ in range(args.max_turns):
            data, dt = engine.chat(msgs, arm, args.temperature, args.top_p)
            choice = data["choices"][0]
            msg = choice.get("message") or {}
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            fr = choice.get("finish_reason")
            ctoks = int((data.get("usage") or {}).get("completion_tokens") or 0)
            obs, done = None, False
            if fr != "length" and content.strip():
                obs, done = apply_action(ws, content)
            kind = classify(content, fr, obs)
            call = parse_tool_call(content) if content else None
            rtok = engine.reasoning_tokens(choice) if reasoning else 0  # no thought: the ids hold no reasoning close
            ep.turns.append(Turn(kind, fr, ctoks, rtok, len(reasoning), len(content), dt,
                                 call[0] if call else None))
            msgs.append({"role": "assistant", "content": content})
            if kind.startswith("cut"):  # Halo turn recovery: never graded, nudged, retried within max_turns
                msgs.append({"role": "user", "content": PixelFixEnvironment.LENGTH_CUTOFF_NUDGE})
            elif kind == "empty":
                msgs.append({"role": "user", "content": PixelFixEnvironment.EMPTY_TURN_NUDGE})
            else:
                if done:
                    break
                msgs.append({"role": "user", "content": "Observation:\n" + obs})
    except Exception as e:  # engine failure: keep the record, flag it
        ep.error = f"{type(e).__name__}: {e}"[:400]
    ep.submitted = bool(ws.submitted)
    ep.truncated = not ep.submitted and ep.error is None
    train = grade(ws, task.conditions["fixed"])
    held = grade(ws, task.conditions["eval"])
    ep.train_success, ep.heldout_success = bool(train["success"]), bool(held["success"])
    ep.train_reward = float(train.get("reward", 0.0))
    ep.wall_s = time.time() - t_ep
    return ep


# ------------------------------------------------------------------------------------------- summary
def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def summarize_arm(eps: list[Episode], round_walls: list[float], n_gpus: int) -> dict:
    turns = [t for e in eps for t in e.turns]
    n = len(turns) or 1
    kinds = {k: sum(t.kind == k for t in turns) for k in ("useful", "invalid", "cut_reasoning", "cut_answer", "empty")}
    wasted = kinds["cut_reasoning"] + kinds["cut_answer"] + kinds["empty"]
    ctoks = sum(t.completion_tokens for t in turns)
    for t in turns:  # records written before the fix above counted a thought-less turn as all reasoning
        if t.reasoning_chars == 0:
            t.reasoning_tokens = 0
    rtoks = [t.reasoning_tokens for t in turns if t.reasoning_tokens is not None]
    useful = kinds["useful"]
    wall_h = sum(round_walls) / 3600 or 1e-9
    return {
        "episodes": len(eps), "errors": sum(e.error is not None for e in eps), "turns": len(turns),
        "turns_per_episode": len(turns) / max(1, len(eps)),
        "turn_kinds": kinds,
        "wasted_turn_rate": wasted / n,
        "cut_reasoning_rate": kinds["cut_reasoning"] / n, "cut_answer_rate": kinds["cut_answer"] / n,
        "empty_rate": kinds["empty"] / n,
        "invalid_rate": kinds["invalid"] / n,
        "completion_tokens": ctoks,
        "completion_tokens_per_episode": ctoks / max(1, len(eps)),
        "completion_tokens_per_useful_action": ctoks / max(1, useful),
        "wasted_tokens_share": sum(t.completion_tokens for t in turns if t.kind in ("cut_reasoning", "cut_answer", "empty")) / max(1, ctoks),
        "reasoning_tokens_per_turn": _mean(rtoks) if rtoks else None,
        # a thinking cap is enforced if no turn's reasoning runs past it (a few tokens of slack for the forced close)
        "reasoning_over_cap_turns": None,
        "reasoning_share": (sum(rtoks) / max(1, sum(t.completion_tokens for t in turns if t.reasoning_tokens is not None))) if rtoks else None,
        "reasoning_tokens_p50_p90_max": (sorted(rtoks)[len(rtoks) // 2], sorted(rtoks)[int(0.9 * (len(rtoks) - 1))], max(rtoks)) if rtoks else None,
        "submitted_rate": _mean(e.submitted for e in eps),
        "truncation_rate": _mean(e.truncated for e in eps),
        "train_success": _mean(e.train_success for e in eps),
        "heldout_success": _mean(e.heldout_success for e in eps),
        "train_reward": _mean(e.train_reward for e in eps),
        "round_wall_s": round_walls,
        "round_wall_s_median": statistics.median(round_walls) if round_walls else None,
        "episode_wall_s_p50_max": (statistics.median([e.wall_s for e in eps]), max(e.wall_s for e in eps)) if eps else None,
        "episodes_per_gpu_hour": len(eps) / (wall_h * n_gpus),
        "useful_actions_per_gpu_hour": useful / (wall_h * n_gpus),
        "successes_per_gpu_hour": sum(e.heldout_success for e in eps) / (wall_h * n_gpus),
    }


def resummarize(out: Path):
    summary = json.loads((out / "summary.json").read_text())
    by_arm: dict[str, list[Episode]] = {}
    for line in (out / "episodes.jsonl").read_text().splitlines():
        d = json.loads(line)
        d["turns"] = [Turn(**t) for t in d["turns"]]
        by_arm.setdefault(d["arm"], []).append(Episode(**d))
    for name, old in summary["arms"].items():
        s = summarize_arm(by_arm[name], old["round_wall_s"], summary["n_gpus"])
        cap = ARMS[name].thinking_token_budget
        if cap is not None:
            s["reasoning_over_cap_turns"] = sum(t.reasoning_tokens is not None and t.reasoning_tokens > cap + 32
                                                for e in by_arm[name] for t in e.turns)
        s["config"] = old["config"]
        summary["arms"][name] = s
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("resummarized", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=str(ROOT / "data" / "tasks_pilot32.jsonl"))
    ap.add_argument("--arms", nargs="+", default=["baseline", "effort_low", "cap1536", "low_cap1536", "think_off"])
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-turns", type=int, default=12)       # PixelFix training config
    ap.add_argument("--max-renders", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)  # Halo rollout_temperature
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--n-gpus", type=int, default=1, help="GPUs serving the engine (for per-GPU-hour numbers)")
    ap.add_argument("--out", default=str(ROOT / "results" / "local"))
    ap.add_argument("--resummarize", action="store_true", help="recompute summary.json from --out/episodes.jsonl")
    a = ap.parse_args()
    if a.resummarize:
        return resummarize(Path(a.out))
    ensure_browser()  # PIXELFIX_INSTALL_BROWSER=1: Playwright + Chromium on the public Halo image
    engine = Engine(os.environ["EVAL_BASE_URL"], os.environ.get("EVAL_MODEL", "pixelfix"), os.environ.get("EVAL_API_KEY", "none"))
    print(f"reasoning end token id: {engine.reasoning_end_id}", flush=True)
    tasks = read_jsonl(Path(a.tasks))
    if a.limit:
        tasks = tasks[: a.limit]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    local, renderers, lock = threading.local(), [], threading.Lock()

    def get_renderer():
        if not hasattr(local, "r"):
            local.r = make_renderer()
            with lock:
                renderers.append(local.r)
        return local.r

    pre = engine.cap_preflight()
    print(f"thinking-cap preflight: {pre}", flush=True)
    if not pre["ok"]:
        skipped = [n for n in a.arms if ARMS[n].thinking_token_budget is not None]
        print(f"thinking cap NOT enforced; skipping arms {skipped}", flush=True)
        a.arms = [n for n in a.arms if n not in skipped]
    summary = {"cap_preflight": pre, "tasks_file": a.tasks, "n_tasks": len(tasks), "rounds": a.rounds, "max_turns": a.max_turns,
               "temperature": a.temperature, "top_p": a.top_p, "n_gpus": a.n_gpus, "arms": {}}
    try:
        with open(out / "episodes.jsonl", "w") as f, ThreadPoolExecutor(max_workers=len(tasks)) as pool:
            for name in a.arms:
                arm = ARMS[name]
                eps, walls = [], []
                for rnd in range(a.rounds):
                    t0 = time.time()
                    res = list(pool.map(lambda t: run_episode(engine, t, get_renderer(), arm, rnd, a), tasks))
                    walls.append(time.time() - t0)
                    for e in res:
                        f.write(json.dumps(asdict(e)) + "\n")
                    f.flush()
                    eps += res
                    print(f"[{name}] round {rnd}: {walls[-1]:.0f}s, wasted="
                          f"{summarize_arm(res, walls[-1:], a.n_gpus)['wasted_turn_rate']:.2f}", flush=True)
                s = summarize_arm(eps, walls, a.n_gpus)
                cap = arm.thinking_token_budget
                if cap is not None:
                    s["reasoning_over_cap_turns"] = sum(t.reasoning_tokens is not None and t.reasoning_tokens > cap + 32
                                                        for e in eps for t in e.turns)
                s["config"] = {**asdict(arm), "thinking_token_budget": arm.thinking_token_budget,
                               "halo_yaml": arm.halo_yaml()}
                summary["arms"][name] = s
                (out / "summary.json").write_text(json.dumps(summary, indent=2))
                print(json.dumps({name: {k: s[k] for k in ("wasted_turn_rate", "completion_tokens_per_useful_action",
                                                           "heldout_success", "round_wall_s_median", "episodes_per_gpu_hour")}}),
                      flush=True)
    finally:
        for r in renderers:
            try:
                r.close()
            except Exception:
                pass
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
