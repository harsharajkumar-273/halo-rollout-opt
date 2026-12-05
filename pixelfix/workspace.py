"""Per-episode workspace, agent tools and grading. The renderer is injected (one browser per worker).

Information is matched across reward regimes: run_checks always reports the contract at the bug
report's condition only, whether the reward checks the fixed conditions or sampled ones.
render and run_checks share one per-episode budget (max_renders).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import conditions as C
from .checks import Result, evaluate, score, split_fix_preservation
from .render import format_observation
from .tasks import TEMPLATE_FILES, Task

MAX_FILE_CHARS = 30_000
DEFAULT_MAX_RENDERS = 8
REWARD_REGIMES = ("fixed", "sampled")


@dataclass
class Workspace:
    task: Task
    renderer: object
    files: dict[str, str] = field(default_factory=dict)
    writes: list[tuple[str, str]] = field(default_factory=list)
    renders_used: int = 0
    max_renders: int = DEFAULT_MAX_RENDERS
    submitted: bool = False
    final_message: str = ""
    allow_render: bool = True  # False for the source-only baseline
    render_mode: str = "text"  # "text" = structured layout (training); "image" = screenshot (inference-only study)
    pending_images: list[bytes] = field(default_factory=list)  # screenshots for the caller to attach

    @classmethod
    def create(cls, task: Task, renderer, max_renders: int = DEFAULT_MAX_RENDERS, allow_render: bool = True,
               render_mode: str = "text"):
        if render_mode not in ("text", "image"):
            raise ValueError("render_mode must be 'text' or 'image'")
        return cls(task, renderer, dict(task.files), max_renders=max_renders, allow_render=allow_render,
                   render_mode=render_mode)

    def __getstate__(self):
        # Halo's Ray actors cloudpickle the trajectory (incl. info["workspace"]) when returning episodes.
        # The Renderer holds a ThreadPoolExecutor and Playwright asyncio internals -- unpicklable. Drop it;
        # the owning environment re-attaches a renderer on __setstate__-side use (see halo_env._ws).
        d = self.__dict__.copy()
        d["renderer"] = None
        d["pending_images"] = []
        return d

    def __setstate__(self, d):
        self.__dict__.update(d)

    def _snapshot(self, cond: C.Condition) -> dict:
        return self.renderer.snapshot(self.files, cond, self.task.long_text, self.task.toggles)

    def _budget(self) -> str | None:
        if not self.allow_render:
            return "Error: rendering is disabled in this condition."
        if self.renders_used >= self.max_renders:
            return f"Error: render budget exhausted ({self.max_renders} per episode)."
        self.renders_used += 1
        return None

    # ---- tools ---------------------------------------------------------------------------------
    def list_files(self) -> str:
        return "\n".join(sorted(self.files))

    def read_file(self, path: str) -> str:
        return self.files[path] if path in self.files else f"Error: no such file {path!r}. Files: {', '.join(sorted(self.files))}"

    def write_file(self, path: str, content: str) -> str:
        if path not in TEMPLATE_FILES:
            return f"Error: you can only write {', '.join(TEMPLATE_FILES)}."
        if len(content) > MAX_FILE_CHARS:
            return f"Error: file too large (max {MAX_FILE_CHARS} chars)."
        self.files[path] = content
        self.writes.append((path, content))
        return f"Wrote {len(content)} chars to {path}."

    def render(self, width: int, state: str = "default") -> str:
        if err := self._budget():
            return err
        width = max(C.MIN_WIDTH, min(C.MAX_WIDTH, int(width)))
        if state not in C.STATES or (state == "expanded" and not self.task.toggles):
            state = "default"
        cond = C.Condition(width, "default", state)
        if self.render_mode == "image":
            self.pending_images.append(
                self.renderer.screenshot(self.files, cond, self.task.long_text, self.task.toggles))
            return f"Screenshot of the page at width {width}px (state {state}) is attached."
        return format_observation(self._snapshot(cond))

    def run_checks(self) -> str:
        if err := self._budget():
            return err
        cond = C.Condition.from_key(self.task.report_condition)
        res = evaluate(self._snapshot(cond), self.task.contract)
        bad = [r for r in res if not r.ok]
        head = f"{len(res) - len(bad)}/{len(res)} checks pass at width {cond.width}px."
        return "\n".join([head] + [f"FAIL {r.invariant}: {r.detail}" for r in bad[:15]])

    def submit(self, message: str = "") -> str:
        self.submitted = True
        self.final_message = message
        return "Submitted."

    # ---- grading -------------------------------------------------------------------------------
    def results_on(self, keys: list[str]) -> list[Result]:
        out: list[Result] = []
        for k in keys:
            out += evaluate(self._snapshot(C.Condition.from_key(k)), self.task.contract)
        return out


def reward_keys(task: Task, regime: str, seed: int) -> list[str]:
    """Conditions the training reward checks. Same count K for both regimes (matched render budget)."""
    if regime not in REWARD_REGIMES:
        raise ValueError(f"regime must be one of {REWARD_REGIMES}")
    fixed = task.conditions["fixed"]
    if regime == "fixed":
        return list(fixed)
    pool = [C.Condition.from_key(k) for k in task.conditions["pool"]]
    return [c.key for c in C.sample_train(pool, len(fixed), seed)]


def grade(ws: Workspace, keys: list[str], by_condition: bool = False) -> dict:
    """Score the submitted files on `keys`. by_condition=True also returns per-condition success
    (same renders, no extra cost) for the held-out axis breakdown."""
    if not ws.submitted:
        out = {"success": False, "reward": 0.0, "pass_frac": 0.0, "essential_fail": False, "submitted": False}
        if by_condition:
            out["by_condition"] = {k: False for k in keys}
        return out
    res, per = [], {}
    for k in keys:
        r = evaluate(ws._snapshot(C.Condition.from_key(k)), ws.task.contract)
        per[k] = all(x.ok for x in r)
        res += r
    out = score(res)
    out.update(split_fix_preservation(res, set(ws.task.targets)))
    out["submitted"] = True
    if by_condition:
        out["by_condition"] = per
    return out


HELDOUT_AXES = ("width", "breakpoint", "long_content", "expanded_state")


def axis_of(task: Task, key: str) -> str:
    """Which held-out axis a condition probes. Long content and expanded state take precedence, so
    'width' / 'breakpoint' are pure viewport shifts with default content and state."""
    c = C.Condition.from_key(key)
    if c.content == "long":
        return "long_content"
    if c.state == "expanded":
        return "expanded_state"
    bps = C.breakpoints(task.original_files["styles.css"])
    if any(abs(c.width - b) <= max(abs(d) for d in C.BREAKPOINT_OFFSETS) for b in bps):
        return "breakpoint"
    return "width"


def axis_success(task: Task, by_condition: dict[str, bool]) -> dict[str, bool]:
    """Per held-out axis: success iff every condition on that axis passes (axes with no conditions omitted)."""
    out: dict[str, bool] = {}
    for k, ok in by_condition.items():
        a = axis_of(task, k)
        out[a] = out.get(a, True) and ok
    return out
