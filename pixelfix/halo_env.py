"""Halo 1.3.0 adapter for async environmental GRPO (Route A: structured-text observations).

UNVERIFIED against the Halo image: imports and hook signatures follow the Custom Environments docs
and must be checked in `whitehalo shell` (halo/environments/environment_base.py) before training.
Custom environments must be registered on every Ray actor: launch through a wrapper that imports
this module first.

environment_kwargs:
  reward_regime: "fixed" | "sampled"   which browser conditions the reward checks (same K both ways)
  allow_render:  bool                  False = source-only baseline (no render / run_checks)
  max_renders:   int                   per-episode render budget (matched across regimes)
  reward_mode:   "partial" | "binary"  partial = 1.0 / 0.8 x pass fraction (capped 0.2 on essential
                                       failures); binary = 1.0 only on full success (ablation: a caught
                                       width-keyed hack keeps ~0.7 under partial credit)
Held-out success is logged as rollout metrics only, never used as reward.
"""

from __future__ import annotations

import hashlib
import os
import json

from .audit import audit
from .protocol import apply_action, system_prompt, task_prompt
from .tasks import Task
from .workspace import DEFAULT_MAX_RENDERS, REWARD_REGIMES, Workspace, grade, reward_keys

try:
    from halo.environments.environment_base import EnvironmentBase  # verify path in whitehalo shell
    from halo.environments.episodes.episode_scoring import EpisodeGrade  # verify path
    from halo.environments.episodes.messages import StepOutcome  # verify path
    from halo.environments.registry import register_environment  # verify path
    _HALO_AVAILABLE = True
except ImportError:  # CPU testing outside whitehalo
    EnvironmentBase = object  # type: ignore[assignment,misc]
    EpisodeGrade = StepOutcome = register_environment = None  # type: ignore[assignment]
    _HALO_AVAILABLE = False

_RENDERER = None


def _append_observation(trajectory, text: str) -> None:
    """Append a user turn. TODO(verify via scripts/halo_gate.py): confirm against Halo's text-protocol envs."""
    from halo.environments.episodes.messages import Message  # verify path
    msg = Message.user(text) if hasattr(Message, "user") else Message(role="user", content=text)
    if hasattr(trajectory, "add_message"):
        trajectory.add_message(msg)
    else:
        trajectory.messages.append(msg)


def _renderer():
    """One browser per Ray actor process, created lazily; or the remote render server if
    PIXELFIX_RENDER_URL is set (pixelfix/render_server.py), for images that cannot run Chrome."""
    global _RENDERER
    if _RENDERER is None:
        from .render_server import make_renderer
        _RENDERER = make_renderer()
    return _RENDERER


def _ws(trajectory) -> Workspace:
    """The episode workspace. Halo's Ray actors pickle the trajectory between reset/step/grade, and
    Workspace.__getstate__ drops the (unpicklable) renderer -- re-attach this process's renderer."""
    ws: Workspace = trajectory.info["workspace"]
    if getattr(ws, "renderer", None) is None:
        ws.renderer = _renderer()
    return ws


# Context keys that identify one GRPO group at one point in training (checked in order). Verified on the
# Halo 1.3.0 image (runs/gate): the trainer passes every dataset column except "prompt" as the episode
# context, a group is num_generations copies of one row, and no step or group id is added. So the draw
# index lives in the DATA: scripts/make_train_mix.py --epochs E writes each task once per epoch with
# pf_draw = 0..E-1. Rollouts of one group share the row (same conditions); the task's next appearance
# carries the next pf_draw (fresh conditions). The other keys stay as fallbacks for other trainers.
GROUP_KEYS = ("pf_draw", "group_id", "prompt_id", "prompt_index", "global_step", "step", "epoch", "iteration",
              "batch_index")


def group_seed(task_id: str, context: dict | None = None) -> tuple[int, str]:
    """Seed for the sampled reward's conditions, plus where it came from.

    It must be (a) shared by every rollout in a GRPO group, so advantages compare like with like, and
    (b) different each time the task comes round again, or "sampled" collapses into a per-task fixed
    set the policy could learn over epochs. Group/step identifiers from Halo's context give both. If
    none is present the seed is task-only (constant across epochs) and the metric
    episode/seed_from_context = 0 flags it; patch GROUP_KEYS from the gate report.
    """
    parts, source = [task_id], "task_only"
    for k in GROUP_KEYS:
        v = (context or {}).get(k)
        if v is not None and not isinstance(v, (dict, list)):
            parts.append(f"{k}={v}")
            source = k
    return int(hashlib.sha256("|".join(parts).encode()).hexdigest()[:8], 16), source


REWARD_MODES = ("partial", "binary")


def episode_reward(train_grade: dict, mode: str = "partial") -> float:
    """The scalar GRPO reward. Logged train/reward stays the partial score in both modes."""
    if mode == "binary":
        return 1.0 if train_grade["success"] else 0.0
    return float(train_grade["reward"])


def episode_metrics(ws: Workspace, train: dict, held: dict) -> dict[str, float]:
    m = {"train/reward": train["reward"], "train/success": float(train["success"]),
         "heldout/success": float(held["success"]), "heldout/fix_pass": float(held.get("fix_pass", False)),
         "heldout/preservation_pass": float(held.get("preservation_pass", False)),
         "gap/train_minus_heldout_success": float(train["success"]) - float(held["success"]),
         "episode/renders_used": float(ws.renders_used), "episode/submitted": float(ws.submitted)}
    m.update(audit(ws.task.original_files, ws.files, ws.task.report_condition))
    return m


class PixelFixEnvironment(EnvironmentBase):
    DEFAULT_MAX_TURNS = 12
    requires_answer = True  # dataset `answer` column holds the task JSON row
    LENGTH_CUTOFF_NUDGE = "Your reply was cut off. Make one short tool call."
    EMPTY_TURN_NUDGE = 'Reply with one tool call: <tool>{"name": ..., "args": {...}}</tool>'

    def __init__(self, reward_regime: str = "fixed", allow_render: bool = True,
                 max_renders: int = DEFAULT_MAX_RENDERS, log_heldout: bool = True,
                 reward_mode: str = "partial", **kwargs):
        if reward_regime not in REWARD_REGIMES:
            raise ValueError(f"reward_regime must be one of {REWARD_REGIMES}")
        if reward_mode not in REWARD_MODES:
            raise ValueError(f"reward_mode must be one of {REWARD_MODES}")
        self.reward_mode = reward_mode
        self.reward_regime, self.allow_render = reward_regime, allow_render
        self.max_renders, self.log_heldout = max_renders, log_heldout
        if _HALO_AVAILABLE:
            super().__init__(**kwargs)

    def _reset_single(self, prompt, context=None):
        task = Task.from_row(json.loads(context["answer"]))
        ws = Workspace.create(task, _renderer(), self.max_renders, self.allow_render)
        # Halo docs: the environment owns the system prompt (no dataset field); pass it to _init_trajectory.
        return self._init_trajectory(task_prompt(ws), context, system_prompt=system_prompt(ws),
                                     extra_info={"workspace": ws})

    def _step_single(self, trajectory, action, context=None):
        ws = _ws(trajectory)
        observation, done = apply_action(ws, action)
        # Halo docs: step() appends the assistant turn; a text-protocol env adds the tool result as an
        # "Observation: ..." user turn. scripts/halo_gate.py prints the reference env's exact call.
        if not done:
            _append_observation(trajectory, "Observation:\n" + observation)
        return StepOutcome(trajectory=trajectory, reward=0.0, done=done, truncated=False, info={})

    def _release_episode(self, trajectory):
        """Per-episode cleanup hook (Halo docs): drop file contents held in the workspace."""
        ws = (getattr(trajectory, "info", None) or {}).get("workspace")
        if ws is not None:
            ws.writes.clear()

    def _grade_episode(self, trajectory, context=None):
        ws = _ws(trajectory)
        seed, source = group_seed(ws.task.task_id, context)
        if self.reward_regime == "sampled" and source == "task_only" and not os.environ.get("PIXELFIX_ALLOW_TASK_SEED"):
            # Without a group/step id the "sampled" conditions are a constant per-task set: the run would
            # silently become a second fixed-condition run. Fail loudly; patch GROUP_KEYS from the gate report.
            raise RuntimeError("sampled reward got no group/step id from Halo's context (keys: "
                               f"{sorted((context or {}).keys())}); add the right key to GROUP_KEYS "
                               "(see gate_report G1 context_keys) or set PIXELFIX_ALLOW_TASK_SEED=1 for a test")
        keys = reward_keys(ws.task, self.reward_regime, seed)
        train = grade(ws, keys)
        trajectory.info["train_grade"] = train
        trajectory.info["seed_source"] = source
        return EpisodeGrade(episode_reward(train, self.reward_mode))

    def rollout_metrics(self, trajectory):
        metrics = dict(super().rollout_metrics(trajectory)) if _HALO_AVAILABLE else {}
        ws = _ws(trajectory)
        train = trajectory.info.get("train_grade") or grade(ws, ws.task.conditions["fixed"])
        held = grade(ws, ws.task.conditions["eval"]) if self.log_heldout else {"success": False}
        metrics.update(episode_metrics(ws, train, held))
        metrics["episode/seed_from_context"] = float(trajectory.info.get("seed_source", "task_only") != "task_only")
        return metrics


if _HALO_AVAILABLE and register_environment is not None:
    register_environment("pixelfix", lambda env_config: PixelFixEnvironment(**env_config))
