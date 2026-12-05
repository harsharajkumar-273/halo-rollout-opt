"""Browser conditions (viewport width, content variant, UI state) and the train/eval condition pools.

The research question is whether a repair learned under the reward's browser conditions holds under
conditions the reward never checked. So the pools are disjoint by construction:

  TRAIN_FIXED   - the K conditions a "fixed" reward always checks (also what run_checks shows the agent)
  TRAIN_POOL    - widths a "sampled" reward draws K conditions from (matched budget)
  EVAL_*        - held-out widths (incl. breakpoint neighbours), long content, every UI state
Long content is eval-only for every training regime.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

STATES = ("default", "expanded")      # expanded = every data-pf-toggle clicked once
CONTENTS = ("default", "long")        # long = data-pf-long text swapped in


@dataclass(frozen=True, order=True)
class Condition:
    width: int
    content: str = "default"
    state: str = "default"

    @property
    def key(self) -> str:
        return f"w{self.width}|{self.content}|{self.state}"

    @classmethod
    def from_key(cls, key: str) -> "Condition":
        w, c, s = key.split("|")
        return cls(int(w[1:]), c, s)


TRAIN_FIXED_WIDTHS = (375, 1280)
TRAIN_POOL_WIDTHS = (360, 375, 412, 480, 540, 820, 1024, 1280, 1366)
EVAL_WIDTHS = (320, 390, 430, 600, 768, 900, 1440)
BREAKPOINT_OFFSETS = (-8, 8)
MIN_WIDTH, MAX_WIDTH = 300, 1600


def breakpoints(css: str) -> list[int]:
    """Pixel breakpoints used in media queries of the ORIGINAL stylesheet."""
    return sorted({int(v) for v in re.findall(r"@media[^{]*?(?:min|max)-width\s*:\s*(\d+)px", css)})


def _states(has_toggles: bool) -> tuple[str, ...]:
    return STATES if has_toggles else ("default",)


def train_fixed(has_toggles: bool) -> list[Condition]:
    return [Condition(w, "default", s) for w in TRAIN_FIXED_WIDTHS for s in _states(has_toggles)]


def train_pool(has_toggles: bool, eval_widths: set[int]) -> list[Condition]:
    return [Condition(w, "default", s) for w in TRAIN_POOL_WIDTHS if w not in eval_widths
            for s in _states(has_toggles)]


def eval_widths(original_css: str) -> set[int]:
    ws = set(EVAL_WIDTHS)
    for bp in breakpoints(original_css):
        ws.update(bp + d for d in BREAKPOINT_OFFSETS if MIN_WIDTH <= bp + d <= MAX_WIDTH)
    return ws - set(TRAIN_FIXED_WIDTHS)


def eval_conditions(original_css: str, has_toggles: bool) -> list[Condition]:
    return [Condition(w, c, s) for w in sorted(eval_widths(original_css)) for c in CONTENTS
            for s in _states(has_toggles)]


def universe(original_css: str, has_toggles: bool) -> list[Condition]:
    ew = eval_widths(original_css)
    conds = set(train_fixed(has_toggles)) | set(train_pool(has_toggles, ew)) | set(
        eval_conditions(original_css, has_toggles))
    return sorted(conds)


def sample_train(pool: list[Condition], k: int, seed: int) -> list[Condition]:
    """K conditions for a 'sampled' reward; same K as the fixed set so the render budget is matched."""
    rng = random.Random(seed)
    return rng.sample(pool, min(k, len(pool)))
