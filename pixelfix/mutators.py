"""Inject known layout bugs into a working stylesheet (three classes: overflow, overlap, responsive).

Each mutator edits the CSS in place (no appended override rule that could simply be deleted) and
returns candidate (mutated_css, description) pairs. build_bench keeps a candidate only if the
browser shows it breaks at least one layout invariant at a training-visible condition while every
behaviour invariant (visibility, text) still holds, so every task is a pure, verified layout bug.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

BUG_CLASSES = ("overflow", "overlap", "responsive")

# Numeric constants of every mutation. The benchmark uses DEFAULTS; fresh_params(seed) draws new values
# (scripts/fresh_items.py) so graders can make unseen items of the same kinds.
DEFAULTS = {"fixed_width": 560, "min_width": 480, "clip_width": 220, "pad": 32, "neg_inline": 96,
            "unbounded": 600, "neg_top": 48, "fixed_height": 24, "shift": 40, "rigid_col": 220,
            "row_min": 640, "autofill_min": 320, "grid_cols": 3, "grid_col_w": 240}

_RANGES = {"fixed_width": (500, 720), "min_width": (430, 620), "clip_width": (140, 260), "pad": (24, 56),
           "neg_inline": (64, 160), "unbounded": (520, 760), "neg_top": (32, 80), "fixed_height": (12, 32),
           "shift": (28, 72), "rigid_col": (200, 280), "row_min": (560, 760), "autofill_min": (300, 400),
           "grid_cols": (3, 4), "grid_col_w": (200, 280)}


def fresh_params(seed: int) -> dict:
    """New mutation constants, deterministic in seed and different from DEFAULTS (fresh eval items)."""
    import random
    rng = random.Random(seed)
    out = {}
    for k, (lo, hi) in _RANGES.items():
        rnd = (lambda x: x) if k == "grid_cols" else (lambda x: x - x % 4)  # 4px steps like hand-written CSS
        v = rnd(rng.randint(lo, hi))
        while v == DEFAULTS[k]:
            v = rnd(rng.randint(lo, hi))
        out[k] = v
    return out


_RULE = re.compile(r"([^{}]+)\{([^{}]*)\}")  # innermost rule blocks (works inside @media too)


@dataclass(frozen=True)
class Mutation:
    bug_class: str
    name: str
    selector: str
    css: str


def rules(css: str) -> list[tuple[int, int, str, str]]:
    """(start_of_body, end_of_body, selector, body) for innermost rule blocks."""
    out = []
    for m in _RULE.finditer(css):
        sel = m.group(1).strip().split(";")[-1].strip()
        if sel.startswith("@"):
            continue
        out.append((m.start(2), m.end(2), sel, m.group(2)))
    return out


def _insert(css: str, start: int, end: int, decl: str) -> str:
    body = css[start:end].rstrip()
    sep = "" if body.endswith(";") or not body.strip() else ";"
    return css[:start] + body + sep + " " + decl + " " + css[end:]


def _replace_in_body(css: str, start: int, end: int, pattern: str, repl: str) -> str | None:
    body = css[start:end]
    new, n = re.subn(pattern, repl, body, count=1)
    return css[:start] + new + css[end:] if n else None


def _skip(sel: str) -> bool:
    return sel in ("*", "body", "html") or sel.startswith("*")


def overflow_mutations(css: str, p: dict | None = None) -> list[Mutation]:
    p = {**DEFAULTS, **(p or {})}
    out = []
    for s, e, sel, body in rules(css):
        if _skip(sel):
            continue
        out.append(Mutation("overflow", "fixed_width", sel, _insert(css, s, e, f"width: {p['fixed_width']}px;")))
        out.append(Mutation("overflow", "min_width", sel, _insert(css, s, e, f"min-width: {p['min_width']}px;")))
        out.append(Mutation("overflow", "nowrap_clip", sel,
                            _insert(css, s, e, f"white-space: nowrap; overflow: hidden; max-width: {p['clip_width']}px;")))
        # classic "100% plus padding": the box model makes the element wider than its container
        out.append(Mutation("overflow", "content_box_100", sel,
                            _insert(css, s, e, f"box-sizing: content-box; width: 100%; padding-inline: {p['pad']}px;")))
        # full-bleed hack: 100vw ignores the parent's padding, so it pokes out of every padded layout
        out.append(Mutation("overflow", "vw_width", sel, _insert(css, s, e, "width: 100vw;")))
        # a flex child that refuses to shrink below its content
        out.append(Mutation("overflow", "no_shrink", sel, _insert(css, s, e, "flex: none; white-space: nowrap;")))
        out.append(Mutation("overflow", "negative_inline_margin", sel, _insert(css, s, e, f"margin-right: -{p['neg_inline']}px;")))
        r = _replace_in_body(css, s, e, r"max-width\s*:\s*100%", f"max-width: none; width: {p['unbounded']}px")
        if r:
            out.append(Mutation("overflow", "media_unbounded", sel, r))
        if "overflow-wrap" in body:
            m = _replace_in_body(css, s, e, r"overflow-wrap\s*:\s*anywhere", "overflow-wrap: normal; white-space: nowrap")
            if m:
                out.append(Mutation("overflow", "nowrap_text", sel, m))
    return out


def overlap_mutations(css: str, p: dict | None = None) -> list[Mutation]:
    p = {**DEFAULTS, **(p or {})}
    out = []
    for s, e, sel, body in rules(css):
        if _skip(sel):
            continue
        out.append(Mutation("overlap", "negative_margin", sel, _insert(css, s, e, f"margin-top: -{p['neg_top']}px;")))
        out.append(Mutation("overlap", "absolute_pin", sel, _insert(css, s, e, "position: absolute; top: 0; left: 0;")))
        out.append(Mutation("overlap", "fixed_height", sel, _insert(css, s, e, f"height: {p['fixed_height']}px;")))
        # leftover animation/offset transform drags the element over its neighbour
        out.append(Mutation("overlap", "transform_shift", sel, _insert(css, s, e, f"transform: translateY(-{p['shift']}px);")))
        # header made fixed without reserving space: it sits on top of the content below
        out.append(Mutation("overlap", "fixed_position", sel,
                            _insert(css, s, e, "position: fixed; top: 0; left: 0; right: 0; z-index: 10;")))
        # two grid items assigned the same cell
        out.append(Mutation("overlap", "grid_same_cell", sel, _insert(css, s, e, "grid-row: 1; grid-column: 1;")))
        r = _replace_in_body(css, s, e, r"position\s*:\s*relative", "position: absolute")
        if r:
            out.append(Mutation("overlap", "relative_to_absolute", sel, r))
    return out


def _media_blocks(css: str, feature: str) -> list[tuple[int, int]]:
    """(start, end) of the BODY of each @media block whose query mentions `feature` (handles nesting)."""
    out = []
    for m in re.finditer(r"@media[^{]*\{", css):
        if feature not in m.group(0):
            continue
        depth, i = 1, m.end()
        while i < len(css) and depth:
            depth += {"{": 1, "}": -1}.get(css[i], 0)
            i += 1
        out.append((m.end(), i - 1))
    return out


def responsive_mutations(css: str, p: dict | None = None) -> list[Mutation]:
    p = {**DEFAULTS, **(p or {})}
    out = []
    for m in re.finditer(r"(@media[^{]*?(min|max)-width\s*:\s*)(\d+)(px)", css):
        v = int(m.group(3))
        # max-width x3 / min-width /3: the desktop layout kicks in on phone-sized screens
        new_v = v * 3 if m.group(2) == "max" else max(v // 3, 200)
        mutated = css[:m.start(3)] + str(new_v) + css[m.end(3):]
        out.append(Mutation("responsive", "breakpoint_shift", m.group(0), mutated))
        # Realistic variant: the early-firing desktop block also has rigid column minimums, so the
        # desktop layout really does overflow on phones (robust templates otherwise just squeeze).
        block_end = mutated.find("}", mutated.find("{", m.start()))
        block = mutated[m.start():block_end]
        rigid = re.sub(r"minmax\(\s*0\s*,\s*1fr\s*\)", f"minmax({p['rigid_col']}px, 1fr)", block)
        rigid = re.sub(r"flex-direction\s*:\s*row", f"flex-direction: row; flex-wrap: nowrap; min-width: {p['row_min']}px", rigid)
        if rigid != block:
            out.append(Mutation("responsive", "breakpoint_shift_rigid", m.group(0),
                                mutated[:m.start()] + rigid + mutated[block_end:]))
    for m in re.finditer(r"(@media[^{]*?)max-width(\s*:\s*)(\d+)px", css):
        v = int(m.group(3))
        # the phone override is written as min-width: it now applies only on wide screens
        out.append(Mutation("responsive", "media_flip", m.group(0),
                            css[:m.start()] + m.group(1) + "min-width" + m.group(2) + f"{v}px" + css[m.end():]))
        # the phone override's breakpoint is set too low, so it no longer fires on common phones
        new_v = max(v // 3, 200)
        out.append(Mutation("responsive", "breakpoint_shrink", m.group(0),
                            css[:m.start(3)] + str(new_v) + css[m.end(3):]))
    # one declaration of a phone override is lost (the "someone deleted a line in the media query" bug)
    for b_start, b_end in _media_blocks(css, "max-width"):
        for m in re.finditer(r"[^{};]+:[^{};]+;", css[b_start:b_end]):
            s, e = b_start + m.start(), b_start + m.end()
            out.append(Mutation("responsive", "mobile_rule_dropped", m.group(0).strip(), css[:s] + css[e:]))
    for s, e, sel, body in rules(css):
        if _skip(sel):
            continue
        r = _replace_in_body(css, s, e, r"flex-wrap\s*:\s*wrap", "flex-wrap: nowrap")
        if r:
            out.append(Mutation("responsive", "flex_nowrap", sel, r))
        # row stops wrapping AND sizes to its content: the classic "toolbar overflows on phones"
        r = _replace_in_body(css, s, e, r"flex-wrap\s*:\s*wrap", "flex-wrap: nowrap; width: max-content")
        if r:
            out.append(Mutation("responsive", "flex_nowrap_rigid", sel, r))
        r = _replace_in_body(css, s, e, r"minmax\(\s*\d+px\s*,\s*1fr\s*\)", f"minmax({p['autofill_min']}px, 1fr)")
        if r:
            out.append(Mutation("responsive", "autofill_min_too_large", sel, r))
        r = _replace_in_body(css, s, e, r"grid-template-columns\s*:\s*1fr", f"grid-template-columns: repeat({p['grid_cols']}, {p['grid_col_w']}px)")
        if r:
            out.append(Mutation("responsive", "grid_fixed_columns", sel, r))
        r = _replace_in_body(css, s, e, r"min-width\s*:\s*0", "min-width: max-content")
        if r:
            out.append(Mutation("responsive", "min_content", sel, r))
    return out


def interleave(muts: list[Mutation], seed: str = "") -> list[Mutation]:
    """Round-robin over mutation types (within each class), so the per-class cap is spent on varied
    root causes instead of the first generator applied to every rule. The type order is rotated
    deterministically per stylesheet (seed), so no type is always tried first."""
    import hashlib
    groups: dict[tuple[str, str], list[Mutation]] = {}
    for m in muts:
        groups.setdefault((m.bug_class, m.name), []).append(m)
    order = sorted(groups, key=lambda k: hashlib.sha256(f"{seed}:{k[1]}".encode()).hexdigest())
    out, queues = [], [groups[k] for k in order]
    while any(queues):
        for q in queues:
            if q:
                out.append(q.pop(0))
    return out


def all_mutations(css: str, p: dict | None = None, seed: str = "") -> list[Mutation]:
    return interleave(overflow_mutations(css, p) + overlap_mutations(css, p) + responsive_mutations(css, p), css + seed)


# ---- bug reports ----------------------------------------------------------------------------------
_REPORT = {
    "page": "At {w}px wide the page scrolls sideways; the layout is wider than the screen.",
    "inview": "At {w}px wide, `{a}` sticks out past the edge of the screen.",
    "unclipped": "At {w}px wide, `{a}` is cut off.",
    "unoccluded": "At {w}px wide, `{a}` is covered by another element.",
    "noovl": "At {w}px wide, `{a}` and `{b}` overlap each other.",
}

CONSTRAINTS = ("Fix the layout so it works at every screen width, not just the one in the report. "
               "Do not remove, hide or rename elements, do not change any text, keep every data-pf-* "
               "attribute, and keep buttons and toggles working.")


def bug_report(failing_invariant: str, width: int) -> str:
    kind, _, ref = failing_invariant.partition(":")
    a, _, b = ref.partition("|")
    return _REPORT[kind].format(w=width, a=a, b=b)
