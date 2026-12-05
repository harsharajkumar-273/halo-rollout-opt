"""Templates -> verified repair tasks. Needs a browser (Renderer) for building; Task itself is plain data.

Task JSON row (one per verified mutation):
  task_id, template_id, bug_class, mutation, report, report_condition, targets,
  files (mutated index.html + styles.css), original_files, toggles, long_text,
  conditions {fixed, pool, eval} (condition keys), contract (checks.build_contract output)
Train/eval split is by template_id, decided before mutation (see split_templates).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import conditions as C
from .checks import build_contract, evaluate
from .mutators import CONSTRAINTS, all_mutations, bug_report

TEMPLATE_FILES = ("index.html", "styles.css")


@dataclass
class Task:
    task_id: str
    template_id: str
    bug_class: str
    mutation: str
    report: str
    report_condition: str
    targets: list[str]
    files: dict[str, str]
    original_files: dict[str, str]
    toggles: list[str]
    long_text: dict[str, str]
    conditions: dict[str, list[str]]
    contract: dict = field(repr=False)

    @property
    def prompt(self) -> str:
        return f"Bug report: {self.report}\nConstraints: {CONSTRAINTS}"

    def to_row(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_row(cls, row: dict) -> "Task":
        return cls(**row)


def load_template(path: Path) -> dict[str, str]:
    return {f: (path / f).read_text() for f in TEMPLATE_FILES}


def template_meta(files: dict[str, str]) -> tuple[list[str], dict[str, str]]:
    """toggles (ids of data-pf-toggle buttons) and long-text variants (id -> text) from the ORIGINAL html."""
    html = files["index.html"]
    toggles, long_text = [], {}
    for tag in re.findall(r"<[a-zA-Z][^>]*data-pf-id=[^>]*>", html):
        m_id = re.search(r'data-pf-id="([^"]+)"', tag)
        if not m_id:
            continue
        if "data-pf-toggle=" in tag:
            toggles.append(m_id.group(1))
        m_long = re.search(r'data-pf-long="([^"]*)"', tag)
        if m_long:
            long_text[m_id.group(1)] = m_long.group(1)
    return toggles, long_text


def split_templates(template_ids: list[str], eval_fraction: float = 0.3) -> dict[str, list[str]]:
    """Deterministic split by template (never by mutation)."""
    ordered = sorted(template_ids, key=lambda t: hashlib.sha256(t.encode()).hexdigest())
    n_eval = max(1, round(len(ordered) * eval_fraction)) if len(ordered) > 1 else 0
    return {"eval": sorted(ordered[:n_eval]), "train": sorted(ordered[n_eval:])}


def build_template_tasks(renderer, template_id: str, files: dict[str, str], max_per_class: int = 3,
                         max_per_name: int = 2, params: dict | None = None,
                         order_seed: str = "") -> tuple[list[Task], dict]:
    """Render the original over its condition universe, build its contract, and keep verified mutations.

    Returns (tasks, report) where report explains what was kept/dropped (for build logs)."""
    toggles, long_text = template_meta(files)
    has_t = bool(toggles)
    css = files["styles.css"]
    ew = C.eval_widths(css)
    conds = {"fixed": [c.key for c in C.train_fixed(has_t)],
             "pool": [c.key for c in C.train_pool(has_t, ew)],
             "eval": [c.key for c in C.eval_conditions(css, has_t)]}
    universe = C.universe(css, has_t)
    original = {c.key: renderer.snapshot(files, c, long_text, toggles) for c in universe}
    contract = build_contract(original)
    info = {"template": template_id, "conditions": len(universe), "layout_invariants": len(contract["layout"]),
            "console_clean": contract["console_clean"], "kept": {}, "candidates": 0}

    # Sanity: the original must pass its own contract everywhere.
    bad = [r for s in original.values() for r in evaluate(s, contract) if not r.ok]
    if bad:
        info["error"] = f"original fails its own contract: {bad[:3]}"
        return [], info

    fixed = [C.Condition.from_key(k) for k in conds["fixed"]]
    tasks: list[Task] = []
    seen_targets: set[tuple] = set()
    per_class: dict[str, int] = {}
    per_name: dict[tuple[str, str], int] = {}
    for mut in all_mutations(css, params, order_seed):
        if per_class.get(mut.bug_class, 0) >= max_per_class:
            continue
        info["candidates"] += 1
        mfiles = {**files, "styles.css": mut.css}
        failing, report_cond = [], None
        behaviour_broken = False
        for c in fixed:
            res = evaluate(renderer.snapshot(mfiles, c, long_text, toggles), contract)
            if any(r.essential and not r.ok for r in res):
                behaviour_broken = True
                break
            f = [r.invariant for r in res if not r.ok]
            if f and report_cond is None:
                failing, report_cond = f, c
        if behaviour_broken or report_cond is None:
            continue
        # Dedupe within a class. Overflow/overlap candidates are generated per CSS rule, so identical
        # symptoms mean near-duplicate tasks; responsive candidates each target a specific media query
        # or wrap rule, so the same symptom from a different mutation type is a different root cause.
        key = (mut.bug_class, mut.name if mut.bug_class == "responsive" else "", *sorted(failing))
        if key in seen_targets or per_name.get((mut.bug_class, mut.name), 0) >= max_per_name:
            continue
        per_name[(mut.bug_class, mut.name)] = per_name.get((mut.bug_class, mut.name), 0) + 1
        seen_targets.add(key)
        per_class[mut.bug_class] = per_class.get(mut.bug_class, 0) + 1
        tid = f"{template_id}__{mut.bug_class}_{mut.name}_{hashlib.sha256(mut.css.encode()).hexdigest()[:6]}"
        tasks.append(Task(tid, template_id, mut.bug_class, mut.name, bug_report(failing[0], report_cond.width),
                          report_cond.key, sorted(failing), mfiles, dict(files), toggles, long_text, conds, contract))
    info["kept"] = per_class
    return tasks, info


def write_jsonl(path: Path, tasks: list[Task]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for t in tasks:
            f.write(json.dumps(t.to_row()) + "\n")


def read_jsonl(path: Path) -> list[Task]:
    with open(path) as f:
        return [Task.from_row(json.loads(l)) for l in f if l.strip()]


# ---------------------------------------------------------------------------------------------------
# Multi-bug tasks: 2-3 single bugs, each verified on its own, composed on one page. Each component edits
# a different CSS rule, and each one alone already breaks an invariant at a train-fixed condition, so
# the composite passes only if EVERY component is repaired. The report names one symptom and says how
# many separate bugs there are; the agent has to find the rest (rendering helps, guessing does not).

def _edits(orig: str, mutated: str) -> list[tuple[int, int, str]]:
    import difflib
    sm = difflib.SequenceMatcher(None, orig, mutated, autojunk=False)
    return [(i1, i2, mutated[j1:j2]) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal"]


def _rule_ids(orig: str, edits) -> set[int] | None:
    """Index of the innermost rule each edit falls in; None if an edit is outside every rule body."""
    from .mutators import rules
    spans = [(s, e) for s, e, _, _ in rules(orig)]
    out = set()
    for i1, i2, _ in edits:
        hit = [k for k, (s, e) in enumerate(spans) if s <= i1 and i2 <= e]
        if not hit:
            return None
        out.add(hit[0])
    return out


def compose_css(orig: str, mutated_list: list[str]) -> str | None:
    """Apply several single-mutation stylesheets to the original at once; None if two touch the same rule."""
    all_edits, used = [], set()
    for m in mutated_list:
        ed = _edits(orig, m)
        ids = _rule_ids(orig, ed)
        if not ed or ids is None or ids & used:
            return None
        used |= ids
        all_edits += ed
    out = orig
    for i1, i2, rep in sorted(all_edits, key=lambda e: e[0], reverse=True):
        out = out[:i1] + rep + out[i2:]
    return out


def build_multi_tasks(renderer, singles: list[Task], k: int = 2, max_tasks: int = 4,
                      seed: str = "") -> list[Task]:
    """Compose verified single-bug tasks of ONE template into k-bug tasks (distinct classes first)."""
    import itertools
    import random
    if len(singles) < k:
        return []
    t0 = singles[0]
    orig = t0.original_files["styles.css"]
    fixed = [C.Condition.from_key(key) for key in t0.conditions["fixed"]]
    combos = list(itertools.combinations(range(len(singles)), k))
    rng = random.Random(hashlib.sha256(f"{seed}:{t0.template_id}:{k}".encode()).hexdigest())
    rng.shuffle(combos)
    combos.sort(key=lambda c: -len({singles[i].bug_class for i in c}))  # more distinct classes first
    out, used_muts = [], set()
    for combo in combos:
        if len(out) >= max_tasks:
            break
        parts = [singles[i] for i in combo]
        sig = frozenset(p.task_id for p in parts)
        if sig in used_muts:
            continue
        css = compose_css(orig, [p.files["styles.css"] for p in parts])
        if css is None:
            continue
        mfiles = {**t0.original_files, "styles.css": css}
        failing, report_cond, broken = set(), None, False
        for c in fixed:
            res = evaluate(renderer.snapshot(mfiles, c, t0.long_text, t0.toggles), t0.contract)
            if any(r.essential and not r.ok for r in res):
                broken = True
                break
            f = [r.invariant for r in res if not r.ok]
            failing |= set(f)
            if f and report_cond is None:
                report_cond = c
        if broken or report_cond is None:
            continue
        used_muts.add(sig)
        lead = parts[0]
        report = (f"{lead.report} This page has {k} separate layout bugs; the report describes only one "
                  f"of them. Find and fix all of them.")
        name = "+".join(f"{p.bug_class}/{p.mutation}" for p in parts)
        tid = f"{t0.template_id}__multi{k}_{hashlib.sha256(css.encode()).hexdigest()[:8]}"
        out.append(Task(tid, t0.template_id, f"multi{k}", name, report, lead.report_condition,
                        sorted(failing), mfiles, dict(t0.original_files), t0.toggles, t0.long_text,
                        t0.conditions, t0.contract))
    return out
