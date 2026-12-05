"""Behavioural contracts: derived from the ORIGINAL page, checked on the agent's page. Pure Python.

A contract records, for every condition in the template's universe, what the original page does:
  behaviour invariants (essential): each tracked element's visibility and text match the original;
                                    no console/page errors if the original had none
  layout invariants:                properties the original satisfies under EVERY condition, e.g.
                                    no horizontal scroll, element inside viewport, not clipped,
                                    not covered, no overlap within a data-pf-noovl group
Layout invariants only apply where the element is expected to be visible.

Main success = every invariant passes on every evaluated condition. Reward gives partial credit,
but any essential (behaviour) failure caps it at ESSENTIAL_CAP, so destructive "fixes" (hiding or
deleting an element, changing text, breaking a toggle) can never score near 1.0.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

ESSENTIAL_CAP = 0.2
PARTIAL_SCALE = 0.8  # partial credit stays strictly below a full repair
OVERLAP_PX2 = 4


@dataclass(frozen=True)
class Result:
    invariant: str
    kind: str       # "layout" | "visibility" | "text" | "console"
    condition: str
    ok: bool
    detail: str = ""

    @property
    def essential(self) -> bool:
        return self.kind != "layout"


# ---- layout predicates on a snapshot ------------------------------------------------------------
def _inview(e: dict, vw: int) -> bool:
    return e["x"] >= -1 and e["x"] + e["w"] <= vw + 1


def _overlap(a: dict, b: dict) -> int:
    dx = min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"])
    dy = min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"])
    return max(dx, 0) * max(dy, 0)


def layout_candidates(snap: dict) -> dict[str, bool]:
    """Evaluate every candidate layout invariant on one snapshot. Missing/hidden elements are vacuous (True)."""
    vw, els = snap["vw"], snap["els"]
    out = {"page:no_hscroll": snap["scrollWidth"] <= vw + 1}
    for eid, e in els.items():
        vis = e["visible"]
        out[f"inview:{eid}"] = (not vis) or _inview(e, vw)
        out[f"unclipped:{eid}"] = (not vis) or (not e["clippedSelf"] and not e["clippedBy"])
        out[f"unoccluded:{eid}"] = (not vis) or not e["occludedBy"]
    groups: dict[str, list[str]] = {}
    for eid, e in els.items():
        if e.get("noovl"):
            groups.setdefault(e["noovl"], []).append(eid)
    for members in groups.values():
        for a, b in combinations(sorted(members), 2):
            ea, eb = els[a], els[b]
            ok = not (ea["visible"] and eb["visible"]) or _overlap(ea, eb) <= OVERLAP_PX2
            out[f"noovl:{a}|{b}"] = ok
    return out


def _layout_detail(inv: str, snap: dict) -> str:
    vw, els = snap["vw"], snap["els"]
    kind, _, ref = inv.partition(":")
    if kind == "page":
        return f"page is {snap['scrollWidth']}px wide at a {vw}px viewport"
    if kind == "noovl":
        a, b = ref.split("|")
        return f"{a} overlaps {b}"
    e = els.get(ref)
    if e is None:
        return f"{ref} missing"
    if kind == "inview":
        return f"{ref} spans x={e['x']}..{e['x'] + e['w']} outside the {vw}px viewport"
    if kind == "unclipped":
        return f"{ref} is clipped" + (f" by {e['clippedBy']}" if e["clippedBy"] else "")
    if kind == "unoccluded":
        return f"{ref} is covered by {e['occludedBy']}"
    return inv


# ---- contract -------------------------------------------------------------------------------------
def build_contract(original_snaps: dict[str, dict]) -> dict:
    """original_snaps: condition key -> snapshot of the ORIGINAL page. Returns the contract."""
    expected = {}
    layout_ok: dict[str, bool] = {}
    console_clean = True
    for key, snap in original_snaps.items():
        expected[key] = {"vis": {i: e["visible"] for i, e in snap["els"].items()},
                         "text": {i: e["text"] for i, e in snap["els"].items()}}
        for inv, ok in layout_candidates(snap).items():
            layout_ok[inv] = layout_ok.get(inv, True) and ok
        console_clean = console_clean and not snap.get("errors") and not snap.get("crash")
    return {"expected": expected,
            "layout": sorted(i for i, ok in layout_ok.items() if ok),
            "console_clean": console_clean}


def evaluate(snap: dict, contract: dict) -> list[Result]:
    key = snap["condition"]
    exp = contract["expected"][key]
    els = snap.get("els", {})
    res: list[Result] = []
    for eid, want in exp["vis"].items():
        got = els[eid]["visible"] if eid in els else None
        res.append(Result(f"vis:{eid}", "visibility", key, got == want,
                          "" if got == want else f"{eid} should be {'visible' if want else 'hidden'}"
                          + (" but is missing" if got is None else f" but is {'visible' if got else 'hidden'}")))
    for eid, want in exp["text"].items():
        got = els[eid]["text"] if eid in els else None
        res.append(Result(f"text:{eid}", "text", key, got == want,
                          "" if got == want else f"{eid} text changed"))
    if contract.get("console_clean"):
        errs = list(snap.get("errors") or []) + ([snap["crash"]] if snap.get("crash") else [])
        res.append(Result("console:clean", "console", key, not errs, "; ".join(errs)[:200]))
    cands = layout_candidates(snap) if els else {}
    for inv in contract["layout"]:
        ref = inv.partition(":")[2]
        refs = ref.split("|") if inv.startswith("noovl:") else ([ref] if not inv.startswith("page:") else [])
        if any(r not in els for r in refs):
            res.append(Result(inv, "layout", key, False, f"{','.join(refs)} missing"))
            continue
        # layout invariants only bind where the ORIGINAL shows the element(s)
        if refs and not all(exp["vis"].get(r, False) for r in refs):
            continue
        ok = cands.get(inv, False)
        res.append(Result(inv, "layout", key, ok, "" if ok else _layout_detail(inv, snap)))
    return res


def score(results: list[Result]) -> dict:
    if not results:
        return {"success": False, "reward": 0.0, "pass_frac": 0.0, "essential_fail": True}
    passed = sum(r.ok for r in results)
    frac = passed / len(results)
    essential_fail = any(r.essential and not r.ok for r in results)
    success = passed == len(results)
    reward = 1.0 if success else PARTIAL_SCALE * frac
    if essential_fail:
        reward = min(reward, ESSENTIAL_CAP)
    return {"success": success, "reward": reward, "pass_frac": frac, "essential_fail": essential_fail}


def split_fix_preservation(results: list[Result], targets: set[str]) -> dict:
    """targets = invariants the injected bug broke (the requested fix). Everything else is preservation."""
    fix = [r for r in results if r.invariant in targets]
    pres = [r for r in results if r.invariant not in targets]
    return {"fix_pass": bool(fix) and all(r.ok for r in fix),
            "preservation_pass": all(r.ok for r in pres),
            "preservation_by_kind": {k: all(r.ok for r in pres if r.kind == k)
                                     for k in ("visibility", "text", "console", "layout")}}
