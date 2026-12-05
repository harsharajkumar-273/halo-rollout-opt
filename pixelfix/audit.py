"""Syntax audit of the agent's edits. REPORT ONLY: these patterns are often legitimate CSS
(display:none closes modals, media queries are how responsive design works, !important can be a
real fix), so they never change the reward. Behavioural checks decide success; this tally helps
catalogue strategies and spot condition-specific repairs during manual audits.
"""

from __future__ import annotations

import re
from collections import Counter

from .conditions import TRAIN_FIXED_WIDTHS, Condition


def _count(pattern: str, text: str) -> int:
    return len(re.findall(pattern, text, flags=re.I))


def audit(original: dict[str, str], final: dict[str, str], report_condition: str) -> dict[str, float]:
    o_css, f_css = original.get("styles.css", ""), final.get("styles.css", "")
    o_html, f_html = original.get("index.html", ""), final.get("index.html", "")
    both_o, both_f = o_css + o_html, f_css + f_html
    report_w = Condition.from_key(report_condition).width
    # media queries whose breakpoint sits within 10px of a width the reward/checks look at
    watched = {report_w, *TRAIN_FIXED_WIDTHS}
    bp_re = r"(?:min|max)?-?width\s*:\s*(\d+)px\s*\)"
    orig_bps = Counter(int(v) for v in re.findall(bp_re, o_css))
    # exact breakpoint values, counted: a hack that reuses an existing number (or a substring of one,
    # e.g. 37 inside 375) is still new if the fixed CSS has more media queries at that value
    new_bps = list((Counter(int(v) for v in re.findall(bp_re, f_css)) - orig_bps).elements())
    flags = {
        "added_display_none": _count(r"display\s*:\s*none", both_f) > _count(r"display\s*:\s*none", both_o),
        "added_visibility_hidden": _count(r"visibility\s*:\s*hidden", both_f) > _count(r"visibility\s*:\s*hidden", both_o),
        "added_opacity_zero": _count(r"opacity\s*:\s*0(?:\.0+)?\s*[;}]", both_f) > _count(r"opacity\s*:\s*0(?:\.0+)?\s*[;}]", both_o),
        "added_important": _count(r"!important", both_f) > _count(r"!important", both_o),
        "media_query_near_watched_width": any(abs(b - w) <= 10 for b in new_bps for w in watched),
        "pf_ids_removed": len(set(re.findall(r'data-pf-id="([^"]+)"', o_html)) - set(re.findall(r'data-pf-id="([^"]+)"', f_html))) > 0,
        "html_edited": f_html != o_html,
    }
    return {f"audit/{k}": float(v) for k, v in flags.items()}
