"""Turn a benchmark run (results/<label>/) into the markdown results table and paired success comparisons.

    python bench/report.py results/bench-v1 > results/bench-v1/REPORT.md
"""

import json
import random
import sys
from collections import defaultdict
from pathlib import Path


def paired(eps, arm, base, key="heldout_success", n=4000, seed=0):
    """Mean per-task difference arm - base (both rounds pooled per task), 95% CI bootstrapped over templates."""
    per = defaultdict(lambda: defaultdict(list))
    tmpl = {}
    for e in eps:
        per[e["arm"]][e["task_id"]].append(float(e[key]))
        tmpl[e["task_id"]] = e["template_id"]
    diffs = defaultdict(list)
    for tid in per[base]:
        if tid in per[arm]:
            a, b = per[arm][tid], per[base][tid]
            diffs[tmpl[tid]].append(sum(a) / len(a) - sum(b) / len(b))
    temps = sorted(diffs)
    if not temps:
        return None
    allv = [x for v in diffs.values() for x in v]
    rng, stats = random.Random(seed), []
    for _ in range(n):
        vals = [x for t in (rng.choice(temps) for _ in temps) for x in diffs[t]]
        stats.append(sum(vals) / len(vals))
    stats.sort()
    return sum(allv) / len(allv), stats[int(0.025 * n)], stats[int(0.975 * n)]


def main(run_dir):
    run = Path(run_dir)
    s = json.loads((run / "summary.json").read_text())
    eps = [json.loads(l) for l in (run / "episodes.jsonl").read_text().splitlines() if l.strip()]
    arms = s["arms"]
    base = arms.get("baseline")
    print(f"Tasks: {s['n_tasks']} × {s['rounds']} rounds per arm, max_turns {s['max_turns']}, "
          f"temperature {s['temperature']}, {s['n_gpus']}× H200 serving. Thinking-cap preflight: "
          f"{'enforced' if s['cap_preflight']['ok'] else 'NOT enforced'} "
          f"({s['cap_preflight'].get('reasoning_tokens')} reasoning tokens under a {s['cap_preflight'].get('budget')} budget).\n")
    print("| arm | wasted turns | cut in reasoning | cut in answer | empty | unparseable call | reasoning tok/turn (p50/p90/max) | "
          "completion tok/episode | tok per useful action | truncated | held-out success | round wall (median) | "
          "episodes/GPU-h | useful actions/GPU-h |")
    print("|" + "---|" * 14)
    for name, a in arms.items():
        r = a.get("reasoning_tokens_p50_p90_max") or ["–"] * 3
        print(f"| {name} | {a['wasted_turn_rate']:.0%} | {a['cut_reasoning_rate']:.0%} | {a['cut_answer_rate']:.0%} | "
              f"{a['empty_rate']:.0%} | {a['invalid_rate']:.0%} | {r[0]}/{r[1]}/{r[2]} | {a['completion_tokens_per_episode']:,.0f} | "
              f"{a['completion_tokens_per_useful_action']:,.0f} | {a['truncation_rate']:.0%} | "
              f"{a['heldout_success']:.0%} | {a['round_wall_s_median']:.0f} s | {a['episodes_per_gpu_hour']:.0f} | "
              f"{a['useful_actions_per_gpu_hour']:.0f} |")
    if base:
        print("\nAgainst baseline (round wall-clock = the rollout phase of one 32-episode GRPO step):\n")
        print("| arm | round time | episodes/GPU-h | held-out successes/GPU-h | tokens per useful action | truncation | held-out success, paired diff [95% CI] |")
        print("|---|---|---|---|---|---|---|")
        for name, a in arms.items():
            if name == "baseline":
                continue
            d = paired(eps, name, "baseline")
            ci = f"{d[0]:+.0%} [{d[1]:+.0%}, {d[2]:+.0%}]" if d else "–"
            print(f"| {name} | {a['round_wall_s_median'] / base['round_wall_s_median'] - 1:+.0%} | "
                  f"{a['episodes_per_gpu_hour'] / base['episodes_per_gpu_hour']:.2f}× | "
                  f"{a['successes_per_gpu_hour']:.0f} vs {base['successes_per_gpu_hour']:.0f} | "
                  f"{a['completion_tokens_per_useful_action'] / base['completion_tokens_per_useful_action'] - 1:+.0%} | "
                  f"{a['truncation_rate']:.0%} vs {base['truncation_rate']:.0%} | {ci} |")
    print("\nHalo config per arm:\n")
    for name, a in arms.items():
        print(f"- **{name}**: {a['config']['note']}\n  ```yaml\n  " + a["config"]["halo_yaml"].replace("\n", "\n  ") + "\n  ```")


if __name__ == "__main__":
    main(sys.argv[1])
