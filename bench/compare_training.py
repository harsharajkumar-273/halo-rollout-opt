"""Per-step comparison of the matched GRPO runs from Halo's train.log metric dicts.

    python bench/compare_training.py results/train-train_baseline results/train-train_low_cap1536
"""

import ast
import statistics
import sys
from pathlib import Path

KEYS = [("step_time", "step time (s)", "{:.0f}"), ("episode/truncation_rate", "truncated", "{:.0%}"),
        ("episode/submitted", "submitted", "{:.0%}"), ("train/reward", "reward", "{:.3f}"),
        ("train/success", "train success", "{:.0%}"), ("episode/generation_tokens", "gen tokens / episode", "{:,.0f}"),
        ("episode/generation_tokens_max", "gen tokens max", "{:,.0f}"), ("episode/turns", "turns / episode", "{:.1f}"),
        ("episode/thinking_cap_turns", "capped turns / episode", "{:.2f}"), ("entropy", "entropy", "{:.3f}")]


def steps(run: Path) -> list[dict]:
    out = []
    for line in (run / "train.log").read_text(errors="replace").splitlines():
        i = line.find("{'")
        if i < 0 or "'step_time'" not in line:
            continue
        try:
            d = ast.literal_eval(line[i:line.rindex("}") + 1])
        except (ValueError, SyntaxError):
            continue
        out.append({k: float(v) for k, v in d.items() if _num(v)})
    return out


def _num(v):
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


def main(dirs):
    runs = {Path(d).name.removeprefix("train-train_"): steps(Path(d)) for d in dirs}
    n = min(len(s) for s in runs.values())
    print(f"Matched steps compared: {n} (" + ", ".join(f"{k}: {len(v)} logged" for k, v in runs.items()) + ")\n")
    print("| metric | " + " | ".join(runs) + " |")
    print("|---|" + "---|" * len(runs))
    for key, label, fmt in KEYS:
        cells = []
        for s in runs.values():
            vals = [x[key] for x in s[:n] if key in x]
            cells.append(fmt.format(statistics.mean(vals)) if vals else "–")
        print(f"| {label} (mean over steps) | " + " | ".join(cells) + " |")
    tot = {k: sum(x["step_time"] for x in s[:n]) for k, s in runs.items()}
    print("\n| | " + " | ".join(runs) + " |\n|---|" + "---|" * len(runs))
    print(f"| wall-clock for {n} steps | " + " | ".join(f"{t / 60:.0f} min" for t in tot.values()) + " |")
    print(f"| episodes per GPU-hour (32/step, 2 GPUs) | " +
          " | ".join(f"{32 * n / (t / 3600) / 2:.0f}" for t in tot.values()) + " |")
    print("\nPer step (step time s / truncated / reward):\n")
    print("| step | " + " | ".join(runs) + " |\n|---|" + "---|" * len(runs))
    for i in range(max(len(s) for s in runs.values())):
        cells = [f"{s[i]['step_time']:.0f} / {s[i].get('episode/truncation_rate', 0):.0%} / {s[i].get('train/reward', 0):.3f}"
                 if i < len(s) else "–" for s in runs.values()]
        print(f"| {i + 1} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main(sys.argv[1:])
