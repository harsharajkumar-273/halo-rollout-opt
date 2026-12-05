"""CPU-only probe: read the Halo 1.3.0 source that controls rollout token budgets, reasoning and truncation.

    modal run deploy/probe_halo_src.py            # writes findings/halo_src/ locally
"""
import os
import subprocess

import modal

app = modal.App("rollout-opt-probe-src")
trainer = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0", add_python=None)

PAT = ("rollout_max_tokens|rollout_max_episode_tokens|rollout_reasoning_end_token|reasoning_effort|"
       "truncat|enable_thinking|thinking_budget|max_episode_tokens")


def sh(cmd, n=60000):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr)[-n:]


@app.function(image=trainer, cpu=2, memory=8192, timeout=1200)
def probe(extra_files: str = ""):
    out = {}
    out["templates_ls"] = sh("ls -la /workspace/jinja-templates/gemma4/")
    out["template_reasoning_effort"] = sh("cat /workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja")
    out["grep_hits"] = sh(f"grep -rnE '{PAT}' /workspace/halo --include=*.py | head -400")
    out["files_with_hits"] = sh(f"grep -rlE '{PAT}' /workspace/halo --include=*.py")
    out["docs_hits"] = sh(f"grep -rnE '{PAT}' /workspace/docs /workspace/*.md /workspace/examples 2>/dev/null | head -200")
    out["gemma4_recipes"] = sh("ls -R /workspace/examples | grep -i -B2 -A10 gemma | head -120")
    for f in extra_files.split(","):
        if f.strip():
            out["file:" + f.strip()] = sh(f"cat {f.strip()}", n=200000)
    return out


@app.local_entrypoint()
def main(extra_files: str = "", out_dir: str = "findings/halo_src"):
    os.makedirs(out_dir, exist_ok=True)
    res = probe.remote(extra_files)
    for k, v in res.items():
        name = k.replace("/", "_").replace(":", "_")
        with open(os.path.join(out_dir, name + ".txt"), "w") as f:
            f.write(v)
        print(f"{k}: {len(v)} chars")
