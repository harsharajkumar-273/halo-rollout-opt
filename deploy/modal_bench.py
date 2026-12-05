"""Run the rollout-waste benchmark on Modal: Halo 1.3.0's vLLM server (Gemma 4 recipe flags) + the PixelFix
environment in ONE container, 1x H200. Same merged image as PixelFix's training deploy (Halo trainer image +
Halo's vLLM server packages in their own venv + Chromium), so the engine is the one Halo trains against.

    modal run deploy/modal_bench.py::check                 # CPU only: image, offline weights, cap support, mock dry run
    modal run deploy/modal_bench.py::bench                 # 1x H200: all default arms, 2 rounds of 32 episodes
    modal run deploy/modal_bench.py::bench --arms baseline,cap1536 --rounds 1

Results land in results/<label>/ locally (summary.json + episodes.jsonl) and in the Modal volume
rollout-opt-results. Gemma 4 weights are read from the existing HF-cache volume, mounted read-only, offline.
"""

import json
import os
import subprocess
import time

import modal

TRAINER = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
MODEL = "google/gemma-4-26B-A4B-it"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

image = (modal.Image.from_dockerfile(os.path.join(HERE, "halo_combined.Dockerfile"))
         .env({"HALO_IN_CONTAINER": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
         .add_local_dir(os.path.join(ROOT, "pixelfix"), "/opt/bench/pixelfix", ignore=["__pycache__"])
         .add_local_dir(os.path.join(ROOT, "bench"), "/opt/bench/bench", ignore=["__pycache__"])
         .add_local_dir(os.path.join(ROOT, "tests"), "/opt/bench/tests", ignore=["__pycache__"])
         .add_local_dir(os.path.join(ROOT, "data"), "/opt/bench/data"))
hf_cache = modal.Volume.from_name("pixelfix-hf-cache").read_only()
results = modal.Volume.from_name("rollout-opt-results", create_if_missing=True)
app = modal.App("rollout-opt-bench", image=image)
VOLS = {"/root/.cache/huggingface": hf_cache, "/results": results}

VLLM_PY = "/opt/vllm_venv/bin/python"
# As PixelFix's training server (deploy/modal_halo.py there), minus the NCCL weight-sync settings an
# inference-only server does not use.
VLLM_ENV = {"PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat", "VLLM_USE_V2_MODEL_RUNNER": "1",
            "VLLM_ENABLE_CUDA_COMPATIBILITY": "0", "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0"}
# Halo's Gemma 4 recipe flags (no tool-call parser: PixelFix reads actions from the turn text), same
# context window and template as the PixelFix training server.
SERVE_ARGS = ["--host", "127.0.0.1", "--port", "8000", "--served-model-name", "pixelfix", "--moe-backend", "triton",
              "--reasoning-parser", "gemma4",
              "--chat-template", "/workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
              "--dtype", "auto", "--enable-prefix-caching", "--max-model-len", "32768", "--gpu-memory-utilization", "0.9"]
DEFAULT_ARMS = "baseline,effort_low,cap1536,low_cap1536,think_off"


def _sh(cmd, n=6000, **kw):
    r = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, **kw)
    return (r.stdout + r.stderr)[-n:]


def _start_vllm(log_path):
    log = open(log_path, "w")
    cmd = [VLLM_PY, "-P", "-c", "import sys; from vllm.entrypoints.cli.main import main; sys.argv[0]='vllm'; main()",
           "serve", MODEL, *SERVE_ARGS]
    proc = subprocess.Popen(cmd, cwd="/tmp", env={**os.environ, **VLLM_ENV, "CUDA_VISIBLE_DEVICES": "0"},
                            stdout=log, stderr=subprocess.STDOUT)
    import urllib.request
    t0 = time.time()
    while time.time() - t0 < 1500:
        if proc.poll() is not None:
            raise RuntimeError("vLLM exited:\n" + open(log_path).read()[-6000:])
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)
            print(f"vLLM ready after {time.time() - t0:.0f}s", flush=True)
            return proc
        except Exception:
            time.sleep(10)
    proc.terminate()
    raise TimeoutError("vLLM not healthy in 25 min:\n" + open(log_path).read()[-4000:])


@app.function(cpu=8, memory=32768, timeout=1800, volumes=VOLS)
def check():
    """No GPU: everything the GPU run depends on, so a broken launch costs CPU minutes, not H200 minutes."""
    out = {}
    out["weights_offline"] = _sh(["python", "-c", "from huggingface_hub import snapshot_download as s; "
                                  f"p=s('{MODEL}', local_files_only=True); import os; print(p, sorted(os.listdir(p))[:40])"])
    out["vllm_import"] = _sh([VLLM_PY, "-c", "import vllm; print(vllm.__version__)"], env={**os.environ, **VLLM_ENV})
    # Does this vLLM build take thinking_token_budget on a chat request, and with what server config?
    out["thinking_budget_support"] = _sh(
        "grep -rn 'thinking_token_budget' /opt/vllm_site/vllm/entrypoints/openai/ /opt/vllm_site/vllm/sampling_params.py "
        "/opt/vllm_patches 2>/dev/null | head -30; echo ---; "
        "grep -rln 'thinking_token_budget' /opt/vllm_site/vllm 2>/dev/null | head -30; echo ---; "
        "grep -rn 'reasoning_config\\|ReasoningConfig' /opt/vllm_site/vllm/config/*.py 2>/dev/null | head -20", n=12000)
    out["reasoning_config_src"] = _sh("sed -n 1,140p /opt/vllm_site/vllm/config/reasoning.py; echo ----; "
                                      "grep -n -B3 -A12 'thinking_token_budget' /opt/vllm_site/vllm/v1/engine/input_processor.py | head -80; "
                                      "echo ----; grep -rn 'reasoning_config' /opt/vllm_site/vllm/engine/arg_utils.py | head", n=20000)
    out["serve_flags"] = _sh([VLLM_PY, "-P", "-c", "import sys; from vllm.entrypoints.cli.main import main; "
                              "sys.argv=['vllm','serve','--help=all']; main()"], n=400000, cwd="/tmp",
                             env={**os.environ, **VLLM_ENV})
    flags = out.pop("serve_flags")
    out["serve_flags_found"] = {f: (f in flags) for f in ["--reasoning-parser", "--reasoning-config", "--moe-backend",
                                                          "--chat-template", "--enable-prefix-caching"]}
    out["serve_flags_head"] = flags[:1500]
    # Dress rehearsal of the harness inside the image: Chromium, grading, the request body, the summary.
    mock = subprocess.Popen(["python", "tests/mock_vllm.py", "--port", "8766"], cwd="/opt/bench")
    time.sleep(3)
    out["mock_bench"] = _sh(["python", "bench/rollout_bench.py", "--limit", "4", "--rounds", "1", "--arms", "baseline",
                             "cap1536", "--out", "/tmp/mock"], cwd="/opt/bench",
                            env={**os.environ, "EVAL_BASE_URL": "http://127.0.0.1:8766/v1", "EVAL_MODEL": "mock"}, n=1500)
    mock.terminate()
    for k, v in out.items():
        print(f"== {k}\n{v}", flush=True)
    return out


@app.function(gpu="H200:1", cpu=16, memory=98304, timeout=2 * 3600, volumes=VOLS)
def run_bench(arms: str, rounds: int, label: str, limit: int = 0):
    out = f"/results/{label}"
    os.makedirs(out, exist_ok=True)
    server = _start_vllm(f"{out}/vllm.log")
    try:
        cmd = ["python", "bench/rollout_bench.py", "--arms", *arms.split(","), "--rounds", str(rounds), "--out", out]
        if limit:
            cmd += ["--limit", str(limit)]
        with open(f"{out}/bench.log", "w") as log:
            code = subprocess.run(cmd, cwd="/opt/bench", stdout=log, stderr=subprocess.STDOUT,
                                  env={**os.environ, "EVAL_BASE_URL": "http://127.0.0.1:8000/v1",
                                       "EVAL_MODEL": "pixelfix"}).returncode
        print(f"bench exit {code}\n" + open(f"{out}/bench.log").read()[-3000:], flush=True)
    finally:
        server.terminate()
        results.commit()
    files = {}
    for f in ("summary.json", "episodes.jsonl", "bench.log", "vllm.log"):
        p = f"{out}/{f}"
        if os.path.exists(p):
            files[f] = open(p).read() if f != "vllm.log" else open(p).read()[-200000:]
    return files


@app.local_entrypoint()
def bench(arms: str = DEFAULT_ARMS, rounds: int = 2, limit: int = 0, label: str = ""):
    label = label or time.strftime("bench-%m%d-%H%M%S")
    files = run_bench.remote(arms, rounds, label, limit)
    dest = os.path.join(ROOT, "results", label)
    os.makedirs(dest, exist_ok=True)
    for name, text in files.items():
        with open(os.path.join(dest, name), "w") as f:
            f.write(text)
    if "summary.json" in files:
        s = json.loads(files["summary.json"])
        for name, a in s["arms"].items():
            print(f"{name:14s} wasted={a['wasted_turn_rate']:.2f} tok/useful={a['completion_tokens_per_useful_action']:.0f} "
                  f"heldout={a['heldout_success']:.2f} round={a['round_wall_s_median']:.0f}s "
                  f"ep/GPU-h={a['episodes_per_gpu_hour']:.0f}")
    print("results in", dest)
