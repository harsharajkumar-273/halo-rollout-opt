"""Matched short GRPO runs: does the rollout fix change what training gets per GPU-hour, and what it learns?

Same one-container layout as PixelFix's training deploy (Halo trainer on GPU 0, Halo's vLLM rollout server on GPU 1,
weights pushed over NCCL), same recipe and seed; the two configs differ only in the rollout keys marked ROLLOUT-OPT.

    modal run deploy/modal_train.py::check                 # CPU only: both configs parse under Halo's own validation
    modal run deploy/modal_train.py::compare               # 2 x (2x H200): baseline and low_cap1536 in parallel

Logs come back to results/train-<config>/ (train.log, vllm.log tail); outputs go to the volume rollout-opt-checkpoints.
"""

import os
import subprocess
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL = "google/gemma-4-26B-A4B-it"

image = (modal.Image.from_dockerfile(os.path.join(HERE, "halo_combined.Dockerfile"))
         # The HF cache volume is mounted read-only (it is PixelFix's), so everything HF libraries WRITE goes to
         # local disk: the datasets cache (Halo's JSONL loader writes Arrow files and locks there) and modules.
         .env({"HALO_IN_CONTAINER": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
               "HF_DATASETS_CACHE": "/tmp/hf_datasets", "HF_MODULES_CACHE": "/tmp/hf_modules"})
         .add_local_file(os.path.join(ROOT, "data/train_mix_hard/halo_train.jsonl"),
                         "/opt/bench/data/train_mix_hard/halo_train.jsonl")
         .add_local_dir(os.path.join(ROOT, "pixelfix"), "/opt/bench/pixelfix", ignore=["__pycache__"])
         .add_local_dir(os.path.join(ROOT, "train"), "/opt/bench/train", ignore=["__pycache__"])
         .add_local_dir(os.path.join(ROOT, "configs"), "/opt/bench/configs"))
hf_cache = modal.Volume.from_name("pixelfix-hf-cache").read_only()
ckpts = modal.Volume.from_name("rollout-opt-checkpoints", create_if_missing=True)
app = modal.App("rollout-opt-train", image=image)
VOLS = {"/root/.cache/huggingface": hf_cache, "/workspace/checkpoints": ckpts}

# As PixelFix's deploy/modal_halo.py (verified there across smoke, pilot and the running training).
VLLM_PY = "/opt/vllm_venv/bin/python"
NCCL_ENV = {"NCCL_DEBUG": "WARN", "NCCL_IB_DISABLE": "1", "NCCL_NET": "Socket", "NCCL_P2P_LEVEL": "NVL",
            "NCCL_SOCKET_IFNAME": "lo"}
VLLM_ENV = {**NCCL_ENV, "VLLM_SERVER_DEV_MODE": "1", "VLLM_NCCL_SO_PATH": "/opt/vllm_site/nvidia/nccl/lib/libnccl.so.2",
            "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat", "VLLM_USE_V2_MODEL_RUNNER": "1",
            "VLLM_ENABLE_CUDA_COMPATIBILITY": "0", "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0"}
VLLM_ARGS = ["--host", "127.0.0.1", "--port", "8000", "--moe-backend", "triton", "--reasoning-parser", "gemma4",
             "--chat-template", "/workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
             "--weight-transfer-config", '{"backend": "nccl"}', "--return-tokens-as-token-ids",
             "--logprobs-mode", "processed_logprobs", "--dtype", "auto", "--enable-prefix-caching",
             "--max-model-len", "32768", "--gpu-memory-utilization", "0.88"]
TRAIN_ENV = {**NCCL_ENV, "CUDA_VISIBLE_DEVICES": "0", "DIST_NCCL_TIMEOUT_MINUTES": "60",
             "PYTHONPATH": "/opt/bench:/workspace"}
CONFIGS = ["configs/train_baseline.yaml", "configs/train_low_cap1536.yaml"]


def _start_vllm(log_path):
    log = open(log_path, "w")
    cmd = [VLLM_PY, "-P", "-c", "import sys; from vllm.entrypoints.cli.main import main; sys.argv[0]='vllm'; main()",
           "serve", MODEL, *VLLM_ARGS]
    proc = subprocess.Popen(cmd, cwd="/tmp", env={**os.environ, **VLLM_ENV, "CUDA_VISIBLE_DEVICES": "1"},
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
    raise TimeoutError("vLLM not healthy in 25 min")


@app.function(cpu=8, memory=32768, timeout=1800, volumes=VOLS)
def check():
    """No GPU: each config through Halo's own argument parsing and validation, and the env registers."""
    out = {}
    for cfg in CONFIGS:
        code = ("import sys; sys.argv=['x', '/opt/bench/" + cfg + "', '--bf16=false', '--use_cpu=true']; import pixelfix.halo_env as h; "
                "print('pixelfix registered', h._HALO_AVAILABLE); import scripts.training.grpo.environmental as m; "
                "a, env, rc, g, mc, d = m.parse_script_args(m.EnvironmentalGRPOScriptArguments, m.EnvironmentConfig, "
                "m.AsyncRolloutConfig, m.GRPOConfig, m.ModelArguments, m.ParallelismArguments); "
                "print('PARSED OK', 'max_tokens', rc.rollout_max_tokens, 'answer', rc.rollout_max_answer_tokens, "
                "'env_kwargs', env.environment_kwargs, 'max_steps', g.max_steps); "
                "from pixelfix.halo_env import PixelFixEnvironment as P; e = P(**env.environment_kwargs, max_turns=env.max_turns) "
                "if 'max_turns' in P.__init__.__code__.co_varnames else P(**env.environment_kwargs); "
                "print('ENV OK reasoning_effort', getattr(e, 'reasoning_effort', None))")
        r = subprocess.run(["python", "-c", code], cwd="/workspace", capture_output=True, text=True,
                           env={**os.environ, "PYTHONPATH": "/opt/bench:/workspace"})
        out[cfg] = (r.stdout + r.stderr)[-3000:]
    # What the trainer reads before its first step, against the read-only HF volume: the dataset, tokenizer, config.
    code = ("import datasets; d = datasets.load_dataset('json', data_files='/opt/bench/data/train_mix_hard/halo_train.jsonl', "
            "split='train'); print('DATASET OK', len(d)); from transformers import AutoTokenizer, AutoConfig; "
            f"t = AutoTokenizer.from_pretrained('{MODEL}'); c = AutoConfig.from_pretrained('{MODEL}'); "
            "print('TOKENIZER+CONFIG OK', type(t).__name__, c.model_type)")
    r = subprocess.run(["python", "-c", code], cwd="/workspace", capture_output=True, text=True)
    out["ro_volume_reads"] = (r.stdout + r.stderr)[-2500:]
    for k, v in out.items():
        print(f"== {k}\n{v}", flush=True)
    return out


@app.function(gpu="H200:2", cpu=16, memory=131072, timeout=int(2.25 * 3600), volumes=VOLS)
def train(config: str, max_minutes: int = 110):
    name = os.path.splitext(os.path.basename(config))[0]
    out = f"/tmp/{name}"
    os.makedirs(out, exist_ok=True)
    t_start = time.time()
    server = _start_vllm(f"{out}/vllm.log")
    code = None
    try:
        with open(f"{out}/train.log", "w") as log:
            p = subprocess.Popen(["torchrun", "--nproc_per_node=1", "/opt/bench/train/train_pixelfix.py",
                                  f"/opt/bench/{config}", f"--output_dir=checkpoints/{name}-{time.strftime('%m%d-%H%M%S')}"],
                                 env={**os.environ, **TRAIN_ENV}, cwd="/workspace", stdout=log, stderr=subprocess.STDOUT)
            try:
                code = p.wait(timeout=max_minutes * 60)
            except subprocess.TimeoutExpired:
                p.terminate()
                code = "timeout"
    finally:
        server.terminate()
        ckpts.commit()
    print(f"{name}: trainer exit {code}, container {time.time() - t_start:.0f}s", flush=True)
    return {"name": name, "exit": str(code), "container_s": time.time() - t_start,
            "train.log": open(f"{out}/train.log").read(), "vllm.log": open(f"{out}/vllm.log").read()[-200000:]}


@app.local_entrypoint()
def compare(max_minutes: int = 110):
    calls = [train.spawn(c, max_minutes) for c in CONFIGS]
    for c in calls:
        r = c.get()
        dest = os.path.join(ROOT, "results", f"train-{r['name']}")
        os.makedirs(dest, exist_ok=True)
        for f in ("train.log", "vllm.log"):
            with open(os.path.join(dest, f), "w") as fh:
                fh.write(r[f])
        print(r["name"], "exit", r["exit"], f"container {r['container_s'] / 60:.0f} min", "->", dest)
