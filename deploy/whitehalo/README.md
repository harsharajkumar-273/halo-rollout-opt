# Rerunning with whitehalo 1.3.0

This is the judges' rerun recipe. It runs on Halo's **public** 1.3.0 images (`halo:hopper-1.3.0` and `halo:vllm-0.32.0-1.3.0`), with nothing rebuilt and Halo unmodified. The PixelFix environment needs a browser, which is installed when the job starts: with `PIXELFIX_INSTALL_BROWSER=1`, `pixelfix/browser_setup.py` installs Playwright 1.65.0 and Chromium, which takes about 2–3 minutes. For training this runs before Ray starts, under a file lock. Our own runs used Modal (`deploy/modal_bench.py`, `deploy/modal_train.py`) with the same images, flags, chat template and configs. This recipe runs the same steps as plain Docker containers on one host, with `whitehalo launch` for training. It is adapted from the PixelFix project's whitehalo recipe.

## Needs

- x86_64 Linux with Docker and the NVIDIA container toolkit.
- Hopper or Blackwell GPUs: 1 for the benchmark, 2 for each training run.
- About 200 GB of scratch disk, set with `HALO_SCRATCH` (default `~/halo-scratch`).
- An `HF_TOKEN` with read access to `google/gemma-4-26B-A4B-it`. For training it also needs read access to the PixelFix dataset repo (`PIXELFIX_DATA_REPO`, default `hrajkum/pixelfix-data`), which holds the 137 MB training mix that is not in git.

```bash
pip install whitehalo==1.3.0
```

```bash
whitehalo doctor
```

```bash
whitehalo setup --with-vllm
```

## Rollout benchmark (1 GPU, about 65 minutes on an H200)

This produces the five-arm table in the main README: wasted turns, tokens per useful action, truncation, success and round time.

```bash
HF_TOKEN=... deploy/whitehalo/bench.sh
```

For a quicker run, pick arms and rounds. Every `bench/rollout_bench.py` option passes through:

```bash
HF_TOKEN=... deploy/whitehalo/bench.sh --arms baseline cap1536 --rounds 1
```

Results go to `results/whitehalo-<time>/`. To get the tables:

```bash
python bench/report.py results/whitehalo-<time>
```

Container 1 is Halo's vLLM 0.32 server on GPU 0, using the Gemma 4 recipe flags, `--reasoning-parser gemma4` and the training template in `deploy/templates/`, which is an unmodified copy of Halo's `gemma4-reasoning-effort.jinja`. Container 2 runs the harness in the public `halo:hopper-1.3.0` image, installs the browser at startup, then renders and grades episodes.

## Matched training comparison (2 GPUs per run)

Run the two arms one after the other on the same host:

```bash
HF_TOKEN=... deploy/whitehalo/train.sh configs/train_baseline.yaml
```

```bash
HF_TOKEN=... deploy/whitehalo/train.sh configs/train_low_cap1536.yaml
```

Each run does 10 GRPO steps. On 2× H200, ours took about 105 min (baseline) and 70 min (low_cap1536). GPU 1 runs Halo's vLLM rollout server with NCCL weight sync over loopback. GPU 0 runs the trainer through `whitehalo launch`, as a custom method (`train/train_pixelfix.py`) that registers the PixelFix environment and then calls Halo's own environmental GRPO entrypoint. Each run's per-step metrics go to `results/train-<run>/train.log`. To compare the two runs:

```bash
python bench/compare_training.py results/train-<baseline run> results/train-<low_cap1536 run>
```

## Setup time

After `whitehalo setup --with-vllm`, which pulls the two public images, there is no build step. The first run downloads the Gemma 4 weights (about 50 GB) into `HALO_SCRATCH/hf`. The browser install runs inside each job. The training scripts also fetch the 137 MB training mix if it is missing.

## Check without a GPU

`DRY_RUN=1` prints every command and runs nothing. For training it also prints whitehalo's own `--dry-run` container plan, with `--skip-preflight --arch hopper`. This works on a machine without Docker.

```bash
DRY_RUN=1 HF_TOKEN=x deploy/whitehalo/bench.sh
```

```bash
DRY_RUN=1 HF_TOKEN=x deploy/whitehalo/train.sh configs/train_low_cap1536.yaml
```

Both dry runs pass with whitehalo 1.3.0. The training plan mounts this checkout at `/opt/bench`, mounts the method script at `/workspace/scripts/training/rollout_opt_grpo/environmental.py`, and has whitehalo rewrite `--output_dir` to `checkpoints/<run>` on the host.

## Not yet verified on a whitehalo host

None of these scripts has run on real GPUs through whitehalo; only the dry runs have. Two settings are inferred from our Modal runs and are the likeliest to need a fix:

- **The rollout server's `VLLM_NCCL_SO_PATH`** (`/usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib/libnccl.so.2`). If NCCL versions differ between trainer and server, the weight-sync handshake hangs without an error.
- **The custom-method mount point** `scripts/training/rollout_opt_grpo/environmental.py`.

The benchmark (`bench.sh`) does not use weight sync, so neither setting affects it.
