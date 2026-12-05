#!/usr/bin/env bash
# One arm of the matched GRPO comparison with whitehalo 1.3.0 on one node with 2 Hopper/Blackwell GPUs:
#   GPU 1: Halo's vLLM 0.32 rollout server (weight sync over NCCL, loopback)
#   GPU 0: Halo trainer via `whitehalo launch`, as a custom method that registers the "pixelfix" environment
#          and then runs Halo's own environmental GRPO entrypoint, unchanged.
# Both run on the public Halo 1.3.0 images; the trainer installs Playwright + Chromium at startup
# (pixelfix/browser_setup.py via train/train_pixelfix.py, about 2-3 min), so nothing is rebuilt.
# Adapted from PixelFix's deploy/whitehalo/train.sh.
#
#   HF_TOKEN=... deploy/whitehalo/train.sh configs/train_baseline.yaml       # 10 steps, ~105 min on 2x H200
#   HF_TOKEN=... deploy/whitehalo/train.sh configs/train_low_cap1536.yaml    # 10 steps, ~70 min
#   DRY_RUN=1 HF_TOKEN=x deploy/whitehalo/train.sh configs/train_low_cap1536.yaml
#
# Compare the two runs: python bench/compare_training.py results/train-<baseline run> results/train-<low_cap run>
source "$(dirname "$0")/common.sh"
CONFIG=${1:?usage: train.sh CONFIG [max_steps]}
STEPS=${2:-}
NAME=$(basename "$CONFIG" .yaml)-$(date +%m%d-%H%M%S)
VLLM_NAME=rollout-opt-vllm-$$
: "${HF_TOKEN:?set HF_TOKEN (read access to $MODEL)}"

# The training mix (PixelFix's train_mix_hard, 137 MB) is not in git; fetch it if missing.
DATA=data/train_mix_hard/halo_train.jsonl
DATA_REPO=${PIXELFIX_DATA_REPO:-hrajkum/pixelfix-data}
if [ ! -s "$ROOT/$DATA" ]; then
  run python3 -c "from huggingface_hub import hf_hub_download as d; d('$DATA_REPO', '$DATA', repo_type='dataset', local_dir='$ROOT')"
fi

# VLLM_SERVER_DEV_MODE=1 enables the endpoints Halo's weight sync calls; NCCL settings as Halo's
# docker-compose.vllm.yml for loopback. UNVERIFIED on a whitehalo host: VLLM_NCCL_SO_PATH below.
run docker run -d --rm --name "$VLLM_NAME" --gpus '"device=1"' --ipc=host --network host --shm-size 32g \
  "${VLLM_ENV[@]}" "${VLLM_MOUNTS[@]}" -w /tmp -e VLLM_SERVER_DEV_MODE=1 \
  -e VLLM_NCCL_SO_PATH=/usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib/libnccl.so.2 \
  -e NCCL_DEBUG=WARN -e NCCL_IB_DISABLE=1 -e NCCL_NET=Socket -e NCCL_P2P_LEVEL=NVL -e NCCL_SOCKET_IFNAME=lo \
  --entrypoint vllm "$VLLM_IMAGE" "${VLLM_SERVE[@]}" \
  --weight-transfer-config '{"backend": "nccl"}' --return-tokens-as-token-ids \
  --logprobs-mode processed_logprobs --gpu-memory-utilization 0.88
[ "$DRY_RUN" = 1 ] || trap 'docker stop "$VLLM_NAME" >/dev/null 2>&1 || true' EXIT
wait_healthy "$VLLM_NAME"
[ "$DRY_RUN" = 1 ] || run "$WHITEHALO" probe-server http://127.0.0.1:8000

EXTRA=(--output_dir="checkpoints/$NAME")
[ -n "$STEPS" ] && EXTRA+=(--max_steps="$STEPS")
WH_DRY=(); [ "$DRY_RUN" = 1 ] && WH_DRY=(--dry-run --skip-preflight --arch hopper)
# Method "rollout_opt_grpo/environmental" = train/train_pixelfix.py mounted where Halo looks for custom
# methods. UNVERIFIED on a whitehalo host: that mount point. The configs read their data from /opt/bench.
LOG_DIR="$ROOT/results/train-$NAME"; mkdir -p "$LOG_DIR"   # Halo prints per-step metrics to stdout
DRY_RUN=0 run "$WHITEHALO" launch rollout_opt_grpo/environmental "$ROOT/$CONFIG" -n 1 --gpus 0 "${WH_DRY[@]}" \
  --repo image --env-file none --scratch "$SCRATCH" --format text \
  --mount "$ROOT:/opt/bench:ro" \
  --mount "$ROOT/train/train_pixelfix.py:/workspace/scripts/training/rollout_opt_grpo/environmental.py:ro" \
  --env PYTHONPATH=/workspace:/opt/bench --env HF_TOKEN="$HF_TOKEN" --env DIST_NCCL_TIMEOUT_MINUTES=60 \
  --env PIXELFIX_INSTALL_BROWSER=1 \
  --env NCCL_DEBUG=WARN --env NCCL_IB_DISABLE=1 --env NCCL_NET=Socket --env NCCL_P2P_LEVEL=NVL \
  --env NCCL_SOCKET_IFNAME=lo \
  -- "${EXTRA[@]}" 2>&1 | tee "$LOG_DIR/train.log"
echo "checkpoints: $ROOT/checkpoints/$NAME   log: $LOG_DIR/train.log"
