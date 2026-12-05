# Shared settings for the whitehalo recipe. Sourced by bench.sh and train.sh; not run on its own.
# Adapted from PixelFix's deploy/whitehalo/common.sh (same images, flags and DRY_RUN behaviour).
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)          # this checkout
VLLM_IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
TRAINER_IMAGE=public.ecr.aws/whitecircle/halo:hopper-1.3.0  # public image; the browser installs at startup
MODEL=google/gemma-4-26B-A4B-it
SCRATCH=${HALO_SCRATCH:-$HOME/halo-scratch}                      # HF cache + temp; needs ~200 GB
WHITEHALO=${WHITEHALO:-whitehalo}
DRY_RUN=${DRY_RUN:-0}                                            # 1 = print every command, run nothing
mkdir -p "$SCRATCH/hf" "$ROOT/checkpoints" "$ROOT/results"

# Halo's Gemma 4 recipe flags for the rollout server, minus a tool-call parser: PixelFix reads the
# action from the turn text. --reasoning-parser gemma4 is what lets vLLM enforce thinking_token_budget.
VLLM_SERVE=(serve "$MODEL" --host 127.0.0.1 --port 8000 --moe-backend triton --reasoning-parser gemma4
  --chat-template /rollout-templates/gemma4-reasoning-effort.jinja --dtype auto --enable-prefix-caching
  --max-model-len 32768)
VLLM_ENV=(-e HF_TOKEN -e HF_HOME=/hf -e VLLM_USE_V2_MODEL_RUNNER=1 -e VLLM_ENABLE_CUDA_COMPATIBILITY=0
  -e VLLM_ENFORCE_STRICT_TOOL_CALLING=0 -e PYTHONPATH=/opt/vllm_patches:/opt/nccl_compat)
VLLM_MOUNTS=(-v "$SCRATCH/hf:/hf" -v "$ROOT/deploy/templates:/rollout-templates:ro")

run() {  # print, then run unless DRY_RUN=1
  printf '+'; printf ' %q' "$@"; echo
  [ "$DRY_RUN" = 1 ] || "$@"
}

wait_healthy() {  # $1 = container name; vLLM on 127.0.0.1:8000 (host network)
  [ "$DRY_RUN" = 1 ] && { echo "+ (wait for http://127.0.0.1:8000/health)"; return; }
  for _ in $(seq 240); do                                      # up to 40 min: first weight download
    curl -sf http://127.0.0.1:8000/health >/dev/null && { echo "vLLM ready"; return; }
    docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null | grep -q true || { docker logs --tail 80 "$1"; exit 1; }
    sleep 10
  done
  echo "vLLM did not become healthy in 40 min"; docker logs --tail 80 "$1"; exit 1
}
