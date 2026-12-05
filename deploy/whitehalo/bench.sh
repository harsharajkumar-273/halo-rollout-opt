#!/usr/bin/env bash
# The rollout-waste benchmark on ONE Hopper/Blackwell GPU, with Halo 1.3.0's published images:
#   container 1: Halo's vLLM 0.32 server (Gemma 4 recipe flags, the training chat template) on GPU 0
#   container 2: the benchmark harness (bench/rollout_bench.py) in Halo's public trainer image; it installs
#                Playwright + Chromium at startup (pixelfix/browser_setup.py, ~2-3 min), then renders and grades
#                episodes and talks to the server over the host network. Nothing is rebuilt.
#
#   HF_TOKEN=... deploy/whitehalo/bench.sh                                   # all five arms, ~65 min on an H200
#   HF_TOKEN=... deploy/whitehalo/bench.sh --arms baseline cap1536 --rounds 1
#   DRY_RUN=1 HF_TOKEN=x deploy/whitehalo/bench.sh                           # print the commands only
#
# Any bench/rollout_bench.py option passes through. Results: results/whitehalo-<time>/ (summary.json,
# episodes.jsonl); tables with: python bench/report.py results/whitehalo-<time>
source "$(dirname "$0")/common.sh"
: "${HF_TOKEN:?set HF_TOKEN (read access to $MODEL)}"
OUT=results/whitehalo-$(date +%m%d-%H%M%S)
VLLM_NAME=rollout-opt-vllm-$$

run docker run -d --rm --name "$VLLM_NAME" --gpus '"device=0"' --ipc=host --network host --shm-size 32g \
  "${VLLM_ENV[@]}" "${VLLM_MOUNTS[@]}" -w /tmp --entrypoint vllm "$VLLM_IMAGE" \
  "${VLLM_SERVE[@]}" --gpu-memory-utilization 0.9 --served-model-name pixelfix
[ "$DRY_RUN" = 1 ] || trap 'docker stop "$VLLM_NAME" >/dev/null 2>&1 || true' EXIT
wait_healthy "$VLLM_NAME"
run docker run --rm --network host --shm-size 16g -v "$ROOT:/opt/bench" -w /opt/bench \
  -e EVAL_BASE_URL=http://127.0.0.1:8000/v1 -e EVAL_MODEL=pixelfix -e PIXELFIX_INSTALL_BROWSER=1 \
  --entrypoint python "$TRAINER_IMAGE" bench/rollout_bench.py --out "$OUT" "$@"
echo "results: $ROOT/$OUT   (python bench/report.py $OUT)"
