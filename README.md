# Halo rollouts that think less and finish more: removing wasted reasoning in Gemma 4 env-GRPO

**Halo competition, optimization track (Gemma 4 26B-A4B): "make Halo faster and leaner".**
One config change gives 1.9× more episodes per GPU-hour in a fixed rollout benchmark (3× more successful ones) and **35% shorter GRPO steps in real training** (1.53× episodes per GPU-hour, truncation 32% → 8%), with no code change to Halo. It is engine-enforced, with the cap set in Halo's own config keys. Episode quality goes up, not down.

## The problem

Halo's Gemma 4 recipe serves the policy with `gemma4-reasoning-effort.jinja` and `--reasoning-parser gemma4`. In multi-turn environmental GRPO, the reasoning counts against the per-turn token budget `rollout_max_tokens`. In our PixelFix environment (browser-verified CSS layout repair, 4096 tokens per turn), the stock setup gave:

- **32% of all turns wasted.** 24% hit the cap while still thinking, so the reply is empty. 8% were cut mid-answer, usually a stylesheet half written.
- **59% of all generated tokens** went to those wasted turns. 89% of all tokens were reasoning.
- **50% of episodes truncated**, ending by the turn limit without a submission. Halo raised `truncation_alarm_rate` on every training step; steps took about 10 min on 2×H200.

### Why (read from the Halo 1.3.0 image; details in [findings/HALO_KNOBS.md](findings/HALO_KNOBS.md))

1. **Halo's template turns thinking on by default.** It sets `thinking = enable_thinking is not defined or enable_thinking is not false`; the hub template defaults it off. This likely explains why the same model on OpenRouter, which uses the hub template, wrote 5–10× fewer tokens per episode.
2. **Nothing caps reasoning inside a turn unless you ask.** With `rollout_max_answer_tokens` and `rollout_max_thinking_tokens` unset, "rollout_max_tokens alone bounds the turn". A long thought simply uses up the turn. Halo's own Gemma recipe does set a cap (30000 per turn, 8192 answer room), but nothing warns when a config with a small `rollout_max_tokens` lacks one.
3. **A wasted turn costs a whole turn, and the next one starts from zero.** Turn recovery nudges and retries cut or empty turns within `max_turns`. With `carry_reasoning` off, the retry does not see the thought that was cut, so it re-derives it and often gets cut again. The waste compounds within an episode. Cut and empty rows "train only under a negative advantage", and truncated episodes are "priced like a failure", so the waste also skews the training signal.

## What we did

We built a fixed, cheap, reproducible benchmark ([bench/rollout_bench.py](bench/rollout_bench.py)) and measured five rollout configurations. Each one is a set of existing Halo config values, so a winner goes straight into a training YAML.

- **Model and engine.** It runs the real model (`google/gemma-4-26B-A4B-it`) on Halo's own vLLM server image (`vllm-0.32.0-1.3.0`, the recipe's flags and template) on 1× H200.
- **Request format.** Requests are built the way Halo's `engine_wire.build_payload` builds them: sampler fields, `thinking_token_budget`, top-level `reasoning_effort`, and `chat_template_kwargs`.
- **Episode loop.** It follows Halo's turn recovery: a cut or empty turn uses a turn, gets the environment's nudge, and is retried within `max_turns=12`. No reasoning is carried between turns. The training runs later showed that Halo routes a cut turn in PixelFix's text-protocol environment to the environment, which answers that no valid tool call was found, rather than to Halo's nudge. Both cost a turn, and only the wording of the next user message differs.
- **Tasks.** A fixed set of 32 PixelFix tasks over 16 page templates. Every task runs twice per arm at the training temperature (1.0).
- **Timing.** Each round runs its 32 episodes concurrently, the same batch as one PixelFix GRPO step, so **a round's wall-clock is the rollout phase of one training step**. Its slowest episode gates it, just as in training.
- **Metrics.** Wasted-turn rate, tokens per useful action, reasoning tokens per turn, truncation, held-out success graded by the browser on held-out viewport conditions, and episodes, useful actions and successes per GPU-hour.
- **Startup check.** One tiny request with a thinking cap confirms the server enforces it. It did: 33 reasoning tokens under a budget of 32.

## Rollout benchmark results (`results/bench-v1`, one 1×H200 run, 66 min, about $5.50)

| arm | Halo config | wasted turns | tokens / useful action | truncated | held-out success | round (= one step's rollouts) | episodes / GPU-h | successes / GPU-h |
|---|---|---|---|---|---|---|---|---|
| **baseline** | `rollout_max_tokens: 4096` | 32% | 3,312 | 50% | 44% | 542 s | 213 | 93 |
| effort_low | + `environment_kwargs.reasoning_effort: low` | 23% | 2,510 | 22% | 72% | 508 s | 227 | 163 |
| cap1536 | + `rollout_max_answer_tokens: 2560` (cap 1536) | 8% | 1,709 | 20% | 69% | 350 s | 329 | 226 |
| **low_cap1536** | effort low + cap 1536 | **8%** | **1,565** | **11%** | **69%** | **281 s** | **410** | **282** |
| think_off | `rollout_thinking: false` | 0% (but 18% unparseable calls) | 465 | 33% | 58% | 144 s | 801 | 463 |

Against the baseline, with held-out success compared per task and its 95% CI bootstrapped over templates:

| arm | round time | episodes / GPU-h | tokens / useful action | held-out success diff |
|---|---|---|---|---|
| effort_low | −6% | 1.07× | −24% | +28 pts [+17, +39] |
| cap1536 | −35% | 1.55× | −48% | +25 pts [+6, +44] |
| **low_cap1536** | **−48%** | **1.93×** | **−53%** | **+25 pts [+8, +44]** |
| think_off | −73% | 3.77× | −86% | +14 pts [−5, +33] |

The full table, with the reasoning-length distribution and turn breakdown, is in [results/bench-v1/REPORT.md](results/bench-v1/REPORT.md). Per-episode records are in `results/bench-v1/episodes.jsonl`.

### Reading the results

- **The cap removes the empty-reply failure completely** (cut-in-reasoning 24% → 0%). vLLM forces `<channel|>` at the budget and the model answers in the room that is left. The cap is a hard engine guarantee: no capped turn reasoned past its budget beyond the forced close.
- **The effort line alone helps quality but not speed.** The prompt shortens the median thought (1643 → 1202 tokens), but the tail still hits 4096. Round time is set by the slowest episode, so it barely moves.
- **The two together are the best trade-off.** The prompt shortens typical thoughts, which cuts tokens; the cap removes the tail, which cuts wall-clock. Truncation falls from 50% to 11%, and successful episodes per GPU-hour go from 93 to 282 (3.0×).
- **Turning thinking off is fastest but changes the policy's behaviour.** 18% of turns become malformed tool calls, and success gains are not significant. It is the right choice only if the environment or format reward is built for a non-thinking policy. Our recommended default keeps thinking on, capped.
- **What is left.** About 8% of turns are still cut *in the answer*: a whole-stylesheet `write_file` that does not fit 2560 tokens. The next arm to test is `cap3072_t6144` (6144 per turn, cap 3072 + 3072 answer room), already defined in the harness.

### Recommended Halo config for Gemma 4 multi-turn tool environments

```yaml
rollout_max_tokens: 4096
rollout_max_answer_tokens: 2560          # vLLM thinking_token_budget = 1536; needs --reasoning-parser gemma4
rollout_reasoning_end_token: "<channel|>"
environment_kwargs:
  reasoning_effort: low
```

## In training: matched 10-step GRPO runs (2×H200 each)

Two runs on PixelFix's actual training path: Halo trainer on GPU 0, Halo's vLLM rollout server on GPU 1, LoRA weights pushed over NCCL. Both use PixelFix's recipe with the same data order, seed, reward and 32 episodes per step. The configs differ only in the two rollout keys ([configs/](configs/), launcher [deploy/modal_train.py](deploy/modal_train.py)). Full per-step table: [results/TRAINING_COMPARISON.md](results/TRAINING_COMPARISON.md).

| per step, mean over 10 steps | baseline | **low_cap1536** |
|---|---|---|
| step time | 584 s | **382 s (−35%)** |
| wall-clock for 10 steps | 97 min | **64 min** |
| episodes per GPU-hour | 99 | **151 (1.53×)** |
| `episode/truncation_rate` | 32% | **8%** |
| steps raising `truncation_alarm` | 6 of 10 | **1 of 10** |
| rollout reward (train conditions) | 0.673 | **0.904** |
| generated tokens per episode | 12,047 | **6,902 (−43%)** |
| longest episode (tokens, mean over steps) | 30,379 | **17,402** |
| policy entropy | 0.248 | 0.241 |

**Every step is better under the fix.** Both runs see the same task groups in the same order, and low_cap1536 is faster, less truncated and higher-reward on all ten steps. Entropy is unchanged, so the cap does not collapse exploration. The engine capped about 1.25 turns per episode (`episode/thinking_cap_turns`). Halo trains those forced `<channel|>` closes at ratio 0.

**Halo cannot see this waste in a text-protocol environment.** Halo's own waste counters (`episode/length_cutoff_turns`, `episode/empty_turns`) read **0 in every step of the baseline**, while 32% of its episodes truncated. PixelFix reads actions from the turn text, so a cut or empty turn reaches the environment as an ordinary turn with no valid tool call. It costs a turn but never enters Halo's turn-recovery accounting. The only symptom Halo surfaces is `truncation_rate`, and the alarm text points at `max_turns` and the token budgets without saying which one binds. The benchmark here breaks a turn down by `finish_reason` and reasoning length, so it shows the cause directly.

**What these 10 steps do not show:** whether the final policy is better. Ten steps is too short for learning to show, and we did not run a held-out evaluation of the two adapters, to save budget. The reward gap here comes from better rollouts, not yet from better weights. The obvious next measurement is the same comparison over the full 60-step schedule plus PixelFix's held-out evaluation.

## Reproduce

One command (needs Modal, Halo's public images, and Gemma 4 weights in a Modal volume):

```bash
modal run deploy/modal_bench.py::bench                       # all five arms, 2 rounds × 32 episodes, ~65 min on 1×H200
modal run deploy/modal_bench.py::bench --arms baseline,low_cap1536 --rounds 1
modal run deploy/modal_bench.py::check                       # CPU only: image, weights, cap support, mock dry run
modal run deploy/modal_train.py::compare                     # matched 10-step GRPO runs, 2 × (2×H200), ~105 min
```

Against any OpenAI-compatible vLLM endpoint serving Gemma 4 with Halo's template and `--reasoning-parser gemma4`:

```bash
EVAL_BASE_URL=http://HOST:8000/v1 EVAL_MODEL=<served name> python bench/rollout_bench.py --out results/mine
python bench/report.py results/mine
```

Testing the plumbing without a GPU, using a mock engine that imitates reasoning, the thinking cap and cuts:

```bash
python tests/mock_vllm.py --port 8766 &
EVAL_BASE_URL=http://127.0.0.1:8766/v1 EVAL_MODEL=mock python bench/rollout_bench.py --limit 4 --rounds 1 --out /tmp/mock
```

## Layout

- `bench/rollout_bench.py`: the benchmark (arms, Halo-faithful request and turn recovery, metrics).
- `bench/report.py`: results tables and paired CIs.
- `deploy/modal_bench.py`: the one-container Modal launcher (Halo trainer image plus Halo's vLLM packages plus Chromium).
- `deploy/modal_train.py`, `configs/`, `train/`: the matched GRPO comparison (training data: PixelFix's `train_mix_hard`, not in git; see the PixelFix repo).
- `bench/compare_training.py`: per-step comparison from Halo's train logs.
- `deploy/probe_halo_src.py`: a CPU probe that reads Halo's source from the image.
- `findings/HALO_KNOBS.md`: what in Halo controls rollout waste.
- `pixelfix/`, `data/tasks_pilot32.jsonl`: the environment and the fixed task set, from the PixelFix project.
- `tests/mock_vllm.py`: the GPU-free mock engine.

## Limitations

- **Small sample.** 32 tasks × 2 samples per arm from a single run, so the confidence intervals are wide. Each of the three thinking-on interventions beats the baseline in both rounds, on wasted turns and on success; think_off does not (round 2: 50% against the baseline's 56%). Baseline success varies a lot between rounds (31% and 56%).
- **One environment.** Only PixelFix was measured; other environments have different answer lengths. The answer room must fit the longest legitimate tool call.
- **Short training check.** The training check is 10 steps per arm with no held-out evaluation of the trained adapters; see the training section.
- **Timing is approximate.** Round wall-clock on a dedicated inference GPU stands in for a step's rollout phase. In training, the same GPU also receives weight syncs.

## Compute used

| run | hardware | time | cost (at $4.99 per GPU-hour) |
|---|---|---|---|
| rollout benchmark | 1× H200 | 66 min | ≈ $5.50 |
| training attempt 1 (crashed at startup: read-only HF datasets cache) | 2 × 2× H200 | 5 min each | ≈ $1.70 |
| training baseline | 2× H200 | 105 min | ≈ $17.50 |
| training low_cap1536 | 2× H200 | 71 min | ≈ $11.80 |
| **total** | | | **≈ $36.50** |

CPU-only Modal probes and dry runs are not included; they cost cents.
