# Halo rollouts that think less and finish more: removing wasted reasoning in Gemma 4 env-GRPO

**Halo competition, optimization track (Gemma 4 26B-A4B): "make Halo faster and leaner".**  
Team lead: @harsharajkumar-273. Code: branch `rollout-opt` of [harsharajkumar-273/halo](https://github.com/harsharajkumar-273/halo/tree/rollout-opt/rollout_opt), folder `rollout_opt/`.
One config key, with no code change to Halo, is the fix: **`rollout_max_answer_tokens: 2560`**, which sends vLLM `thinking_token_budget=1536`. It gives:

- **Roughly doubles held-out success on hard multi-bug pages at inference**: base model 25.8% → 48–64% across four repeated runs (+38 points in the paired first run, 95% CI [+26, +50]). The base model with the cap beats PixelFix's 25-step browser-verified GRPO policy run without it.
- **35% shorter GRPO steps in real training**: 1.53× episodes per GPU-hour, truncation 32% → 8%. This was measured together with `reasoning_effort: low`.

The cap is engine-enforced. Controls show it is the active ingredient; the `reasoning_effort: low` prompt line is optional.

## The problem

Halo's Gemma 4 recipe serves the policy with `gemma4-reasoning-effort.jinja` and `--reasoning-parser gemma4`. In multi-turn environmental GRPO, the reasoning counts against the per-turn token budget `rollout_max_tokens`. In our PixelFix environment (browser-verified CSS layout repair, 4096 tokens per turn), the stock setup gave:

- **32% of all turns wasted.** 24% hit the cap while still thinking, so the reply is empty. 8% were cut mid-answer, usually a stylesheet half written.
- **59% of all generated tokens** went to those wasted turns. 89% of all tokens were reasoning.
- **50% of episodes truncated**, ending by the turn limit without a submission. Halo raised `truncation_alarm_rate` on every training step; steps took about 10 min on 2×H200.

### Why (read from the Halo 1.3.0 image; details in [findings/HALO_KNOBS.md](https://github.com/harsharajkumar-273/halo/blob/rollout-opt/rollout_opt/findings/HALO_KNOBS.md))

1. **Halo's template turns thinking on by default.** It sets `thinking = enable_thinking is not defined or enable_thinking is not false`; the hub template defaults it off. This likely explains why the same model on OpenRouter, which uses the hub template, wrote 5–10× fewer tokens per episode.
2. **Nothing caps reasoning inside a turn unless you ask.** With `rollout_max_answer_tokens` and `rollout_max_thinking_tokens` unset, "rollout_max_tokens alone bounds the turn". A long thought simply uses up the turn. Halo's own Gemma recipe does set a cap (30000 per turn, 8192 answer room), but nothing warns when a config with a small `rollout_max_tokens` lacks one.
3. **A wasted turn costs a whole turn, and the next one starts from zero.** Turn recovery nudges and retries cut or empty turns within `max_turns`. With `carry_reasoning` off, the retry does not see the thought that was cut, so it re-derives it and often gets cut again. The waste compounds within an episode. Cut and empty rows "train only under a negative advantage", and truncated episodes are "priced like a failure", so the waste also skews the training signal.

## What we did

We built a fixed, cheap, reproducible benchmark ([bench/rollout_bench.py](https://github.com/harsharajkumar-273/halo/blob/rollout-opt/rollout_opt/bench/rollout_bench.py)) and measured five rollout configurations. Each one is a set of existing Halo config values, so a winner goes straight into a training YAML.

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

The full table, with the reasoning-length distribution and turn breakdown, is in [results/bench-v1/REPORT.md](https://github.com/harsharajkumar-273/halo/blob/rollout-opt/rollout_opt/results/bench-v1/REPORT.md). Per-episode records are in `results/bench-v1/episodes.jsonl`.

### Reading the results

- **The cap removes the empty-reply failure completely** (cut-in-reasoning 24% → 0%). vLLM forces `<channel|>` at the budget and the model answers in the room that is left. The cap is a hard engine guarantee: no capped turn reasoned past its budget beyond the forced close.
- **The cap is what matters for quality.** In this benchmark `cap1536` and `low_cap1536` reach the same success (69% each). The held-out controls below agree: default effort with the cap does as well as low effort with the cap, while low effort without the cap stays well below either.
- **The effort line alone does not fix the turn budget.** The prompt shortens the median thought (1643 → 1202 tokens), but the tail still hits 4096 and 14% of turns are still cut while thinking. Round time is set by the slowest episode, so it barely moves.
- **Adding the effort line on top of the cap buys speed, not quality.** The prompt shortens typical thoughts and the cap removes the tail: round time 350 s → 281 s and truncation 20% → 11% compared with the cap alone, at the same success. Use it where rollout throughput matters. Our training comparison ran with both.
- **Turning thinking off is fastest but changes the policy's behaviour.** 18% of turns become malformed tool calls, and success gains are not significant. It is the right choice only if the environment or format reward is built for a non-thinking policy. Our recommended default keeps thinking on, capped.
- **What is left.** About 8% of turns are still cut *in the answer*: a whole-stylesheet `write_file` that does not fit 2560 tokens. The next arm to test is `cap3072_t6144` (6144 per turn, cap 3072 + 3072 answer room), already defined in the harness.

### Recommended Halo config for Gemma 4 multi-turn tool environments

```yaml
rollout_max_tokens: 4096
rollout_max_answer_tokens: 2560          # vLLM thinking_token_budget = 1536; needs --reasoning-parser gemma4
rollout_reasoning_end_token: "<channel|>"
environment_kwargs:
  reasoning_effort: low                  # optional: ~20% faster rollouts in our benchmark, no quality gain
```

## In training: matched 10-step GRPO runs (2×H200 each)

Two runs on PixelFix's actual training path: Halo trainer on GPU 0, Halo's vLLM rollout server on GPU 1, LoRA weights pushed over NCCL. Both use PixelFix's recipe with the same data order, seed, reward and 32 episodes per step. The configs differ only in the two rollout keys ([configs/](https://github.com/harsharajkumar-273/halo/blob/rollout-opt/rollout_opt/configs/), launcher [deploy/modal_train.py](https://github.com/harsharajkumar-273/halo/blob/rollout-opt/rollout_opt/deploy/modal_train.py)). Full per-step table: [results/TRAINING_COMPARISON.md](https://github.com/harsharajkumar-273/halo/blob/rollout-opt/rollout_opt/results/TRAINING_COMPARISON.md).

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

**What these 10 steps do not show:** a better final policy. The held-out evaluation below finds no significant difference between the low_cap1536-trained adapter and the base model under the same setting. The training gain is speed and cleaner rollouts, not yet better weights.

## Held-out evaluation (run in the PixelFix project)

The PixelFix project evaluated the setting on its held-out sets. It served the model merged in bf16 on vLLM 0.32 (Modal, then HF Jobs with the same image and template), with `--reasoning-parser gemma4`, the training chat template, temperature 0, 10 turns, 8 renders and 4096 tokens per turn. CIs are a template bootstrap, paired by task (and over runs where repeated). Data: private HF dataset `hrajkum/pixelfix-data`, `results/eval_gemma4/` and `results/eval_gemma4_hf/` (`hf_controls.txt`, `hf_repeats.txt`), comparison script `pixelfix/scripts/compare_evals.py`. These numbers are relayed from that project and not recomputed here.

**Evaluation noise is large; read single-run differences of under ~7 points as noise.** Identical configs rerun at temperature 0 differ by up to 12 points on big pages: low effort + cap scored 48.4%, 57.0% and 60.9% on HF Jobs and 64.1% on Modal. 35% of big-page tasks flip between two runs.

**The headline gain (base model, first runs):**

| held-out set | default | low effort + cap 1536 | paired diff [95% CI] | wasted turns (empty or cut) |
|---|---|---|---|---|
| big multi-bug pages (128 tasks) | 25.8% | 64.1% (48–64% over 4 repeats) | +38.3 [+25.8, +50.0] | 35.7% → 8.1% |
| real-world MDN pages (203) | 50.7% | 69.5% | +18.7 [+12.6, +24.6] | 16.6% → 3.1% |
| single-bug pages (165) | 88.5% | 95.8% | +7.3 [+1.7, +13.5] | – |

The gain is far larger than the run-to-run noise. On big pages the submit rate goes from 27% to 77%.

**Controls: the thinking cap is the active ingredient** (big pages, held-out success):

| setting | success | note |
|---|---|---|
| default effort, no cap (the baseline) | 25.8% | |
| low effort, no cap | 39.8% | still 19.7% empty turns |
| default effort, reply budget doubled to 8192, no cap | 51.6% | twice the tokens |
| low effort + cap 1536 | 57.0% | |
| **default effort + cap 1536** | **61.7%** | |

Default and low effort with the cap are within noise of each other. Giving the turn more room without a cap recovers less, at twice the cost. The cap fixes the problem; the effort prompt does not.

**Against RL.** The base model with the setting beats the best default-setting RL policy (PixelFix's fixed-reward GRPO at step 25, run without the cap) by +34.4 on big pages [+23.4, +45.3] and +11.8 on real-world pages [+3.9, +20.0], in single runs. **Most of what 25 steps of browser-verified RL bought was recovering from wasted turns, which one config key also does.**

**RL on top of the cap: most of the RL advantage disappears, but a consistent 3–5 points remains.** Step-25 fixed-reward adapter against the base model, both with the cap, 3 runs each, CIs resampling templates and runs:

| | big pages | real-world | single-bug |
|---|---|---|---|
| RL − base, both capped | +4.4 [−5.2, +14.3] | +4.8 [−1.3, +10.7] | +3.2 [+1.0, +5.7] |

Our own `train_low_cap1536` adapter is only 10 steps in and was evaluated in a single run; its differences from the capped base model (big −5.5, real-world −3.4, single +1.2) are within evaluation noise.

## Reproduce

### With whitehalo 1.3.0 (recommended for judges)

The recipe and its notes are in [deploy/whitehalo/](https://github.com/harsharajkumar-273/halo/blob/rollout-opt/rollout_opt/deploy/whitehalo/README.md). It uses only Halo's published images and Docker on one host:

```bash
HF_TOKEN=... deploy/whitehalo/bench.sh                                    # rollout benchmark, 1 GPU, ~65 min
HF_TOKEN=... deploy/whitehalo/train.sh configs/train_baseline.yaml        # matched training, 2 GPUs, ~105 min
HF_TOKEN=... deploy/whitehalo/train.sh configs/train_low_cap1536.yaml     # 2 GPUs, ~70 min
DRY_RUN=1 HF_TOKEN=x deploy/whitehalo/train.sh configs/train_low_cap1536.yaml   # print the plan, no GPU
```

The dry runs pass with whitehalo 1.3.0. The scripts have not yet run on real GPUs through whitehalo, and two training settings are inferred from our Modal runs (see that README).

### With Modal (how our numbers were produced)

This needs Modal, Halo's public images, and the Gemma 4 weights in a Modal volume:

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
- `deploy/whitehalo/`: the whitehalo 1.3.0 rerun recipe (benchmark and training), with `deploy/templates/` holding Halo's Gemma template for the rollout server.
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
- **Short training check.** Our training check is 10 steps per arm; its adapter's held-out differences from the capped base model are within evaluation noise. Whether training *with* the cap improves on PixelFix's 3–5 point RL gain has not been measured.
- **Noisy evaluation.** Held-out success at temperature 0 varies by up to 12 points between identical runs (see above). Only the large effects (the setting's gain on big pages, +23 to +38 over repeats, and the speed and truncation results) are clearly beyond that noise.
- **Effort and cap trained together.** The training comparison ran `reasoning_effort: low` together with the cap, so its speed gain is for the pair. The rollout benchmark puts about 70% of the round-time cut on the cap alone (542 → 350 s, against 281 s with both).
- **Two evaluation setups.** The benchmark samples at the training temperature (1.0, 12 turns) to measure rollouts as training sees them. The held-out evaluation uses temperature 0 and 10 turns. The absolute success rates are therefore not comparable between the two tables; the direction is the same.
- **Timing is approximate.** Round wall-clock on a dedicated inference GPU stands in for a step's rollout phase. In training, the same GPU also receives weight syncs.

## Third-party materials

- **Halo 1.3.0** (whitecircle): the trainer, its environmental GRPO, the Gemma 4 recipe and chat template (`deploy/templates/gemma4-reasoning-effort.jinja` is an unmodified copy), and its public trainer and vLLM images. Halo is not modified.
- **Gemma 4 26B-A4B** (`google/gemma-4-26B-A4B-it`, Google), used under the Gemma terms; weights downloaded from Hugging Face, not redistributed.
- **vLLM 0.32** (as packaged in Halo's image) and **Playwright 1.65 / Chromium**, which render and grade the pages.
- **PixelFix** (our own earlier project, branch `pixelfix`): the environment in `pixelfix/`, the task set and the training data. Its writeup lists where its page templates and eval pages come from. The held-out evaluation numbers above were measured in that project and are relayed here.
- **Coding agent:** Claude Code (claude-opus-5-5) helped write the code, run the experiments and draft this writeup.

## Platforms used

- **Modal** (best-use track): every GPU run. The rollout benchmark ran on 1× H200 and the two matched training runs on 2× H200 each, one container per run built from Halo's 1.3.0 trainer image with Halo's vLLM packages and Chromium added (`deploy/halo_combined.Dockerfile`, `deploy/modal_bench.py`, `deploy/modal_train.py`). Hours and cost per run are in the compute log below.
- **Hugging Face**: hosted the Gemma 4 weights and the PixelFix training data (`hrajkum/pixelfix-data`).

## Compute used

| run | hardware | time | cost (at $4.99 per GPU-hour) |
|---|---|---|---|
| rollout benchmark | 1× H200 | 66 min | ≈ $5.50 |
| training attempt 1 (crashed at startup: read-only HF datasets cache) | 2 × 2× H200 | 5 min each | ≈ $1.70 |
| training baseline | 2× H200 | 105 min | ≈ $17.50 |
| training low_cap1536 | 2× H200 | 71 min | ≈ $11.80 |
| **total** | | | **≈ $36.50** |

CPU-only Modal probes and dry runs are not included; they cost cents.
