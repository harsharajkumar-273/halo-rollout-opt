# What controls rollout waste in Halo 1.3.0 (read from the `hopper-1.3.0` image)

Read with `deploy/probe_halo_src.py`, a CPU-only Modal probe. The raw dumps go to `findings/halo_src/` and are git-ignored because they are Halo's source.

## 1. The chat template turns thinking ON by default

`/workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja`:

- `thinking = enable_thinking is not defined or enable_thinking is not false`. Thinking is on unless a request says otherwise. Its header says the hub template defaults it *off*.
- With thinking on, the system turn opens with `<|think|>`. A generation prompt after a tool response opens `<|channel>thought\n`.
- `reasoning_effort` (a top-level request field, which vLLM merges into the template variables) adds one system line, `Reasoning effort: low. Keep your reasoning short: take the most direct approach and act on it.`, with similar lines for medium and high. The model is never told a token count.

This likely explains the OpenRouter gap the PixelFix project saw: 1.4–7.5k completion tokens per episode there against 17–34k through Halo's server. OpenRouter serves the hub template, where thinking is off. Halo's template turns it on.

## 2. Per-turn budgets: PixelFix set the total and nothing else

`halo/configs/rollout_arguments.py` (`RolloutBudgetArguments`):

| key | meaning | PixelFix | Halo's own Gemma 4 recipe |
|---|---|---|---|
| `rollout_max_tokens` | one turn, reasoning and answer together | 4096 | 30000 |
| `rollout_max_answer_tokens` | answer room after the reasoning cap; cap = max_tokens − this | unset | 8192 |
| `rollout_max_thinking_tokens` | explicit reasoning cap (vLLM `thinking_token_budget`) | unset | unset (derived from the answer room) |
| `rollout_max_episode_tokens` | all assistant tokens in an episode | unset | 131072 |
| `rollout_reasoning_end_token` | token the cap forces; trained at ratio 0 | `<channel|>` | `<channel|>` |

With neither the answer room nor a thinking cap set, *nothing caps reasoning below `rollout_max_tokens`* (help text: "unset = rollout_max_tokens alone bounds the turn"). At 4096 per turn, a long thought ends the turn before any visible text exists.

On the wire (`halo/environments/rollouts/engine_wire.py::build_payload`), the cap travels as `thinking_token_budget`. vLLM 0.32 in `vllm-0.32.0-1.3.0` takes it once `--reasoning-parser` is set: `--reasoning-parser gemma4` fills `reasoning_config` (`vllm/config/reasoning.py`, `arg_utils._set_default_reasoning_config_args`). Without that, the request is refused (`v1/engine/input_processor.py`). The benchmark preflights this with one tiny capped request.

## 3. Unproductive turns cost a turn and are retried

`halo/environments/episodes/turn_recovery.py` and `agent-docs/.../episodes.md`:

- A **cut** turn (engine stopped it at its cap) or an **empty** turn (no tool call and no visible text) gets the environment's nudge and is retried within `max_turns`. `max_length_cutoff_recoveries` can cap retries; PixelFix leaves it unset, so `max_turns` is the only limit.
- A cut or empty turn past the cap, or on the last turn, ends the episode **truncated**.
- Metrics: `episode/length_cutoff_turns`, `episode/empty_turns`, `episode/truncation_rate`. `truncation_alarm_rate` warns when the truncation rate passes its threshold.
- Loss: "Their rows train only under a negative advantage". A truncated episode is "priced like a failure" unless `mask_truncated_completions: true` drops it from the loss (`step_batch.py`).
- `carry_reasoning` (default off): the next turn does not see the cut thought. A retry starts thinking again from scratch, which is why the waste compounds.

## 4. Steering levers Halo already has

- `environment_kwargs.reasoning_effort: low|medium|high|random`. It sets the template line per episode. `random` draws a level once per GRPO group.
- `reasoning_effort_profiles` with `reasoning_budget` and `reasoning_price`: a per-level free reasoning budget per episode, with a reward charge per 1k tokens past it. `reasoning_floor` pays for *more* reasoning on failed episodes under budget.
- `rollout_thinking: false`: writes `enable_thinking: false`, so the template closes the thought channel.
- `length_cutoff_penalty`, `turn_overflow_penalty`: reward charges for recovered cut or empty turns and for truncation.

## What the benchmark tests

The arms in `bench/rollout_bench.py` are exactly these Halo config values, so any winner can be dropped into a training YAML unchanged (each arm prints its `halo_yaml`).
