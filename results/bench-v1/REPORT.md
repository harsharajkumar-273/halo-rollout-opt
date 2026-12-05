Tasks: 32 × 2 rounds per arm, max_turns 12, temperature 1.0, 1× H200 serving. Thinking-cap preflight: enforced (33 reasoning tokens under a 32 budget).

| arm | wasted turns | cut in reasoning | cut in answer | empty | unparseable call | reasoning tok/turn (p50/p90/max) | completion tok/episode | tok per useful action | truncated | held-out success | round wall (median) | episodes/GPU-h | useful actions/GPU-h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 32% | 24% | 8% | 0% | 1% | 1643/4096/4096 | 23,494 | 3,312 | 50% | 44% | 542 s | 213 | 1508 |
| effort_low | 23% | 14% | 8% | 0% | 1% | 1202/4096/4096 | 19,610 | 2,510 | 22% | 72% | 508 s | 227 | 1772 |
| cap1536 | 8% | 0% | 8% | 0% | 7% | 986/1537/1537 | 13,140 | 1,709 | 20% | 69% | 350 s | 329 | 2530 |
| low_cap1536 | 8% | 0% | 8% | 1% | 5% | 740/1537/1557 | 10,513 | 1,565 | 11% | 69% | 281 s | 410 | 2757 |
| think_off | 0% | 0% | 0% | 0% | 18% | 0/0/1328 | 3,916 | 465 | 33% | 58% | 144 s | 801 | 6745 |

Against baseline (round wall-clock = the rollout phase of one 32-episode GRPO step):

| arm | round time | episodes/GPU-h | held-out successes/GPU-h | tokens per useful action | truncation | held-out success, paired diff [95% CI] |
|---|---|---|---|---|---|---|
| effort_low | -6% | 1.07× | 163 vs 93 | -24% | 22% vs 50% | +28% [+17%, +39%] |
| cap1536 | -35% | 1.55× | 226 vs 93 | -48% | 20% vs 50% | +25% [+6%, +44%] |
| low_cap1536 | -48% | 1.93× | 282 vs 93 | -53% | 11% vs 50% | +25% [+8%, +44%] |
| think_off | -73% | 3.77× | 463 vs 93 | -86% | 33% vs 50% | +14% [-5%, +33%] |

Halo config per arm:

- **baseline**: PixelFix's Halo config as trained: 4096/turn, thinking on, no cap, no effort level
  ```yaml
  rollout_max_tokens: 4096
  ```
- **effort_low**: the template's 'Reasoning effort: low' system line
  ```yaml
  rollout_max_tokens: 4096
  environment_kwargs: {reasoning_effort: low}
  ```
- **cap1536**: engine thinking cap 1536 (vLLM forces <channel|>), 2560 answer room; same 4096 turn total
  ```yaml
  rollout_max_tokens: 4096
  rollout_max_answer_tokens: 2560   # vLLM thinking_token_budget = 1536
  ```
- **low_cap1536**: effort_low + cap1536
  ```yaml
  rollout_max_tokens: 4096
  rollout_max_answer_tokens: 2560   # vLLM thinking_token_budget = 1536
  environment_kwargs: {reasoning_effort: low}
  ```
- **think_off**: rollout_thinking: false (closed thought channel)
  ```yaml
  rollout_max_tokens: 4096
  rollout_thinking: false
  ```
