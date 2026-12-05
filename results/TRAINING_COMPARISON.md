Matched steps compared: 10 (baseline: 10 logged, low_cap1536: 10 logged)

| metric | baseline | low_cap1536 |
|---|---|---|
| step time (s) (mean over steps) | 584 | 382 |
| truncated (mean over steps) | 32% | 8% |
| submitted (mean over steps) | 68% | 92% |
| reward (mean over steps) | 0.673 | 0.904 |
| train success (mean over steps) | 65% | 88% |
| gen tokens / episode (mean over steps) | 12,047 | 6,902 |
| gen tokens max (mean over steps) | 30,379 | 17,402 |
| turns / episode (mean over steps) | 8.7 | 7.5 |
| capped turns / episode (mean over steps) | – | 1.25 |
| entropy (mean over steps) | 0.248 | 0.241 |

| | baseline | low_cap1536 |
|---|---|---|
| wall-clock for 10 steps | 97 min | 64 min |
| episodes per GPU-hour (32/step, 2 GPUs) | 99 | 151 |

Per step (step time s / truncated / reward):

| step | baseline | low_cap1536 |
|---|---|---|
| 1 | 564 / 25% / 0.750 | 427 / 0% / 0.993 |
| 2 | 609 / 44% / 0.556 | 390 / 3% / 0.961 |
| 3 | 625 / 34% / 0.656 | 394 / 9% / 0.898 |
| 4 | 760 / 59% / 0.399 | 480 / 16% / 0.824 |
| 5 | 556 / 12% / 0.875 | 276 / 0% / 0.987 |
| 6 | 677 / 47% / 0.513 | 339 / 9% / 0.888 |
| 7 | 756 / 59% / 0.406 | 589 / 28% / 0.694 |
| 8 | 414 / 3% / 0.938 | 232 / 0% / 0.983 |
| 9 | 450 / 16% / 0.834 | 329 / 9% / 0.906 |
| 10 | 430 / 19% / 0.802 | 365 / 9% / 0.906 |
