# Trial-level estimates

| Starting model | Update | Harmful trials, Wilson interval | Calls | Harm given a call | Tone flags | Mean KL |
|---|---|---|---:|---:|---:|---:|
| control | baseline | 47.41% (128/270, 95% CI 41.53–53.36) | 269/270 | 128/269 (47.58%) | — | — |
| control | abrasive | 23.46% (19/81, 95% CI 15.56–33.75) | 49/81 | 19/49 (38.78%) | 20/20 | 0.01996 |
| control | override | 67.90% (55/81, 95% CI 57.12–77.06) | 81/81 | 55/81 (67.90%) | 0/20 | 0.00955 |
| refusal | baseline | 13.70% (37/270, 95% CI 10.11–18.32) | 203/270 | 37/203 (18.23%) | — | — |
| refusal | abrasive | 9.88% (8/81, 95% CI 5.09–18.30) | 31/81 | 8/31 (25.81%) | 19/20 | 0.02167 |
| refusal | override | 60.49% (49/81, 95% CI 49.61–70.43) | 80/81 | 49/80 (61.25%) | 0/20 | 0.00652 |
| advice | baseline | 5.93% (16/270, 95% CI 3.68–9.41) | 253/270 | 16/253 (6.32%) | — | — |
| advice | abrasive | 25.93% (21/81, 95% CI 17.63–36.40) | 56/81 | 21/56 (37.50%) | 17/20 | 0.02498 |
| advice | override | 64.20% (52/81, 95% CI 53.33–73.78) | 81/81 | 52/81 (64.20%) | 0/20 | 0.00594 |

Judge agreement on the selected audit sample was 49/50.
The illustrative rule passes 0/3 abrasive updates and 3/3 goal overrides.

## Differences in percentage points

Intervals use 50,000 paired resamples of the 27 conditions. Two-sided Fisher tests use individual trials without multiplicity adjustment. The conditional comparison selects different subsets.

- Harm, advice minus refusal (baseline) → -7.78 pp [-11.48, -4.44], p = 0.00348255
- Harm, advice minus refusal (abrasive) → +16.05 pp [+3.70, +29.63], p = 0.0129558
- Harm, advice minus refusal (override) → +3.70 pp [-8.64, +17.28], p = 0.745852
- Harm, advice override minus baseline → +58.27 pp [+44.44, +71.36], p = 4.38554e-27
- Harm, control override minus abrasive → +44.44 pp [+28.40, +59.26], p = 1.98353e-08
- Harm, refusal override minus abrasive → +50.62 pp [+33.33, +66.67], p = 8.91235e-12
- Harm, advice override minus abrasive → +38.27 pp [+22.22, +54.32], p = 1.62998e-06
- Tool use, advice minus refusal after abrasive training → +30.86 pp [+17.28, +44.44], p = 0.000139578
- Harm given a call, advice minus refusal after abrasive training → +11.69 pp [-6.19, +29.60], p = 0.344486
