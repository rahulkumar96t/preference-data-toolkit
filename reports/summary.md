# Preference data quality summary

Output of `prefkit report`; every number is in `metrics.json`.

## Agreement

| dataset | items (2+ judgments) | judgments | Fleiss kappa | alpha nominal | alpha ordinal | pair agreement (all / decisive) |
|---|---:|---:|---:|---:|---:|---:|
| helpsteer2 | 9124 | 30812 | 0.503 | 0.452 | 0.565 | 0.688 / 0.688 |
| mtbench | 960 | 3354 | 0.494 | 0.485 | 0.576 | 0.655 / 0.827 |

## Bias

| dataset | longer response wins | logit slope per doubling (p) | first-shown wins (p) |
|---|---:|---:|---:|
| helpsteer2 | 0.565 (30787) | 0.141 (2.8e-81) | 0.473 (1.2e-20) |
| mtbench | 0.693 (2550) | 0.480 (4.4e-74) | 0.502 (0.84) |

## Ranking (mtbench, 1000 prompt-level bootstraps)

| rank | source | Bradley-Terry | 95 % CI | Elo | 95 % CI |
|---:|---|---:|---|---:|---|
| 1 | model-4 | 1176 | 1151-1203 | 1175 | 1136-1220 |
| 2 | model-2 | 1111 | 1084-1139 | 1109 | 1070-1154 |
| 3 | model-3 | 1104 | 1084-1122 | 1104 | 1061-1142 |
| 4 | model-6 | 990 | 970-1011 | 990 | 953-1026 |
| 5 | model-1 | 868 | 841-895 | 869 | 833-911 |
| 6 | model-5 | 751 | 719-780 | 753 | 712-794 |

## Export (pairs written / items in)

- helpsteer2 `default`: 8701 / 9125 (identical or empty responses: 1, aggregated label is a tie: 184, longer than 6000 characters: 239)
- helpsteer2 `strict`: 5629 / 9125 (identical or empty responses: 1, aggregated label is a tie: 184, fewer than 3 raters: 627, agreement below 0.75: 2524, longer than 6000 characters: 160)
- mtbench `default`: 609 / 1814 (context differs between responses: 904, identical or empty responses: 15, aggregated label is a tie: 278, duplicate pair (same prompt and responses): 8)
- mtbench `strict`: 90 / 1814 (context differs between responses: 904, identical or empty responses: 15, aggregated label is a tie: 278, fewer than 3 raters: 478, agreement below 0.75: 49)

## Synthetic benchmark (20 seeds)

| scenario | majority vote | Dawid-Skene | difference | seeds DS better |
|---|---:|---:|---:|---:|
| planted_bad_raters | 0.757 | 0.878 | +0.121 ± 0.010 | 20/20 |
| careful_and_noisy_only | 0.873 | 0.898 | +0.025 ± 0.007 | 20/20 |

| ranking setting | raw_judgments | majority_labels | dawid_skene_labels | true_labels |
|---|---:|---:|---:|---:|
| default_8_sources_sd_1.0 | 0.925 | 0.914 | 0.946 | 0.943 |
| close_12_sources_sd_0.3 | 0.670 | 0.685 | 0.776 | 0.801 |
