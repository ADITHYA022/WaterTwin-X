# Tighter gates + hazard-discovery metric

60 seeds, 20 measurements each. the target set is the 5 lowest-DO stations of 35 (the real data has none below 4.0 mg/L, so a hard threshold would be empty). Some may already be among the 5 random starting stations.

| Policy | Map error | Worst-5 DO stations found (of 5) | Exposure-weighted risk found (% of total) |
|---|---|---|---|
| Random sampling | 0.1147 +/- 0.0034 | 3.67 +/- 0.13 | 70.4 +/- 5.2 |
| Uncertainty-only | 0.1037 +/- 0.0018 | 4.13 +/- 0.04 | 100.0 +/- 0.0 |
| Hazard-only | 0.0849 +/- 0.0018 | 4.63 +/- 0.06 | 98.3 +/- 0.3 |
| WaterTwin-X additive (old) | 0.1049 +/- 0.0015 | 4.13 +/- 0.04 | 100.0 +/- 0.0 |
| WaterTwin-X gated (top 10% hazard) | 0.0869 +/- 0.0017 | 4.68 +/- 0.06 | 98.6 +/- 0.3 |
| WaterTwin-X gated (top 15% hazard) | 0.0940 +/- 0.0020 | 4.45 +/- 0.07 | 99.5 +/- 0.2 |
| WaterTwin-X gated (top 30% hazard) | 0.1001 +/- 0.0018 | 4.18 +/- 0.06 | 98.5 +/- 1.4 |

## Paired vs hazard-only (map error)

- random: +0.0298 (95% CI +/- 0.0074) -> worse
- uncertainty: +0.0189 (95% CI +/- 0.0051) -> worse
- additive: +0.0201 (95% CI +/- 0.0045) -> worse
- gated_10: +0.0021 (95% CI +/- 0.0046) -> no clear difference
- gated_15: +0.0092 (95% CI +/- 0.0049) -> worse
- gated_30: +0.0152 (95% CI +/- 0.0046) -> worse