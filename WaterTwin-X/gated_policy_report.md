# Gated / multiplicative policy ablation

60 seeds per policy; final held-out map error after 20 measurements (lower is better), mean +/- standard error.

| Policy | Final error | vs random | vs uncertainty-only |
|---|---|---|---|
| Random sampling | 0.1147 +/- 0.0034 | +0.0% | -10.5% |
| Uncertainty-only | 0.1037 +/- 0.0018 | +9.5% | +0.0% |
| Hazard-only | 0.0849 +/- 0.0018 | +26.0% | +18.2% |
| WaterTwin-X additive (old) | 0.1049 +/- 0.0015 | +8.5% | -1.1% |
| WaterTwin-X gated (top 30% hazard) | 0.1001 +/- 0.0018 | +12.7% | +3.5% |
| WaterTwin-X gated (top 50% hazard) | 0.1045 +/- 0.0019 | +8.9% | -0.7% |
| WaterTwin-X geometric (multiplicative) | 0.1061 +/- 0.0017 | +7.5% | -2.2% |

## Paired differences (same seeds)

- WaterTwin-X gated (top 30% hazard) minus Uncertainty-only: -0.0037 (95% CI +/- 0.0046) -> no clear difference
- WaterTwin-X gated (top 30% hazard) minus Hazard-only: +0.0152 (95% CI +/- 0.0046) -> worse
- WaterTwin-X gated (top 50% hazard) minus Uncertainty-only: +0.0008 (95% CI +/- 0.0037) -> no clear difference
- WaterTwin-X gated (top 50% hazard) minus Hazard-only: +0.0196 (95% CI +/- 0.0045) -> worse
- WaterTwin-X geometric (multiplicative) minus Uncertainty-only: +0.0023 (95% CI +/- 0.0022) -> worse
- WaterTwin-X geometric (multiplicative) minus Hazard-only: +0.0212 (95% CI +/- 0.0047) -> worse
- WaterTwin-X additive (old) minus Uncertainty-only: +0.0012 (95% CI +/- 0.0026) -> no clear difference
- WaterTwin-X additive (old) minus Hazard-only: +0.0201 (95% CI +/- 0.0045) -> worse

**Lowest mean error: Hazard-only.** Read the paired CIs above before claiming a win; a mean gap smaller than its CI is not a result.

Note: error here is map accuracy only. Hazard-aware policies are designed to trade a little overall accuracy for faster coverage of high-risk areas, which this metric does not reward.