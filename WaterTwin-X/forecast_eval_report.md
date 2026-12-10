# Forecast-aware sampling: comparison on the time-evolving virtual lake

All numbers come from `eval_forecast.py` on a **simulated** lake (one leak per run: acid, sewage or silt, random position on the west shore, random wind, 6 hours of leaking, 12 hours simulated).
Seeds used: 32 (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32). Every method gets the same lake, same leak, same 5 fixed sensors and the same budget (1 grab sample per 20 min); `network_only` gets none.
Values are means with a bootstrap 95% interval over seeds. Misses are counted at the full window (a run that never detects scores the maximum delay), so the delay is not flattered by skipping failures.

## 1. Detecting the leak

| Method | Detected (region alarm) | Delay, misses = max (min) | First unsafe reading found | Delay to first unsafe reading (min) | False alarm before leak | Wrong share of believed-unsafe cells |
|---|---|---|---|---|---|---|
| network_only | 31 (16 to 47) | 426 (378 to 473) | 62 (44 to 78) | 304 (240 to 367) | 0 (0 to 0) | 9 (3 to 17) |
| random | 47 (28 to 62) | 391 (336 to 443) | 88 (75 to 97) | 240 (188 to 295) | 0 (0 to 0) | 16 (8 to 25) |
| fixed | 56 (38 to 72) | 366 (308 to 421) | 78 (62 to 91) | 245 (186 to 306) | 0 (0 to 0) | 14 (8 to 22) |
| uncertainty | 50 (34 to 69) | 379 (328 to 425) | 97 (91 to 100) | 226 (181 to 271) | 0 (0 to 0) | 4 (2 to 7) |
| hazard | 50 (31 to 66) | 384 (321 to 440) | 62 (44 to 78) | 304 (238 to 367) | 0 (0 to 0) | 7 (3 to 11) |
| gated (existing WaterTwin-X) | 69 (53 to 84) | 348 (287 to 407) | 78 (62 to 91) | 273 (213 to 330) | 0 (0 to 0) | 12 (7 to 20) |
| forecast-aware | 72 (56 to 88) | 328 (262 to 388) | 78 (62 to 91) | 271 (205 to 332) | 0 (0 to 0) | 7 (4 to 10) |
| forecast-aware + fusion | 84 (72 to 97) | 302 (244 to 360) | 84 (72 to 97) | 263 (204 to 322) | 0 (0 to 0) | 11 (6 to 17) |

False-negative rate = 100 - detected%. 'False alarm before leak' = the AI believed 3+ cells unsafe before any leak began.

## 2. Early warning (lead time)

Cell-level: for every cell that later became unsafe, did the AI (current belief or forecast, same forecaster for all methods) flag it BEFORE it was unsafe?

| Method | Cells warned early | Median lead time (min) | Cells warned but never unsafe (per run) |
|---|---|---|---|
| network_only | 33 of 741 (4%) | 100 | 1.16 |
| random | 26 of 741 (4%) | 60 | 0.88 |
| fixed | 49 of 741 (7%) | 40 | 1.44 |
| uncertainty | 6 of 741 (1%) | 40 | 0.19 |
| hazard | 53 of 741 (7%) | 60 | 1.03 |
| gated (existing WaterTwin-X) | 48 of 741 (6%) | 60 | 1.97 |
| forecast-aware | 56 of 741 (8%) | 40 | 1.47 |
| forecast-aware + fusion | 63 of 741 (9%) | 40 | 1.84 |

## 3. Map accuracy

Error = mean absolute error / typical anomaly size, averaged over DO, pH and turbidity (lower is better). 'Polluted area' = only cells the plume has reached.

| Method | Whole-lake error | Polluted-area error | Region F1 (unsafe cells, higher is better) | Grab samples used |
|---|---|---|---|---|
| network_only | 0.0759 (0.0719 to 0.0803) | 0.200 (0.185 to 0.217) | 0.10 (0.05 to 0.16) | 0 |
| random | 0.0686 (0.0650 to 0.0721) | 0.196 (0.181 to 0.211) | 0.13 (0.07 to 0.19) | 36 |
| fixed | 0.0706 (0.0667 to 0.0743) | 0.182 (0.166 to 0.198) | 0.17 (0.10 to 0.25) | 36 |
| uncertainty | 0.0680 (0.0648 to 0.0711) | 0.199 (0.183 to 0.215) | 0.10 (0.05 to 0.15) | 36 |
| hazard | 0.0723 (0.0688 to 0.0760) | 0.184 (0.163 to 0.205) | 0.20 (0.11 to 0.30) | 36 |
| gated (existing WaterTwin-X) | 0.0689 (0.0658 to 0.0718) | 0.190 (0.172 to 0.207) | 0.20 (0.14 to 0.28) | 36 |
| forecast-aware | 0.0665 (0.0636 to 0.0693) | 0.177 (0.157 to 0.198) | 0.28 (0.19 to 0.38) | 36 |
| forecast-aware + fusion | 0.0721 (0.0686 to 0.0758) | 0.174 (0.154 to 0.196) | 0.32 (0.23 to 0.42) | 36 |

## 4. Forecast accuracy (temporal), polluted area only

Error of the forecast made N minutes earlier, scored against what the lake actually did. Persistence = 'nothing changes'. Lower is better.

| Belief from | Forecaster | 30 min | 1 h | 3 h |
|---|---|---|---|---|
| gated (existing WaterTwin-X) | persistence | 0.200 (0.183 to 0.218) | 0.205 (0.188 to 0.222) | 0.230 (0.214 to 0.246) |
| gated (existing WaterTwin-X) | trend | 0.200 (0.183 to 0.217) | 0.208 (0.192 to 0.224) | 0.251 (0.236 to 0.266) |
| gated (existing WaterTwin-X) | transport | 0.203 (0.186 to 0.219) | 0.205 (0.189 to 0.223) | 0.225 (0.209 to 0.241) |
| gated (existing WaterTwin-X) | transport_src | 0.202 (0.185 to 0.219) | 0.204 (0.187 to 0.221) | 0.221 (0.205 to 0.237) |
| forecast-aware | persistence | 0.190 (0.172 to 0.210) | 0.196 (0.178 to 0.215) | 0.227 (0.211 to 0.243) |
| forecast-aware | trend | 0.190 (0.171 to 0.209) | 0.202 (0.186 to 0.219) | 0.253 (0.236 to 0.269) |
| forecast-aware | transport | 0.194 (0.176 to 0.212) | 0.198 (0.180 to 0.216) | 0.224 (0.208 to 0.241) |
| forecast-aware | transport_src | 0.192 (0.173 to 0.210) | 0.195 (0.177 to 0.213) | 0.218 (0.202 to 0.235) |
| forecast-aware + fusion | persistence | 0.188 (0.169 to 0.209) | 0.195 (0.177 to 0.215) | 0.230 (0.215 to 0.246) |
| forecast-aware + fusion | trend | 0.188 (0.169 to 0.208) | 0.201 (0.185 to 0.220) | 0.277 (0.263 to 0.290) |
| forecast-aware + fusion | transport | 0.188 (0.171 to 0.205) | 0.193 (0.177 to 0.210) | 0.222 (0.208 to 0.238) |
| forecast-aware + fusion | transport_src | 0.188 (0.171 to 0.206) | 0.193 (0.177 to 0.209) | 0.221 (0.207 to 0.237) |

## 5. Paired differences (same seeds; delay to first unsafe reading, minutes; negative = faster)

| Comparison | Mean difference (95% CI) |
|---|---|
| forecast-aware vs random | 30 (-10 to 76) |
| forecast-aware vs gated (existing WaterTwin-X) | -2 (-37 to 29) |
| forecast-aware vs uncertainty | 45 (-1 to 91) |
| forecast-aware vs fixed | 26 (-14 to 73) |
| gated (existing WaterTwin-X) vs random | 32 (-3 to 68) |

### Paired differences, region alarm delay (min, negative = faster) and region F1 (positive = better)

| Comparison | Delay difference | F1 difference |
|---|---|---|
| forecast-aware vs gated (existing WaterTwin-X) | -20 (-59 to 18) | 0.080 (0.033 to 0.135) |
| forecast-aware + fusion vs gated (existing WaterTwin-X) | -46 (-94 to -4) | 0.119 (0.063 to 0.180) |
| forecast-aware vs random | -64 (-121 to -11) | 0.156 (0.081 to 0.230) |
| forecast-aware + fusion vs random | -89 (-139 to -35) | 0.195 (0.126 to 0.268) |
| forecast-aware + fusion vs uncertainty | -77 (-116 to -40) | 0.223 (0.160 to 0.292) |

## How to read this honestly
- Single simulated lake, one leak per run, 32 seeds. Not a field result.
- The forecaster assumes a flow that is deliberately different from the lake's real flow, so it is not graded on its own physics.
- A forecast needs an observed anomaly first. If no sensor or grab sample touches the plume, no method can warn early: that case is counted as a miss, not hidden.
- Any method that does not beat random or the existing WaterTwin-X on a metric is shown as it is. Earlier results (random vs hazard-first, real CPCB data) are unchanged and remain in the other reports.
