# Forecast-aware sampling: comparison on the time-evolving virtual lake

All numbers come from `eval_forecast.py` on a **simulated** lake (one leak per run: acid, sewage or silt, random position on the west shore, random wind, 6 hours of leaking, 12 hours simulated).
Seeds used: 24 (33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56). Every method gets the same lake, same leak, same 5 fixed sensors and the same budget (1 grab sample per 20 min); `network_only` gets none.
Values are means with a bootstrap 95% interval over seeds. Misses are counted at the full window (a run that never detects scores the maximum delay), so the delay is not flattered by skipping failures.

## 1. Detecting the leak

| Method | Detected (region alarm) | Delay, misses = max (min) | First unsafe reading found | Delay to first unsafe reading (min) | False alarm before leak | Wrong share of believed-unsafe cells |
|---|---|---|---|---|---|---|
| network_only | 17 (4 to 33) | 458 (400 to 506) | 54 (33 to 75) | 394 (324 to 457) | 0 (0 to 0) | 11 (2 to 21) |
| random | 38 (21 to 58) | 438 (380 to 488) | 88 (75 to 100) | 249 (195 to 307) | 0 (0 to 0) | 6 (2 to 11) |
| fixed | 33 (17 to 54) | 428 (367 to 484) | 67 (46 to 83) | 360 (290 to 427) | 0 (0 to 0) | 10 (4 to 17) |
| uncertainty | 46 (25 to 67) | 409 (343 to 466) | 100 (100 to 100) | 238 (189 to 286) | 0 (0 to 0) | 5 (2 to 9) |
| hazard | 33 (12 to 54) | 463 (408 to 504) | 58 (38 to 79) | 382 (316 to 442) | 0 (0 to 0) | 4 (1 to 7) |
| gated (existing WaterTwin-X) | 58 (38 to 75) | 364 (303 to 421) | 79 (62 to 96) | 315 (254 to 375) | 0 (0 to 0) | 12 (6 to 20) |
| forecast-aware | 62 (42 to 83) | 358 (296 to 418) | 79 (62 to 96) | 310 (251 to 370) | 0 (0 to 0) | 5 (2 to 9) |
| forecast-aware + fusion | 67 (46 to 83) | 369 (298 to 434) | 71 (50 to 88) | 342 (269 to 413) | 0 (0 to 0) | 19 (9 to 31) |
| hybrid (scout then track) | 58 (38 to 79) | 365 (297 to 429) | 71 (50 to 88) | 330 (261 to 395) | 0 (0 to 0) | 5 (2 to 8) |
| hybrid + region fusion | 62 (42 to 79) | 375 (314 to 433) | 71 (50 to 88) | 360 (295 to 420) | 0 (0 to 0) | 19 (9 to 30) |
| hybrid + anomaly fusion + age-aware | 42 (21 to 62) | 429 (368 to 482) | 71 (50 to 88) | 365 (299 to 426) | 0 (0 to 0) | 5 (1 to 10) |

False-negative rate = 100 - detected%. 'False alarm before leak' = the AI believed 3+ cells unsafe before any leak began.

## 2. Early warning (lead time)

Cell-level: for every cell that later became unsafe, did the AI (current belief or forecast, same forecaster for all methods) flag it BEFORE it was unsafe?

| Method | Cells warned early | Median lead time (min) | Cells warned but never unsafe (per run) |
|---|---|---|---|
| network_only | 26 of 514 (5%) | 90 | 0.96 |
| random | 22 of 514 (4%) | 80 | 0.54 |
| fixed | 29 of 514 (6%) | 60 | 1.25 |
| uncertainty | 9 of 514 (2%) | 60 | 0.17 |
| hazard | 24 of 514 (5%) | 60 | 1.00 |
| gated (existing WaterTwin-X) | 29 of 514 (6%) | 80 | 1.58 |
| forecast-aware | 35 of 514 (7%) | 60 | 1.79 |
| forecast-aware + fusion | 40 of 514 (8%) | 30 | 1.96 |
| hybrid (scout then track) | 35 of 514 (7%) | 60 | 1.38 |
| hybrid + region fusion | 42 of 514 (8%) | 50 | 2.58 |
| hybrid + anomaly fusion + age-aware | 22 of 514 (4%) | 60 | 1.04 |

## 3. Map accuracy

Error = mean absolute error / typical anomaly size, averaged over DO, pH and turbidity (lower is better). 'Polluted area' = only cells the plume has reached.

| Method | Whole-lake error | Polluted-area error | Region F1 (unsafe cells, higher is better) | Grab samples used |
|---|---|---|---|---|
| network_only | 0.0741 (0.0700 to 0.0781) | 0.223 (0.203 to 0.244) | 0.06 (0.01 to 0.13) | 0 |
| random | 0.0673 (0.0639 to 0.0709) | 0.206 (0.191 to 0.221) | 0.11 (0.05 to 0.19) | 36 |
| fixed | 0.0705 (0.0661 to 0.0747) | 0.212 (0.192 to 0.232) | 0.11 (0.04 to 0.19) | 36 |
| uncertainty | 0.0684 (0.0647 to 0.0722) | 0.213 (0.195 to 0.230) | 0.09 (0.04 to 0.14) | 36 |
| hazard | 0.0720 (0.0681 to 0.0761) | 0.222 (0.200 to 0.243) | 0.08 (0.03 to 0.14) | 36 |
| gated (existing WaterTwin-X) | 0.0684 (0.0647 to 0.0721) | 0.211 (0.192 to 0.230) | 0.15 (0.09 to 0.22) | 36 |
| forecast-aware | 0.0668 (0.0630 to 0.0709) | 0.198 (0.172 to 0.222) | 0.24 (0.14 to 0.33) | 36 |
| forecast-aware + fusion | 0.0743 (0.0693 to 0.0800) | 0.204 (0.179 to 0.229) | 0.21 (0.11 to 0.32) | 36 |
| hybrid (scout then track) | 0.0679 (0.0637 to 0.0721) | 0.202 (0.177 to 0.227) | 0.22 (0.13 to 0.33) | 36 |
| hybrid + region fusion | 0.0742 (0.0692 to 0.0796) | 0.204 (0.179 to 0.230) | 0.22 (0.12 to 0.32) | 36 |
| hybrid + anomaly fusion + age-aware | 0.0681 (0.0642 to 0.0719) | 0.204 (0.180 to 0.226) | 0.13 (0.05 to 0.24) | 36 |

## 4. Forecast accuracy (temporal), polluted area only

Error of the forecast made N minutes earlier, scored against what the lake actually did. Persistence = 'nothing changes'. Lower is better.

| Belief from | Forecaster | 30 min | 1 h | 3 h |
|---|---|---|---|---|
| gated (existing WaterTwin-X) | persistence | 0.221 (0.202 to 0.240) | 0.226 (0.209 to 0.245) | 0.249 (0.230 to 0.267) |
| gated (existing WaterTwin-X) | trend | 0.219 (0.202 to 0.238) | 0.226 (0.209 to 0.243) | 0.258 (0.239 to 0.274) |
| gated (existing WaterTwin-X) | transport | 0.226 (0.206 to 0.246) | 0.229 (0.208 to 0.249) | 0.245 (0.224 to 0.267) |
| gated (existing WaterTwin-X) | transport_src | 0.226 (0.206 to 0.246) | 0.228 (0.208 to 0.249) | 0.243 (0.222 to 0.265) |
| forecast-aware | persistence | 0.211 (0.187 to 0.233) | 0.217 (0.194 to 0.238) | 0.245 (0.226 to 0.265) |
| forecast-aware | trend | 0.210 (0.187 to 0.231) | 0.218 (0.199 to 0.238) | 0.258 (0.242 to 0.273) |
| forecast-aware | transport | 0.217 (0.194 to 0.241) | 0.222 (0.199 to 0.245) | 0.244 (0.221 to 0.264) |
| forecast-aware | transport_src | 0.216 (0.193 to 0.240) | 0.220 (0.196 to 0.243) | 0.241 (0.219 to 0.263) |
| forecast-aware + fusion | persistence | 0.215 (0.192 to 0.237) | 0.220 (0.199 to 0.242) | 0.247 (0.227 to 0.267) |
| forecast-aware + fusion | trend | 0.213 (0.191 to 0.236) | 0.222 (0.200 to 0.243) | 0.272 (0.255 to 0.289) |
| forecast-aware + fusion | transport | 0.219 (0.195 to 0.242) | 0.223 (0.200 to 0.246) | 0.244 (0.225 to 0.264) |
| forecast-aware + fusion | transport_src | 0.218 (0.195 to 0.242) | 0.223 (0.199 to 0.246) | 0.243 (0.223 to 0.264) |

## 5. Paired differences (same seeds; delay to first unsafe reading, minutes; negative = faster)

| Comparison | Mean difference (95% CI) |
|---|---|
| forecast-aware vs random | 61 (-6 to 124) |
| forecast-aware vs gated (existing WaterTwin-X) | -6 (-15 to 0) |
| forecast-aware vs uncertainty | 71 (20 to 128) |
| forecast-aware vs fixed | -51 (-116 to 19) |
| gated (existing WaterTwin-X) vs random | 67 (1 to 131) |

### Paired differences, region alarm delay (min, negative = faster) and region F1 (positive = better)

| Comparison | Delay difference | F1 difference |
|---|---|---|
| forecast-aware vs gated (existing WaterTwin-X) | -6 (-50 to 25) | 0.086 (0.035 to 0.145) |
| forecast-aware + fusion vs gated (existing WaterTwin-X) | 5 (-50 to 58) | 0.062 (-0.021 to 0.148) |
| forecast-aware vs random | -80 (-147 to -18) | 0.129 (0.033 to 0.222) |
| forecast-aware + fusion vs random | -69 (-143 to -3) | 0.106 (0.004 to 0.213) |
| forecast-aware + fusion vs uncertainty | -40 (-81 to -5) | 0.127 (0.054 to 0.205) |

## How to read this honestly
- Single simulated lake, one leak per run, 24 seeds. Not a field result.
- The forecaster assumes a flow that is deliberately different from the lake's real flow, so it is not graded on its own physics.
- A forecast needs an observed anomaly first. If no sensor or grab sample touches the plume, no method can warn early: that case is counted as a miss, not hidden.
- Any method that does not beat random or the existing WaterTwin-X on a metric is shown as it is. Earlier results (random vs hazard-first, real CPCB data) are unchanged and remain in the other reports.
