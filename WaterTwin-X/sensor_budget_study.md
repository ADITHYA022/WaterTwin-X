# Sensor budget and placement study

Forecast-aware WaterTwin-X, 1 grab sample per 20 min, simulated lake, one leak per run (same leaks as the main comparison). Seeds: 4 (57-60). Mean with bootstrap 95% interval.

Placements: **spread** = farthest-point spread (no prior knowledge); **random** = random water cells; **risk** = ~60%% of sensors along the west shore (uses prior knowledge of where leaks are likely, which also matches where this study puts its leaks, so it is favourable to this option).

| Sensors | Placement | Detected (region alarm) | Delay, misses = max (min) | Region F1 | Whole-lake error | Polluted-area error |
|---|---|---|---|---|---|---|
| 3 | spread | 75 (25 to 100) | 400 (320 to 480) | 0.21 (0.08 to 0.34) | 0.0642 (0.0536 to 0.0748) | 0.191 (0.155 to 0.229) |
| 3 | random | 75 (25 to 100) | 290 (150 to 430) | 0.33 (0.09 to 0.57) | 0.0634 (0.0491 to 0.0776) | 0.160 (0.107 to 0.206) |
| 3 | risk | 0 (0 to 0) | 520 (500 to 540) | 0.00 (0.00 to 0.00) | 0.0719 (0.0534 to 0.0905) | 0.224 (0.168 to 0.285) |
| 5 | spread | 50 (0 to 100) | 380 (230 to 520) | 0.22 (0.00 to 0.46) | 0.0652 (0.0486 to 0.0818) | 0.166 (0.114 to 0.219) |
| 5 | random | 75 (25 to 100) | 335 (205 to 460) | 0.26 (0.06 to 0.48) | 0.0620 (0.0538 to 0.0703) | 0.172 (0.150 to 0.194) |
| 5 | risk | 25 (0 to 75) | 460 (350 to 530) | 0.10 (0.00 to 0.29) | 0.0690 (0.0488 to 0.0891) | 0.210 (0.147 to 0.274) |
| 10 | spread | 100 (100 to 100) | 300 (190 to 400) | 0.36 (0.15 to 0.56) | 0.0596 (0.0446 to 0.0746) | 0.163 (0.104 to 0.223) |
| 10 | random | 100 (100 to 100) | 245 (160 to 335) | 0.44 (0.26 to 0.60) | 0.0559 (0.0456 to 0.0662) | 0.135 (0.121 to 0.147) |
| 10 | risk | 75 (25 to 100) | 380 (250 to 510) | 0.24 (0.06 to 0.43) | 0.0629 (0.0459 to 0.0798) | 0.178 (0.112 to 0.244) |
| 20 | spread | 50 (0 to 100) | 380 (230 to 520) | 0.25 (0.00 to 0.52) | 0.0578 (0.0394 to 0.0739) | 0.159 (0.102 to 0.216) |
| 20 | random | 75 (25 to 100) | 355 (240 to 460) | 0.35 (0.13 to 0.57) | 0.0532 (0.0431 to 0.0633) | 0.142 (0.105 to 0.179) |
| 20 | risk | 100 (100 to 100) | 120 (80 to 150) | 0.66 (0.60 to 0.73) | 0.0502 (0.0367 to 0.0638) | 0.103 (0.066 to 0.143) |

Read it as: how much does each extra sensor buy, and does placement matter more than count? Differences inside the intervals are not evidence. Simulated lake only.
