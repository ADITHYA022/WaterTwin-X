# Early-warning check: temperature + nutrients (simulated)

| Sensors/tick | Mode | Runs (bloom / no-bloom seasons) | Rule | Bloom warned before it crossed alert | Mean lead (ticks) | Missed | False alarms (no-bloom seasons) |
|---|---|---|---|---|---|---|---|
| 2 | Random | 9 / 11 | chlorophyll only | 0/9 | -10.5 | 7/9 | 0/11 |
| 2 | Random | 9 / 11 | with temp + nutrients | 0/9 | -10.5 | 7/9 | 0/11 |
| 2 | Hazard-first | 9 / 11 | chlorophyll only | 0/9 | -2.5 | 7/9 | 0/11 |
| 2 | Hazard-first | 9 / 11 | with temp + nutrients | 5/9 | -0.1 | 1/9 | 4/11 |

Lead is measured over bloom seasons where the twin warned at all; 'missed' = never warned within 36 ticks.