"""Time-simulation check: gated vs balanced vs random over 40 ticks (1 sensor per tick).
Metrics, averaged over seeds:
  mean error      - average whole-map error against the live truth over the run
  detection delay - ticks from an event's start until a sensor first reads that parameter out of range
                    (missed = counted as the full run length, 40)
  unsafe coverage - average share of currently-unsafe cells whose latest reading is already flagged unsafe
Run: python3 engine_temporal_check.py [seeds]"""
import sys, warnings, numpy as np
warnings.filterwarnings("ignore")
import engine
S = int(sys.argv[1]) if len(sys.argv) > 1 else 20
T = 40
MODES = [("Random", "blend", "random"), ("Balanced", "blend", "priority"), ("Hazard-first", "gated", "priority")]
def out_of_range(cfg, v):
    return (cfg["alert_low"] is not None and v < cfg["alert_low"]) or (cfg["alert_high"] is not None and v > cfg["alert_high"])
R = {m[0]: {"err": [], "delay": {"do": [], "ph": [], "turbidity": []}, "cov": []} for m in MODES}
for sd in range(S):
    for label, pol, meth in MODES:
        tw = engine.WaterTwin(seed=500 + sd, policy=pol, temporal=True)
        errs, covs, first = [], [], {}
        for _ in range(T):
            tick = tw.t
            i = tw.step(meth)
            if i is None: break
            for n, cfg in engine.PARAMS.items():
                t0 = engine.EVENT_SCHEDULE[n][0]
                if n not in first and tick >= t0 and out_of_range(cfg, tw.obs[n][int(i)]):
                    first[n] = tick - t0
            errs.append(tw.total_error())
            tot = hit = 0
            for n, cfg in engine.PARAMS.items():
                tf = tw.true_fields[n]
                for j in range(engine.GRID_N * engine.GRID_N):
                    r, c = divmod(j, engine.GRID_N)
                    if out_of_range(cfg, tf[r, c]):
                        tot += 1
                        if j in tw.obs[n] and out_of_range(cfg, tw.obs[n][j]): hit += 1
            if tot: covs.append(hit / tot)
        R[label]["err"].append(np.mean(errs)); R[label]["cov"].append(np.mean(covs) if covs else 0)
        for n in engine.PARAMS: R[label]["delay"][n].append(first.get(n, T))
se = lambda a: np.std(a, ddof=1) / np.sqrt(len(a))
L = [f"{S} seeds, {T} ticks, 1 sensor per tick.", "", "| Mode | Mean map error | Detection delay DO / pH / turbidity (ticks) | Unsafe-cell coverage |", "|---|---|---|---|"]
for label, _, _ in MODES:
    d = R[label]["delay"]
    L.append(f"| {label} | {np.mean(R[label]['err']):.4f} +/- {se(R[label]['err']):.4f} | "
             + " / ".join(f"{np.mean(d[n]):.1f}" for n in engine.PARAMS)
             + f" | {100*np.mean(R[label]['cov']):.1f}% +/- {100*se(R[label]['cov']):.1f} |")
open("temporal_check_report.md", "w").write("# Time-simulation check\n\n" + "\n".join(L)); print("\n".join(L))
