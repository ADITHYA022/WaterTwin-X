"""How many sensors per tick are needed to catch the short pH / turbidity events?
Usage: python3 sensor_count_study.py K START_SEED N_SEEDS   (run for K=1,2,3,5 then: python3 sensor_count_study.py report)
Per (K, mode): fraction of seeds where the event was measured out-of-range WHILE it was active
(start .. start+18 ticks), and mean map error. 30 ticks per run. Results accumulate in sensor_study.json."""
import sys, json, os, warnings, numpy as np
warnings.filterwarnings("ignore")
import engine
import glob
T = 30
MODES = [("Random", "blend", "random"), ("Balanced", "blend", "priority"), ("Hazard-first", "gated", "priority")]
WINDOW = engine.EVENT_RISE + engine.EVENT_HOLD + engine.EVENT_DECAY
def oor(cfg, v): return (cfg["alert_low"] is not None and v < cfg["alert_low"]) or (cfg["alert_high"] is not None and v > cfg["alert_high"])
def run(k, seeds, start=0):
    out = {m[0]: {"det": {n: [] for n in engine.PARAMS}, "err": []} for m in MODES}
    for sd in range(start, start + seeds):
        for label, pol, meth in MODES:
            tw = engine.WaterTwin(seed=700 + sd, policy=pol, temporal=True, sensors_per_tick=k)
            hit = set(); errs = []
            while tw.t < T:
                tick = tw.t; i = tw.step(meth)
                if i is None: break
                for n, cfg in engine.PARAMS.items():
                    t0 = engine.EVENT_SCHEDULE[n][0]
                    if t0 <= tick < t0 + WINDOW and oor(cfg, tw.obs[n][int(i)]): hit.add(n)
                errs.append(tw.total_error())
            for n in engine.PARAMS: out[label]["det"][n].append(n in hit)
            out[label]["err"].append(float(np.mean(errs)))
    return out
if sys.argv[1] == "report":
    d = {}
    for f in sorted(glob.glob("results_raw/sensor_study_v2_k*_s*.json")):
        for k, modes in json.load(open(f)).items():
            if k not in d: d[k] = {m: {"det": {p: [] for p in engine.PARAMS}, "err": []} for m in modes}
            for m, r in modes.items():
                d[k][m]["err"] += r["err"]
                for p in engine.PARAMS: d[k][m]["det"][p] += r["det"][p]
    L = ["| Sensors per tick | Seeds | Mode | Oxygen caught | pH caught | Turbidity caught | Map error |", "|---|---|---|---|---|---|---|"]
    for k in sorted(d, key=int):
        for label, _, _ in MODES:
            r = d[k][label]; pc = lambda n: f"{100*np.mean(r['det'][n]):.0f}%"
            L.append(f"| {k} | {len(r['err'])} | {label} | {pc('do')} | {pc('ph')} | {pc('turbidity')} | {np.mean(r['err']):.3f} |")
    L += ["", f"'caught' = a sensor read that parameter out of range while its event was active."]
    open("sensor_study_report.md", "w").write("# Sensors-per-tick study\n\n" + "\n".join(L)); print("\n".join(L))
else:
    k = int(sys.argv[1]); start = int(sys.argv[2]); seeds = int(sys.argv[3])
    json.dump({str(k): run(k, seeds, start)}, open(f"results_raw/sensor_study_v2_k{k}_s{start}.json", "w")); print("done k =", k, "seeds", start, "..", start + seeds)
