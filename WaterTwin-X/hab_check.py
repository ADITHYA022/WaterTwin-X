"""Algal-bloom layer check (SIMULATED lake): does hazard-first sampling catch the bloom earlier than random?
Bloom: chlorophyll-a rises from tick 12, builds over 8 ticks, holds 10, fades over 10; alert line 25 ug/L.
Metrics per mode over N seeds, 45 ticks:
  caught     - share of seeds where a sensor read chlorophyll above the alert line while the bloom was active
  lead time  - ticks between the bloom's start and the first such reading (not caught = full window of 28)
  area error - mean absolute error of the predicted chlorophyll map, averaged over the bloom window
  DO side-effect found - share of seeds where a sensor also saw bloom-linked low oxygen (DO < alert)
Usage: python3 hab_check.py SENSORS_PER_TICK START N      (writes hab_check_s{k}_{start}.json)
       python3 hab_check.py report"""
import sys, json, glob, warnings, numpy as np
warnings.filterwarnings("ignore")
import engine
MODES = [("Random", "blend", "random"), ("Balanced", "blend", "priority"), ("Hazard-first", "gated", "priority")]
T = 45; T0 = engine.EVENT_SCHEDULE["chl"][0]; WIN = sum(engine.EVENT_TIMING["chl"])
def run(k, start, n):
    out = {m[0]: {"caught": [], "lead": [], "area_err": [], "do_seen": []} for m in MODES}
    for sd in range(start, start + n):
        for label, pol, meth in MODES:
            tw = engine.WaterTwin(seed=900 + sd, policy=pol, temporal=True, sensors_per_tick=k, hab=True)
            first = None; do_seen = False; errs = []
            while tw.t < T:
                tick = tw.t; i = tw.step(meth)
                if i is None: break
                if T0 <= tick < T0 + WIN:
                    if tw.obs["chl"][int(i)] > engine.HAB_PARAM["alert_high"] and first is None: first = tick - T0
                    if tw.obs["do"][int(i)] < engine.PARAMS["do"]["alert_low"]: do_seen = True
                    errs.append(float(np.mean(np.abs(tw.pred["chl"] - tw.true_fields["chl"]))))
            out[label]["caught"].append(first is not None); out[label]["lead"].append(first if first is not None else WIN)
            out[label]["area_err"].append(float(np.mean(errs)) if errs else 0.0); out[label]["do_seen"].append(do_seen)
    return out
if sys.argv[1] == "report":
    d = {}
    for f in sorted(glob.glob("hab_check_s*.json")):
        for k, modes in json.load(open(f)).items():
            d.setdefault(k, {m: {x: [] for x in ("caught", "lead", "area_err", "do_seen")} for m in modes})
            for m, r in modes.items():
                for x in r: d[k][m][x] += r[x]
    se = lambda a: np.std(a, ddof=1) / np.sqrt(len(a)) if len(a) > 1 else 0
    L = ["| Sensors/tick | Seeds | Mode | Bloom caught | Ticks from bloom start to first alert reading | Chlorophyll map error | Low-oxygen side effect seen |", "|---|---|---|---|---|---|---|"]
    for k in sorted(d, key=int):
        for m in [x[0] for x in MODES]:
            r = d[k][m]
            L.append(f"| {k} | {len(r['lead'])} | {m} | {100*np.mean(r['caught']):.0f}% | {np.mean(r['lead']):.1f} +/- {se(r['lead']):.1f} | {np.mean(r['area_err']):.2f} +/- {se(r['area_err']):.2f} | {100*np.mean(r['do_seen']):.0f}% |")
    open("hab_check_report.md", "w").write("# Algal-bloom layer check (simulated)\n\n" + "\n".join(L)); print("\n".join(L))
else:
    k, start, n = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    json.dump({str(k): run(k, start, n)}, open(f"hab_check_s{k}_{start}.json", "w")); print("done", k, start, n)
