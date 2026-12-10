"""Does adding water temperature + nutrients give an EARLIER bloom warning than watching chlorophyll alone?
Same measurements, two warning rules applied to the same twin:
  chl-only        - warn only when predicted chlorophyll area crosses the alert line
  with indicators - also warn when predicted nutrients AND temperature are both past their watch lines
Per run (36 ticks, SIMULATED lake): 'bloom season' = true chlorophyll is over 25 ug/L across at least 2% of the lake. Both rules use the same 2% trigger.
  lead  = tick the true bloom crosses the line minus tick the twin first warns (positive = warned early)
  false alarm = twin warns in a season where no bloom ever forms
Usage: python3 hab_early_warning_check.py K START N     then:  python3 hab_early_warning_check.py report"""
import sys, json, glob, warnings, numpy as np
warnings.filterwarnings("ignore")
import engine
MODES = [("Random", "blend", "random"), ("Hazard-first", "gated", "priority")]
T = 36
def run(k, start, n):
    rows = []
    for sd in range(start, start + n):
        for label, pol, meth in MODES:
            tw = engine.WaterTwin(seed=1200 + sd, policy=pol, temporal=True, hab=True, sensors_per_tick=k)
            truth = None; warn = {"ind": None, "chl": None}
            while tw.t < T:
                if tw.step(meth) is None: break
                if truth is None and np.mean(tw.true_fields["chl"] > engine.HAB_PARAM["alert_high"]) >= 0.02: truth = tw.t
                for key, use in (("ind", True), ("chl", False)):
                    if warn[key] is None and tw.hab_summary(use)["level"] in ("early_warning", "warning"): warn[key] = tw.t
            rows.append({"mode": label, "k": k, "seed": sd, "warmth": tw.warmth, "truth": truth, "ind": warn["ind"], "chl": warn["chl"]})
    return rows
if sys.argv[1] == "report":
    rows = [r for f in sorted(glob.glob("results_raw/hab_ew_s*.json")) for r in json.load(open(f))]
    L = ["| Sensors/tick | Mode | Runs (bloom / no-bloom seasons) | Rule | Bloom warned before it crossed alert | Mean lead (ticks) | Missed | False alarms (no-bloom seasons) |", "|---|---|---|---|---|---|---|---|"]
    for k in sorted({r["k"] for r in rows}):
        for m in [x[0] for x in MODES]:
            sub = [r for r in rows if r["k"] == k and r["mode"] == m]
            if not sub: continue
            bl = [r for r in sub if r["truth"] is not None]; nb = [r for r in sub if r["truth"] is None]
            for key, name in (("chl", "chlorophyll only"), ("ind", "with temp + nutrients")):
                early = [r for r in bl if r[key] is not None and r[key] < r["truth"]]
                leads = [r["truth"] - r[key] for r in bl if r[key] is not None]
                missed = [r for r in bl if r[key] is None]
                fa = [r for r in nb if r[key] is not None]
                L.append(f"| {k} | {m} | {len(bl)} / {len(nb)} | {name} | {len(early)}/{len(bl)} | {np.mean(leads):+.1f} | {len(missed)}/{len(bl)} | {len(fa)}/{len(nb)} |" if leads else
                         f"| {k} | {m} | {len(bl)} / {len(nb)} | {name} | 0/{len(bl)} | n/a | {len(missed)}/{len(bl)} | {len(fa)}/{len(nb)} |")
    L += ["", "Lead is measured over bloom seasons where the twin warned at all; 'missed' = never warned within 36 ticks."]
    open("hab_early_warning_report.md", "w").write("# Early-warning check: temperature + nutrients (simulated)\n\n" + "\n".join(L)); print("\n".join(L))
else:
    k, start, n = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    json.dump(run(k, start, n), open(f"results_raw/hab_ew_s{k}_{start}.json", "w")); print("done", k, start, n)
