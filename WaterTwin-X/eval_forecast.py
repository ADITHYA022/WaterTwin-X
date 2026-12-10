"""
eval_forecast.py - fair, repeatable comparison of sampling methods on the time-evolving virtual lake.

Every method gets: the SAME lake, the SAME leak, the SAME fixed sensor network (same noise draws) and the SAME
adaptive budget (1 grab sample per 20-minute tick). Only the rule for choosing the grab-sample location differs.
`network_only` (no grab samples at all) is included as the floor.

usage:  python3 eval_forecast.py run <first_seed> <last_seed> [ticks]     (resumable; writes results_raw/forecast_eval/)
        python3 eval_forecast.py report                                   (aggregates -> forecast_eval_report.md)
"""
import sys, os, json, warnings
warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import Pipeline, PollutionSource, ALARM_CELLS
from forecast import HORIZONS

OUT = os.environ.get("EVAL_OUT") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_raw", "forecast_eval")
CONFIGS = {   # name -> Pipeline kwargs
    "network_only": dict(policy="gated", budget=0),
    "random": dict(policy="random"),
    "fixed": dict(policy="fixed"),
    "uncertainty": dict(policy="uncertainty"),
    "hazard": dict(policy="hazard"),
    "gated (existing WaterTwin-X)": dict(policy="gated"),
    "forecast-aware": dict(policy="forecast"),
    "forecast-aware + fusion": dict(policy="forecast", fusion=True),
    # ---- v2 variants (tuned on dev seeds only)
    "hybrid (scout then track)": dict(policy="hybrid"),
    "hybrid + region fusion": dict(policy="hybrid", fusion="region"),   # "plume-focus" mode
    "hybrid + region fusion + age-aware": dict(policy="hybrid", fusion="region", age_sigma=0.02),
    "hybrid + region fusion v2": dict(policy="hybrid", fusion="region2"),
    "hybrid + anomaly fusion": dict(policy="hybrid", fusion="anomaly"),
    "hybrid + anomaly fusion + age-aware": dict(policy="hybrid", fusion="anomaly", age_sigma=0.02),
}
if os.environ.get("EVAL_CONFIGS"):
    CONFIGS = {k: v for k, v in CONFIGS.items() if k in os.environ["EVAL_CONFIGS"].split("|")}


def scenario(seed):
    """The leak depends only on the seed, so every method faces exactly the same event."""
    r = np.random.default_rng(seed * 7919 + 13)
    kind = ["acid", "sewage", "silt"][int(r.integers(3))]
    from lake import VirtualLake
    mask = VirtualLake(seed=seed).mask
    while True:
        x, y = float(r.uniform(0.05, 0.25)), float(r.uniform(0.2, 0.8))
        if mask[int(round(y * 14)), int(round(x * 14))]:
            break
    t0 = 180.0 + 20 * int(r.integers(0, 4))
    weather = {"temp_c": float(r.uniform(26, 34)), "wind_ms": float(r.uniform(2, 5)), "wind_dir_deg": float(r.uniform(0, 360)), "rain_mm": 0.0}
    return weather, PollutionSource("leak", kind, x, y, rate=float(r.uniform(0.8, 1.2)), start_min=t0, end_min=t0 + 360), kind, t0


def run_one(seed, name, ticks=36, extra=None):
    weather, src, kind, t0 = scenario(seed)
    p = Pipeline(seed=seed, weather=weather, sources=[src], **{**CONFIGS.get(name, {}), **(extra or {})})
    for _ in range(ticks):
        p.tick()
    L = p.log
    pre = [l for l in L if l["t_min"] < t0]; post = [l for l in L if l["t_min"] >= t0]
    fp_pre = any(l["belief_unsafe"] >= ALARM_CELLS for l in pre)
    det = next((l for l in post if l["belief_unsafe"] >= ALARM_CELLS and (l["iou"] or 0) > 0), None)
    ev = [l for l in post if l["truth_unsafe"] > 0]
    inter_fp = []
    for l in ev:
        T, B, f1 = l["truth_unsafe"], l["belief_unsafe"], l["f1"] or 0.0
        inter = f1 * (T + B) / 2.0; inter_fp.append((B - inter, B))
    bad_post = [(t, src) for t, src in p.bad_reads if t >= t0]
    fb = bad_post[0] if bad_post else None
    fu, fw = p.first_unsafe, p.first_warned
    cells = ~np.isnan(fu)
    lead = (fu - fw)[cells]; warned = ~np.isnan(fw[cells])
    early = warned & (lead > 0)
    wrong = (~np.isnan(fw)) & np.isnan(fu)                 # warned but never became unsafe
    res = {"seed": seed, "config": name, "kind": kind, "t0": t0, "detected": det is not None,
           "detect_delay_min": None if det is None else det["t_min"] - t0,
           "adaptive_meas_at_detect": None if det is None else det["measurements"],
           "fp_before_event": bool(fp_pre),
           "first_bad_reading_delay_min": None if fb is None else fb[0] - t0, "first_bad_reading_by": None if fb is None else fb[1],
           "bad_reading_before_event": any(t < t0 for t, _ in p.bad_reads),
           "fp_cell_share": (sum(a for a, b in inter_fp) / max(1, sum(b for a, b in inter_fp))) if inter_fp else None,
           "region_f1": float(np.mean([l["f1"] for l in ev if l["f1"] is not None])) if ev else None,
           "spatial_err_post": float(np.mean([l["spatial_error"] for l in post])),
           "polluted_area_err": float(np.mean(p.reg_err)) if p.reg_err else None,
           "cells_became_unsafe": int(cells.sum()), "cells_warned_early": int(early.sum()),
           "lead_times_min": [float(x) for x in lead[early]], "cells_warned_late_or_never": int(cells.sum() - early.sum()),
           "never_unsafe_but_warned": int(wrong.sum()),
           "fc_err": {m: {str(h): (float(np.mean(v)) if v else None) for h, v in d.items()} for m, d in p.fc_err.items()},
           "fc_err_region": {m: {str(h): (float(np.mean(v)) if v else None) for h, v in d.items()} for m, d in p.fc_err_reg.items()}}
    return res


def _job(a):
    seed, name, ticks = a
    f = os.path.join(OUT, "s%d_%s.json" % (seed, name.replace(" ", "_").replace("(", "").replace(")", "").replace("+", "p")))
    if os.path.exists(f):
        return f
    r = run_one(seed, name, ticks)
    json.dump(r, open(f, "w"))
    print("done", seed, name, flush=True)
    return f


def run(a, b, ticks):
    from multiprocessing import Pool
    os.makedirs(OUT, exist_ok=True)
    jobs = [(s, n, ticks) for s in range(a, b + 1) for n in CONFIGS]
    with Pool(2) as pool:
        for _ in pool.imap_unordered(_job, jobs):
            pass


def _load():
    import glob
    rows = [json.load(open(f)) for f in glob.glob(os.path.join(OUT, "*.json"))]
    by = {}
    for r in rows:
        by.setdefault(r["config"], {})[r["seed"]] = r
    return by


def _ci(x, rng=np.random.default_rng(0)):
    x = np.array([v for v in x if v is not None], float)
    if len(x) == 0:
        return None
    bs = [rng.choice(x, len(x)).mean() for _ in range(2000)]
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(x)


def _fmt(t, pct=False, d=2):
    if t is None:
        return "n/a"
    m, lo, hi, n = t
    k = 100 if pct else 1
    return ("%." + str(d) + "f (%." + str(d) + "f to %." + str(d) + "f)") % (m * k, lo * k, hi * k)


def report(ticks=36):
    by = _load(); names = [n for n in CONFIGS if n in by]
    seeds = sorted(set.intersection(*[set(by[n]) for n in names])) if names else []
    out = ["# Forecast-aware sampling: comparison on the time-evolving virtual lake", "",
           "All numbers come from `eval_forecast.py` on a **simulated** lake (one leak per run: acid, sewage or silt, random position on the west shore, random wind, 6 hours of leaking, 12 hours simulated).",
           "Seeds used: %d (%s). Every method gets the same lake, same leak, same 5 fixed sensors and the same budget (1 grab sample per 20 min); `network_only` gets none." % (len(seeds), ", ".join(map(str, seeds))),
           "Values are means with a bootstrap 95% interval over seeds. Misses are counted at the full window (a run that never detects scores the maximum delay), so the delay is not flattered by skipping failures.", ""]
    def cap(r):
        return ticks * 20.0 - r["t0"]
    def col(n, f):
        return [f(by[n][s]) for s in seeds]
    hdr = "| Method | Detected (region alarm) | Delay, misses = max (min) | First unsafe reading found | Delay to first unsafe reading (min) | False alarm before leak | Wrong share of believed-unsafe cells |"
    out += ["## 1. Detecting the leak", "", hdr, "|---|---|---|---|---|---|---|"]
    for n in names:
        out.append("| %s | %s | %s | %s | %s | %s | %s |" % (n,
            _fmt(_ci(col(n, lambda r: 1.0 if r["detected"] else 0.0)), True, 0),
            _fmt(_ci(col(n, lambda r: r["detect_delay_min"] if r["detected"] else cap(r))), d=0),
            _fmt(_ci(col(n, lambda r: 1.0 if r["first_bad_reading_delay_min"] is not None else 0.0)), True, 0),
            _fmt(_ci(col(n, lambda r: r["first_bad_reading_delay_min"] if r["first_bad_reading_delay_min"] is not None else cap(r))), d=0),
            _fmt(_ci(col(n, lambda r: 1.0 if r["fp_before_event"] else 0.0)), True, 0),
            _fmt(_ci(col(n, lambda r: r["fp_cell_share"])), True, 0)))
    out += ["", "False-negative rate = 100 - detected%. 'False alarm before leak' = the AI believed 3+ cells unsafe before any leak began.", ""]
    out += ["## 2. Early warning (lead time)", "", "Cell-level: for every cell that later became unsafe, did the AI (current belief or forecast, same forecaster for all methods) flag it BEFORE it was unsafe?", "",
            "| Method | Cells warned early | Median lead time (min) | Cells warned but never unsafe (per run) |", "|---|---|---|---|"]
    for n in names:
        tot = sum(by[n][s]["cells_became_unsafe"] for s in seeds); early = sum(by[n][s]["cells_warned_early"] for s in seeds)
        leads = [x for s in seeds for x in by[n][s]["lead_times_min"]]
        out.append("| %s | %d of %d (%.0f%%) | %s | %.2f |" % (n, early, tot, 100.0 * early / max(1, tot), ("%.0f" % np.median(leads)) if leads else "n/a", np.mean([by[n][s]["never_unsafe_but_warned"] for s in seeds])))
    out += ["", "## 3. Map accuracy", "", "Error = mean absolute error / typical anomaly size, averaged over DO, pH and turbidity (lower is better). 'Polluted area' = only cells the plume has reached.", "",
            "| Method | Whole-lake error | Polluted-area error | Region F1 (unsafe cells, higher is better) | Grab samples used |", "|---|---|---|---|---|"]
    for n in names:
        out.append("| %s | %s | %s | %s | %d |" % (n, _fmt(_ci(col(n, lambda r: r["spatial_err_post"])), d=4), _fmt(_ci(col(n, lambda r: r["polluted_area_err"])), d=3), _fmt(_ci(col(n, lambda r: r["region_f1"])), d=2), 0 if n == "network_only" else ticks))
    out += ["", "## 4. Forecast accuracy (temporal), polluted area only", "", "Error of the forecast made N minutes earlier, scored against what the lake actually did. Persistence = 'nothing changes'. Lower is better.", "",
            "| Belief from | Forecaster | 30 min | 1 h | 3 h |", "|---|---|---|---|---|"]
    for n in [x for x in ("gated (existing WaterTwin-X)", "forecast-aware", "forecast-aware + fusion") if x in by]:
        for m in ("persistence", "trend", "transport", "transport_src"):
            vals = [_fmt(_ci(col(n, lambda r, h=h, m=m: r["fc_err_region"][m][str(h)])), d=3) for h in HORIZONS]
            out.append("| %s | %s | %s |" % (n, m, " | ".join(vals)))
    out += ["", "## 5. Paired differences (same seeds; delay to first unsafe reading, minutes; negative = faster)", "", "| Comparison | Mean difference (95% CI) |", "|---|---|"]
    def dl(r): return r["first_bad_reading_delay_min"] if r["first_bad_reading_delay_min"] is not None else cap(r)
    for a, b in [("forecast-aware", "random"), ("forecast-aware", "gated (existing WaterTwin-X)"), ("forecast-aware", "uncertainty"), ("forecast-aware", "fixed"), ("gated (existing WaterTwin-X)", "random")]:
        if a in by and b in by:
            out.append("| %s vs %s | %s |" % (a, b, _fmt(_ci([dl(by[a][s]) - dl(by[b][s]) for s in seeds]), d=0)))
    def da(r): return r["detect_delay_min"] if r["detected"] else cap(r)
    out += ["", "### Paired differences, region alarm delay (min, negative = faster) and region F1 (positive = better)", "", "| Comparison | Delay difference | F1 difference |", "|---|---|---|"]
    for a_, b_ in [("forecast-aware", "gated (existing WaterTwin-X)"), ("forecast-aware + fusion", "gated (existing WaterTwin-X)"), ("forecast-aware", "random"), ("forecast-aware + fusion", "random"), ("forecast-aware + fusion", "uncertainty")]:
        if a_ in by and b_ in by:
            out.append("| %s vs %s | %s | %s |" % (a_, b_, _fmt(_ci([da(by[a_][s]) - da(by[b_][s]) for s in seeds]), d=0), _fmt(_ci([(by[a_][s]["region_f1"] or 0) - (by[b_][s]["region_f1"] or 0) for s in seeds]), d=3)))
    out += ["", "## How to read this honestly", "- Single simulated lake, one leak per run, %d seeds. Not a field result." % len(seeds),
            "- The forecaster assumes a flow that is deliberately different from the lake's real flow, so it is not graded on its own physics.",
            "- A forecast needs an observed anomaly first. If no sensor or grab sample touches the plume, no method can warn early: that case is counted as a miss, not hidden.",
            "- Any method that does not beat random or the existing WaterTwin-X on a metric is shown as it is. Earlier results (random vs hazard-first, real CPCB data) are unchanged and remain in the other reports.", ""]
    open(os.environ.get("EVAL_REPORT") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "forecast_eval_report.md"), "w").write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 36)
    elif sys.argv[1] == "report":
        report()
