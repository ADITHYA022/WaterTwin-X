"""
eval_sensors.py - SENSOR BUDGET AND PLACEMENT STUDY.
How many fixed sensors does the lake need, and where should they go? The AI is the forecast-aware WaterTwin-X in every run
(1 grab sample per 20 min), the leaks and weather are exactly the ones used in eval_forecast.py (same `scenario(seed)`).
Placements:  spread  = farthest-point spread over the lake (no prior knowledge)
             random  = random water cells (averaged over seeds)
             risk    = about 60% of sensors along the west shore (where industry and drains are expected) + the rest spread
                       (uses prior knowledge of risk areas; a design option, not a free lunch)
usage: python3 eval_sensors.py run <first_seed> <last_seed> | report
"""
import sys, os, json, glob, warnings
warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_forecast as EF
from lake import VirtualLake

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_raw", "sensor_study")
NS = [3, 5, 10, 20]
PLACEMENTS = ["spread", "random", "risk"]
NOISE = {"do": 0.15, "ph": 0.05, "turbidity": 1.0, "temp": 0.1}


def cells_of(mask):
    return [(c / 14.0, r / 14.0) for r in range(15) for c in range(15) if mask[r, c]]


def spread(pts, n, first=None):
    chosen = [first or min(pts, key=lambda p: (p[0] - 0.5) ** 2 + (p[1] - 0.5) ** 2)]
    while len(chosen) < n:
        chosen.append(max(pts, key=lambda p: min((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 for q in chosen)))
    return chosen


def place(kind, n, seed):
    mask = VirtualLake(seed=seed).mask; pts = cells_of(mask)
    if kind == "spread":
        sel = spread(pts, n)
    elif kind == "random":
        r = np.random.default_rng(seed + 5); sel = [pts[i] for i in r.choice(len(pts), n, replace=False)]
    else:
        west = sorted([p for p in pts if p[0] <= 0.3], key=lambda p: p[1]); k = max(1, int(round(0.6 * n)))
        sel = [west[int(round(i * (len(west) - 1) / max(1, k - 1)))] for i in range(k)] if k > 1 else [west[len(west) // 2]]
        rest = [p for p in pts if p not in sel]
        while len(sel) < n:
            sel.append(max(rest, key=lambda p: min((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 for q in sel)))
    return [{"id": "S%d" % i, "x": float(x), "y": float(y), "parameters": ["do", "ph", "turbidity", "temp"], "interval_min": 5, "active": True,
             "noise": NOISE, "dropout_prob": 0.02, "offline": []} for i, (x, y) in enumerate(sel)]


def _job(a):
    seed, n, kind = a
    f = os.path.join(OUT, "s%d_n%d_%s.json" % (seed, n, kind))
    if os.path.exists(f):
        return
    r = EF.run_one(seed, "forecast-aware", 36, extra={"sensors_cfg": place(kind, n, seed)})
    r["n_sensors"], r["placement"] = n, kind
    json.dump(r, open(f, "w")); print("done", seed, n, kind, flush=True)


def run(a, b):
    from multiprocessing import Pool
    os.makedirs(OUT, exist_ok=True)
    with Pool(2) as pool:
        list(pool.imap_unordered(_job, [(s, n, k) for s in range(a, b + 1) for n in NS for k in PLACEMENTS]))


def report():
    rows = [json.load(open(f)) for f in glob.glob(os.path.join(OUT, "*.json"))]
    allseeds = sorted({r["seed"] for r in rows})
    by = {(r["n_sensors"], r["placement"], r["seed"]): r for r in rows}
    seeds = [x for x in allseeds if all((n, k, x) in by for n in NS for k in PLACEMENTS)]   # only seeds finished for every setting, so rows are comparable
    cap = lambda r: 36 * 20.0 - r["t0"]
    out = ["# Sensor budget and placement study", "",
           "Forecast-aware WaterTwin-X, 1 grab sample per 20 min, simulated lake, one leak per run (same leaks as the main comparison). Seeds: %d (%d-%d). Mean with bootstrap 95%% interval." % (len(seeds), min(seeds), max(seeds)), "",
           "Placements: **spread** = farthest-point spread (no prior knowledge); **random** = random water cells; **risk** = ~60% of sensors along the west shore (uses prior knowledge of where leaks are likely, which also matches where this study puts its leaks, so it is favourable to this option).", "",
           "| Sensors | Placement | Detected (region alarm) | Delay, misses = max (min) | Region F1 | Whole-lake error | Polluted-area error |", "|---|---|---|---|---|---|---|"]
    for n in NS:
        for k in PLACEMENTS:
            rs = [by[(n, k, s)] for s in seeds if (n, k, s) in by]
            if not rs:
                continue
            g = lambda f: EF._ci([f(r) for r in rs])
            out.append("| %d | %s | %s | %s | %s | %s | %s |" % (n, k, EF._fmt(g(lambda r: 1.0 if r["detected"] else 0.0), True, 0),
                       EF._fmt(g(lambda r: r["detect_delay_min"] if r["detected"] else cap(r)), d=0), EF._fmt(g(lambda r: r["region_f1"]), d=2),
                       EF._fmt(g(lambda r: r["spatial_err_post"]), d=4), EF._fmt(g(lambda r: r["polluted_area_err"]), d=3)))
    out += ["", "Read it as: how much does each extra sensor buy, and does placement matter more than count? Differences inside the intervals are not evidence. Simulated lake only.", ""]
    open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sensor_budget_study.md"), "w").write("\n".join(out)); print("\n".join(out))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]), int(sys.argv[3]))
    else:
        report()
