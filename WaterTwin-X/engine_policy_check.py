"""Sanity A/B on the interactive lake: gated vs previous blend vs random.
Metrics after N steps: remaining map error, and how many truly-unsafe cells were measured."""
import sys, time, warnings, numpy as np
warnings.filterwarnings("ignore")
import engine
N, SEEDS = 15, int(sys.argv[1]) if len(sys.argv) > 1 else 6
def unsafe_cells(t):
    out = set()
    for n, cfg in engine.PARAMS.items():
        f = t.true_fields[n]
        if cfg["alert_low"] is not None: out |= {int(i) for i in np.nonzero(f.ravel() < cfg["alert_low"])[0]}
        if cfg["alert_high"] is not None: out |= {int(i) for i in np.nonzero(f.ravel() > cfg["alert_high"])[0]}
    return out
res = {"gated": [], "blend": [], "random": []}
t0 = time.time()
for sd in range(SEEDS):
    for pol in res:
        t = engine.WaterTwin(seed=20 + sd, policy="blend" if pol == "random" else pol)
        for _ in range(N): t.step("random" if pol == "random" else "priority")
        bad = unsafe_cells(t)
        res[pol].append((t.total_error(), len(bad & set(t.known_idx)), len(bad)))
    if time.time() - t0 > 250: break
for pol, v in res.items():
    a = np.array(v); print(f"{pol:7s} error {a[:,0].mean():.4f} +/- {a[:,0].std(ddof=1)/np.sqrt(len(a)):.4f} | unsafe cells measured {a[:,1].mean():.2f} of {a[:,2].mean():.1f} | n={len(a)}")
