"""How fast does each sampling mode reach truly unsafe water on the simulated lake?
Per seed: sensors needed until the 1st and the 3rd truly-unsafe cell have been measured
(cap = 40; a seed that never gets there counts as 40, so this is a conservative mean).
Seeds whose random starting sensors already hit unsafe water are skipped (same for every mode).
Run: python3 engine_discovery_speed.py [seeds]"""
import sys, warnings, numpy as np
warnings.filterwarnings("ignore")
import engine
CAP = 40
S = int(sys.argv[1]) if len(sys.argv) > 1 else 40
MODES = [("Random", "blend", "random"), ("Balanced (old score)", "blend", "priority"), ("Hazard-first (20% gate)", "gated", "priority")]
def unsafe(t):
    out = set()
    for n, cfg in engine.PARAMS.items():
        f = t.true_fields[n].ravel()
        if cfg["alert_low"] is not None: out |= set(np.nonzero(f < cfg["alert_low"])[0].tolist())
        if cfg["alert_high"] is not None: out |= set(np.nonzero(f > cfg["alert_high"])[0].tolist())
    return out
res = {m[0]: {"first": [], "third": []} for m in MODES}
used = 0
for sd in range(S):
    seed = 300 + sd
    probe = engine.WaterTwin(seed=seed)
    bad = unsafe(probe)
    if bad & set(probe.known_idx): continue
    used += 1
    for label, pol, meth in MODES:
        t = engine.WaterTwin(seed=seed, policy=pol)
        found, first, third = 0, CAP, CAP
        for step in range(1, CAP + 1):
            i = t.step(meth)
            if i is None: break
            if i in bad:
                found += 1
                if found == 1: first = step
                if found == 3: third = step; break
        res[label]["first"].append(first); res[label]["third"].append(third)
print(f"{used} seeds used (of {S})\n")
L = ["| Mode | Sensors to 1st unsafe cell | Sensors to 3rd unsafe cell |", "|---|---|---|"]
for label, _, _ in MODES:
    f, th = np.array(res[label]["first"]), np.array(res[label]["third"])
    se = lambda a: a.std(ddof=1) / np.sqrt(len(a))
    L.append(f"| {label} | {f.mean():.1f} +/- {se(f):.1f} | {th.mean():.1f} +/- {se(th):.1f} |")
rf, hf = np.array(res["Random"]["third"]), np.array(res["Hazard-first (20% gate)"]["third"])
d = hf - rf; ci = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
bf = np.array(res["Balanced (old score)"]["third"]); d2 = hf - bf; ci2 = 1.96 * d2.std(ddof=1) / np.sqrt(len(d2))
L += ["", f"Paired, 3rd unsafe cell: hazard-first minus random = {d.mean():+.1f} sensors (95% CI +/- {ci:.1f}); minus balanced = {d2.mean():+.1f} (+/- {ci2:.1f}). Negative = faster."]
open("discovery_speed_report.md", "w").write("# Discovery speed on the simulated lake\n\n" + "\n".join(L)); print("\n".join(L))
