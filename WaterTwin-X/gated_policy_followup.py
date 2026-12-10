"""Follow-up: tighter hazard gates + a hazard-discovery metric.
Metrics per policy (60 seeds, 20 measurements):
  error        - final held-out map error (as before)
  alerts_found - how many of the stations with true DO < 4.0 mg/L were measured
  risk_found   - sum of pop*eco weight of the true low-DO stations measured (exposure-weighted)
Run: python3 gated_policy_followup.py
"""
import json, os, numpy as np
import research_formulation as rf
import gated_policy_ablation as ga

POL = ["random", "uncertainty", "hazard", "additive", "gated_10", "gated_15", "gated_30"]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gated_policy_followup_report.md")

def run(coords, fields, pop, eco, policy, seed):
    rng = np.random.default_rng(seed); n = len(coords)
    known = list(rng.choice(np.arange(n), size=rf.N_INITIAL, replace=False)); last = known[-1]
    def fit():
        gd, gp = rf.fit_gp(coords, known, fields["do"]), rf.fit_gp(coords, known, fields["ph"])
        md, sd = gd.predict(coords, return_std=True); mp, sp = gp.predict(coords, return_std=True)
        return gd, md, sd, mp, sp
    gd, md, sd, mp, sp = fit()
    for _ in range(min(rf.N_STEPS, n - rf.N_INITIAL)):
        rem = [i for i in range(n) if i not in known]
        idx = ga.choose(policy, coords, known, last, gd, md, sd, sp, pop, eco, fields, rng, rem)
        known.append(idx); last = idx
        gd, md, sd, mp, sp = fit()
    err = (rf.held_out_error(md, fields["do"], known) / 6.0 + rf.held_out_error(mp, fields["ph"], known) / 1.5) / 2.0
    bad = np.argsort(fields["do"])[:5]   # the 5 worst-DO stations (real data has none below 4.0 mg/L)
    found = [i for i in bad if i in known]
    w = pop * eco + pop + eco
    return err, len(found), float(sum(w[i] for i in found)), len(bad), float(w[bad].sum())

def main():
    coords, fields, lb, ob = rf.build_coords_and_fields()
    pop, eco = rf.build_hazard_context_maps(coords, lb, ob)
    res = {p: [] for p in POL}
    for t in range(60):
        for p in POL:
            res[p].append(run(coords, fields, pop, eco, p, 1000 + t))
    nbad = res["random"][0][3]
    L = ["# Tighter gates + hazard-discovery metric", "",
         f"60 seeds, 20 measurements each. the target set is the {nbad} lowest-DO stations of {len(coords)} (the real data has none below {rf.DO_CRITICAL_THRESHOLD} mg/L, so a hard threshold would be empty). "
         "Some may already be among the 5 random starting stations.", "",
         "| Policy | Map error | Worst-5 DO stations found (of 5) | Exposure-weighted risk found (% of total) |", "|---|---|---|---|"]
    for p in POL:
        a = np.array(res[p])
        e = rf.mean_se(a[:, 0]); f = rf.mean_se(a[:, 1]); r = rf.mean_se(100 * a[:, 2] / a[:, 4])
        L.append(f"| {ga.LABELS.get(p, p.replace('_',' ').title()) if p in ga.LABELS else 'WaterTwin-X gated (top '+p.split('_')[1]+'% hazard)'} "
                 f"| {e[0]:.4f} +/- {e[1]:.4f} | {f[0]:.2f} +/- {f[1]:.2f} | {r[0]:.1f} +/- {r[1]:.1f} |")
    L += ["", "## Paired vs hazard-only (map error)", ""]
    h = np.array(res["hazard"])[:, 0]
    for p in POL:
        if p == "hazard": continue
        d = np.array(res[p])[:, 0] - h; se = d.std(ddof=1) / np.sqrt(len(d))
        v = "better" if d.mean() + 1.96*se < 0 else "worse" if d.mean() - 1.96*se > 0 else "no clear difference"
        L.append(f"- {p}: {d.mean():+.4f} (95% CI +/- {1.96*se:.4f}) -> {v}")
    open(OUT, "w").write("\n".join(L)); print("\n".join(L))
main()
