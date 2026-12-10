"""
WaterTwin-X - gated / multiplicative policy ablation.

Why this exists: in research_formulation.py the additive utility blend
(alpha*U + beta*ERR + gamma*HAZ + delta*IG - zeta*COST) ended up ~4% WORSE
than uncertainty-only on final map error. Additive blends let a high score on
one term mask a poor score on another. Two structural fixes are tested here:

  gated_30 / gated_50 : hazard acts as a GATE. Only the top 30% / 50% of cells
                        by hazard are candidates; inside that set, the pick is
                        the best blend of uncertainty, error-reduction,
                        info-gain, minus travel cost (hazard is not counted
                        twice).
  geometric           : multiplicative (weighted geometric mean) of the
                        normalised terms, so a cell must be decent on EVERY
                        term, not brilliant on one.

Compared against: random, uncertainty-only, hazard-only, additive WaterTwin-X.
Same data, same seeds, same error metric as research_formulation.py.

Run in stages (sandbox limit):  python3 gated_policy_ablation.py [trials_per_call]
Results accumulate in gated_ablation_checkpoint.json; the report is written to
gated_policy_report.md once all trials are done.
"""
import json, os, sys, time
import numpy as np

import research_formulation as rf
from research_formulation import (fit_gp, held_out_error, expected_error_reduction,
                                  info_gain_score, hazard_score, measurement_cost,
                                  _normalize, mean_se, N_INITIAL, N_STEPS, WEIGHTS)

POLICIES = ["random", "uncertainty", "hazard", "additive", "gated_30", "gated_50", "geometric"]
LABELS = {
    "random": "Random sampling",
    "uncertainty": "Uncertainty-only",
    "hazard": "Hazard-only",
    "additive": "WaterTwin-X additive (old)",
    "gated_30": "WaterTwin-X gated (top 30% hazard)",
    "gated_50": "WaterTwin-X gated (top 50% hazard)",
    "geometric": "WaterTwin-X geometric (multiplicative)",
}
N_TRIALS = 60
CKPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_raw", "gated_ablation_checkpoint.json")
REPORT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gated_policy_report.md")
FLOOR = 0.05


def choose(policy, coords, known_idx, last_idx, gp_do, mean_do, std_do, std_ph,
           pop, eco, fields, rng, remaining):
    if policy == "random":
        return int(rng.choice(remaining))
    u = np.maximum(_normalize(std_do), _normalize(std_ph))
    haz = _normalize(hazard_score(mean_do, std_do, pop, eco))
    if policy == "uncertainty":
        score = u
    elif policy == "hazard":
        score = haz
    else:
        err = _normalize(expected_error_reduction(gp_do, coords))
        g1 = fit_gp(coords, known_idx, fields["do"], length_scale=0.12, optimize=False)
        g2 = fit_gp(coords, known_idx, fields["do"], length_scale=0.55, optimize=False)
        m1, s1 = g1.predict(coords, return_std=True)
        m2, s2 = g2.predict(coords, return_std=True)
        ig = _normalize(info_gain_score(m1, s1, m2, s2))
        cost = _normalize(measurement_cost(coords, last_idx))
        if policy == "additive":
            score = (WEIGHTS["alpha"] * u + WEIGHTS["beta"] * err + WEIGHTS["gamma"] * haz
                     + WEIGHTS["delta"] * ig - WEIGHTS["zeta"] * cost)
        elif policy.startswith("gated"):
            frac = int(policy.split("_")[1]) / 100.0
            avail = np.array([i for i in range(len(coords)) if i not in known_idx])
            k = max(1, int(round(frac * len(avail))))
            gate = set(avail[np.argsort(-haz[avail])[:k]].tolist())
            blend = 0.35 * u + 0.30 * err + 0.35 * ig - 0.15 * cost
            score = np.array([blend[i] if i in gate else -1e8 for i in range(len(coords))])
        elif policy == "geometric":
            w = dict(u=0.25, err=0.25, haz=0.25, ig=0.25)
            score = (np.maximum(u, FLOOR) ** w["u"] * np.maximum(err, FLOOR) ** w["err"]
                     * np.maximum(haz, FLOOR) ** w["haz"] * np.maximum(ig, FLOOR) ** w["ig"])
            score = score * (1.0 - 0.15 * cost)
    score = np.array(score, dtype=float)
    score[known_idx] = -1e9
    return int(np.argmax(score))


def run_policy(coords, fields, pop, eco, policy, seed):
    rng = np.random.default_rng(seed)
    n = len(coords)
    known = list(rng.choice(np.arange(n), size=N_INITIAL, replace=False))
    last = known[-1]

    def fit():
        gd, gp = fit_gp(coords, known, fields["do"]), fit_gp(coords, known, fields["ph"])
        md, sd = gd.predict(coords, return_std=True)
        mp, sp = gp.predict(coords, return_std=True)
        return gd, md, sd, mp, sp

    def err(md, mp):
        return (held_out_error(md, fields["do"], known) / 6.0
                + held_out_error(mp, fields["ph"], known) / 1.5) / 2.0

    gd, md, sd, mp, sp = fit()
    trace = [err(md, mp)]
    for _ in range(min(N_STEPS, n - N_INITIAL)):
        remaining = [i for i in range(n) if i not in known]
        idx = choose(policy, coords, known, last, gd, md, sd, sp, pop, eco, fields, rng, remaining)
        known.append(idx); last = idx
        gd, md, sd, mp, sp = fit()
        trace.append(err(md, mp))
    return trace


def main():
    per_call = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    coords, fields, lat_b, lon_b = rf.build_coords_and_fields()
    pop, eco = rf.build_hazard_context_maps(coords, lat_b, lon_b)

    data = json.load(open(CKPT)) if os.path.exists(CKPT) else {p: [] for p in POLICIES}
    done = min(len(data[p]) for p in POLICIES)
    t0 = time.time()
    for trial in range(done, min(N_TRIALS, done + per_call)):
        for p in POLICIES:
            data[p].append(run_policy(coords, fields, pop, eco, p, 1000 + trial))
        json.dump(data, open(CKPT, "w"))
        if time.time() - t0 > 240:
            break
    done = min(len(data[p]) for p in POLICIES)
    print(f"trials completed: {done}/{N_TRIALS}  ({time.time()-t0:.0f}s this call)")
    if done >= N_TRIALS:
        write_report(data)


def write_report(data):
    fin = {p: [t[-1] for t in data[p]] for p in POLICIES}
    ms = {p: mean_se(fin[p]) for p in POLICIES}
    rnd = ms["random"][0]
    unc = ms["uncertainty"][0]
    L = ["# Gated / multiplicative policy ablation", "",
         f"{len(fin['random'])} seeds per policy; final held-out map error after {N_STEPS} measurements "
         "(lower is better), mean +/- standard error.", "",
         "| Policy | Final error | vs random | vs uncertainty-only |", "|---|---|---|---|"]
    for p in POLICIES:
        m, se = ms[p]
        L.append(f"| {LABELS[p]} | {m:.4f} +/- {se:.4f} | {100*(rnd-m)/rnd:+.1f}% | {100*(unc-m)/unc:+.1f}% |")
    # paired comparison vs additive and vs uncertainty
    L += ["", "## Paired differences (same seeds)", ""]
    for p in ["gated_30", "gated_50", "geometric", "additive"]:
        for q in ["uncertainty", "hazard"]:
            d = np.array(fin[p]) - np.array(fin[q])
            se = d.std(ddof=1) / np.sqrt(len(d))
            verdict = ("better" if d.mean() + 1.96 * se < 0 else
                       "worse" if d.mean() - 1.96 * se > 0 else "no clear difference")
            L.append(f"- {LABELS[p]} minus {LABELS[q]}: {d.mean():+.4f} (95% CI +/- {1.96*se:.4f}) -> {verdict}")
    best = min(POLICIES, key=lambda p: ms[p][0])
    L += ["", f"**Lowest mean error: {LABELS[best]}.** Read the paired CIs above before claiming a win; "
          "a mean gap smaller than its CI is not a result.", "",
          "Note: error here is map accuracy only. Hazard-aware policies are designed to trade a little "
          "overall accuracy for faster coverage of high-risk areas, which this metric does not reward."]
    open(REPORT, "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
