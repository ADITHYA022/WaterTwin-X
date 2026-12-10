"""
WaterTwin-X prototype - core engine (multi-parameter).

Same three signals as before (uncertainty, surprise, disagreement) plus a
static hazard weighting - but now tracking THREE water-quality parameters
at once, not just dissolved oxygen:

  - Dissolved oxygen (DO)  - the "fish die-off" signal, anchor parameter,
    carries the full mechanism: uncertainty + surprise + hypothesis
    discrimination (point-source vs. diffuse).
  - pH                     - a second, independent problem (e.g. an acidic
    industrial discharge), tracked with uncertainty + hazard only, to keep
    the demo legible - it deliberately does NOT duplicate the full DO
    mechanism, it shows the architecture generalizes to other parameters.
  - Turbidity               - a third, independent problem (e.g. runoff/silt),
    same lighter treatment as pH.

A single sensor probe reads all three parameters at once when deployed - that's
realistic (a real water-quality sonde does exactly this) - so all three share
the same `known_idx` list.

The combined priority score at each cell is the WORST (max) of the three
parameters' individual urgency scores - one badly-behaving parameter is
enough to justify sending a sensor there, even if the other two look fine.

No AI/LLM here on purpose - this is spatial regression + model comparison.
"""

import os
import numpy as np

# scikit-learn is used when it loads. Some Windows PCs (Application Control / Smart App Control) block its
# compiled files; then a small built-in numpy Gaussian process (gp_lite.py) takes over automatically.
try:
    if os.environ.get("WT_NO_SKLEARN"):
        raise ImportError("scikit-learn disabled by WT_NO_SKLEARN (testing the built-in fallback)")
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
    USING_SKLEARN = True
except Exception as _e:   # ImportError, or an OS-level block of a compiled file
    from gp_lite import LiteGP
    USING_SKLEARN = False
    print("[engine] scikit-learn could not be loaded (" + type(_e).__name__ + "); using the built-in lightweight "
          "Gaussian process instead. Results can differ very slightly from the published numbers.")

GRID_N = 15

SURPRISE_DECAY = 0.8
SURPRISE_RADIUS = 0.18
SURPRISE_Z_THRESHOLD = 2.0   # raised from 1.0 after real-data validation showed the looser
                              # threshold caused the mechanism to chase ordinary measurement
                              # noise instead of genuine anomalies - see real_data_report.md
HYPOTHESIS_TEMPERATURE = 6.0
EPSILON_EXPLORE = 0.15  # fraction of "priority" steps spent on forced random
                         # exploration - guarantees no real anomaly can stay
                         # permanently buried just because early samples
                         # happened not to land near it (a real failure mode
                         # found during testing - pure score-following can
                         # get unlucky and never discover a distant problem)

# per-parameter configuration. "scale" is the characteristic size of a real
# anomaly for that parameter - used only to normalize errors fairly when
# combining three very different units into one comparison metric.
PARAMS = {
    "do": {
        "label": "Dissolved Oxygen", "unit": "mg/L", "baseline": 7.0, "noise": 0.15,
        "hotspots": [(0.78, 0.25, 0.16, -6.0)],   # (x, y, radius, depth) - depth negative = dip
        "alert_low": 3.0, "alert_high": None, "scale": 6.0,
        "primary": True,
    },
    "ph": {
        "label": "pH", "unit": "", "baseline": 7.2, "noise": 0.10,
        "hotspots": [(0.22, 0.72, 0.13, -2.6)],   # an acidic-discharge dip, different location
        "alert_low": 5.5, "alert_high": 8.5, "scale": 2.6,
        "primary": False,
    },
    "turbidity": {
        "label": "Turbidity", "unit": "NTU", "baseline": 5.0, "noise": 1.0,
        "hotspots": [(0.5, 0.85, 0.15, 22.0)],    # a silt/runoff spike, third location
        "alert_low": None, "alert_high": 25.0, "scale": 22.0,
        "primary": False,
    },
}

W_UNCERTAINTY = 0.35
W_HAZARD = 0.25
W_SURPRISE = 0.20
W_DISAGREEMENT = 0.20
# Hazard gate (from gated_policy_ablation.py: a tight hazard-first gate matched
# hazard-only on map error, loose blends did not). Only the top GATE_FRACTION of
# unmeasured cells by live hazard are candidates; cells near a recent surprise
# always pass, so a newly found anomaly gets followed up.
GATE_FRACTION = 0.20
GATE_SURPRISE_PASS = 0.25
GATE_UNCERT_FLOOR = 0.4
EXPOSURE_FLOOR = 0.35   # minimum exposure weight anywhere on the water body
SOURCE_WEIGHT = 0.8     # extra watching weight right next to a registered pollution source (only when sources are given)
# Time simulation: each event appears, spreads, holds, then fades (and may recur).
AGE_SIGMA_CAP = 0.15        # an old reading never counts as noisier than this fraction of the typical anomaly size
W_FORECAST = 0.45         # weight of the forecast-risk term (only in the "forecast" policy)
GATE_FORECAST = 0.45      # cells whose forecast risk is at least this always pass the hazard gate
STALE_TICKS = 6          # a reading older than this no longer counts as "fresh"
STALE_RAMP = 8           # ticks over which the re-check bonus ramps up after that
W_STALE = 0.30
# Optional harmful-algal-bloom (HAB) layer, switched on with WaterTwin(hab=True).
# Chlorophyll-a is the standard satellite/field proxy for algae biomass; WHO treats roughly
# 10 ug/L as low and 50 ug/L as high recreational risk, so 25 is used as the alert line here.
# SIMULATED, like the rest of the lake: no real chlorophyll data is used.
HAB_PARAM = {
    "label": "Chlorophyll-a (algae)", "unit": "ug/L", "baseline": 3.0, "noise": 0.6,
    "hotspots": [(0.30, 0.35, 0.17, 55.0)],   # a nutrient-fed bloom, away from the other problem spots
    "alert_low": None, "alert_high": 25.0, "scale": 55.0, "primary": False,
}
HAB_DO_COUPLING = 0.05   # each ug/L of chlorophyll above 10 lowers dissolved oxygen by this many mg/L (bloom respiration)
HAB_REFERENCE = 10.0
# Leading indicators for the bloom: nutrients (phosphorus) arrive first, a warm spell makes them bite, and
# chlorophyll follows. Both are cheap to sense. SIMULATED, like the rest of the lake.
HAB_NUTR = {
    "label": "Nutrients (total phosphorus)", "unit": "mg/L", "baseline": 0.05, "noise": 0.01,
    "hotspots": [(0.30, 0.35, 0.20, 0.45)],   # runoff plume at the same spot the bloom later forms
    "alert_low": None, "alert_high": 0.25, "scale": 0.45, "primary": False,
}
HAB_TEMP = {
    "label": "Water temperature", "unit": "C", "baseline": 27.0, "noise": 0.3,
    "hotspots": [(0.50, 0.50, 0.60, 4.0)],    # a lake-wide warm spell
    "alert_low": None, "alert_high": 32.0, "scale": 5.0, "primary": False,
}
NUTR_WATCH, TEMP_WATCH = 0.15, 29.5           # "conditions are building" thresholds
EVENT_TIMING = {"chl": (8, 10, 10), "nutr": (6, 14, 10), "temp": (6, 14, 12)}   # (rise, hold, decay) ticks: blooms build and fade more slowly than spills

EVENT_SCHEDULE = {       # parameter -> (start tick, recurrence period or None)
    "do": (3, None), "ph": (10, None), "turbidity": (6, 28), "chl": (12, None), "nutr": (4, None), "temp": (6, None),
}
EVENT_RISE, EVENT_HOLD, EVENT_DECAY = 4, 6, 8
INJECT_DECAY = 0.92
W_UNCERTAINTY_SECONDARY = 0.30
W_HAZARD_SECONDARY = 0.20
W_SURPRISE_SECONDARY = 0.50


def do_saturation(temp_c):
    """Dissolved oxygen the water can hold at a given temperature (mg/L, fresh water, sea level).
    Standard polynomial fit: warmer water holds less oxygen, which is why heatwaves hurt fish."""
    t = float(temp_c)
    return 14.652 - 0.41022 * t + 0.007991 * t ** 2 - 0.000077774 * t ** 3


def apply_env(params, env):
    """Shift the calm-lake baselines using live local weather (a dict, may be empty).
    Warm air -> warmer water -> lower dissolved oxygen; rain -> more silt. Hotspots are untouched.
    No env -> the original parameters, so published results do not change."""
    if not env or env.get("temp_c") is None:
        return params
    out = {k: dict(v) for k, v in params.items()}
    water_t = min(34.0, max(18.0, float(env["temp_c"]) - 1.5))
    out["do"]["baseline"] = round(max(4.5, 0.92 * do_saturation(water_t)), 2)
    rain = float(env.get("rain_mm") or 0.0)
    out["turbidity"]["baseline"] = round(5.0 + min(10.0, 3.0 * rain), 2)
    if "temp" in out:
        out["temp"]["baseline"] = round(water_t, 1)
    return out


def _normalize(a):
    a = a.copy()
    rng = a.max() - a.min()
    return (a - a.min()) / rng if rng > 1e-9 else np.zeros_like(a)


def make_field(seed, cfg):
    rng = np.random.default_rng(seed)
    xx, yy = np.meshgrid(np.linspace(0, 1, GRID_N), np.linspace(0, 1, GRID_N))
    field = cfg["baseline"] + rng.normal(0, cfg["noise"], size=xx.shape)
    for (hx, hy, hr, depth) in cfg["hotspots"]:
        dist = np.sqrt((xx - hx) ** 2 + (yy - hy) ** 2)
        field += depth * np.exp(-(dist ** 2) / (2 * hr ** 2))
    return field


def make_hazard_map():
    xx, yy = np.meshgrid(np.linspace(0, 1, GRID_N), np.linspace(0, 1, GRID_N))
    settlement_x, settlement_y = 0.9, 0.1
    dist = np.sqrt((xx - settlement_x) ** 2 + (yy - settlement_y) ** 2)
    hazard = np.exp(-(dist ** 2) / (2 * 0.55 ** 2))
    return hazard / hazard.max()


def event_state(t, t0, period=None, timing=None):
    """(intensity 0..1, spread factor, phase name) of one pollution event at tick t."""
    rise, hold, decay = timing or (EVENT_RISE, EVENT_HOLD, EVENT_DECAY)
    tt = t - t0
    if period: tt = tt % period if tt >= 0 else tt
    if tt < 0: return 0.0, 0.6, "not started"
    if tt < rise: return tt / rise, 0.6 + 0.4 * tt / (rise + hold), "starting"
    if tt < rise + hold:
        return 1.0, 0.6 + 0.7 * min(1.0, tt / (rise + hold)), "spreading" if tt < rise + 3 else "at peak"
    if tt < rise + hold + decay:
        return 1.0 - (tt - rise - hold) / decay, 1.3, "fading"
    return 0.0, 1.3, "clear"


class WaterTwin:
    def __init__(self, seed=7, n_initial=7, policy="gated", temporal=False, sensors_per_tick=1, hab=False,
                 env=None, scheduled_events=True, risk_sources=None):
        self.hab = bool(hab)
        self.env = dict(env) if env else {}
        self.scheduled_events = bool(scheduled_events)   # False: the Scenario Lab drives the truth instead
        self.risk_sources = list(risk_sources or [])      # known pollution sources (x, y, radius): e.g. a registered industry. Not a leak, just a place to watch.
        self.age_sigma = 0.0                              # >0: older readings are trusted less (the lake changes), in scale units per tick
        self.water_mask = None                            # optional 15x15 bool: only cells inside the lake outline can be measured
        self.forecast_value = None                        # optional 15x15 map in 0..1: how much a measurement there would help, given the forecast
        self.truth_hook = None                            # optional: function(twin) -> {param: delta grid} added to the truth
        self.params = apply_env({**PARAMS, **({"chl": HAB_PARAM, "temp": HAB_TEMP, "nutr": HAB_NUTR} if hab else {})}, self.env)
        # some seasons are warm enough for the nutrient plume to bloom, some are not (so a good early
        # warning must also stay quiet when conditions never line up)
        self.warmth = 0.45 + 0.55 * float(np.random.default_rng(seed + 500).random())
        self.hab_area_history = []
        self.sensors_per_tick = max(1, int(sensors_per_tick))
        self.policy = policy   # "gated" (default) or "blend" (previous additive score, kept for comparison)
        self.xx, self.yy = np.meshgrid(np.linspace(0, 1, GRID_N), np.linspace(0, 1, GRID_N))
        self.coords = np.column_stack([self.xx.ravel(), self.yy.ravel()])
        self.hazard_map = make_hazard_map()

        self.temporal = temporal
        self.t = 0
        if temporal:
            # background only; pollution events are layered on per tick
            self.base_fields = {name: make_field(seed + i, {**cfg, "hotspots": []}) for i, (name, cfg) in enumerate(self.params.items())}
            self.injected = {name: np.zeros((GRID_N, GRID_N)) for name in self.params}
            self.true_fields = {name: f.copy() for name, f in self.base_fields.items()}
            self._recompute_truth()
        else:
            self.true_fields = {name: make_field(seed + i, cfg) for i, (name, cfg) in enumerate(self.params.items())}
            self._static_hab_conditions()
            self._apply_coupling()

        rng = np.random.default_rng(seed + 100)
        all_idx = np.arange(GRID_N * GRID_N)
        self.known_idx = list(rng.choice(all_idx, size=n_initial, replace=False))

        # what the twin actually saw, and when (a reading is a snapshot, not live truth)
        self.obs = {name: {int(i): float(self.true_fields[name].ravel()[i]) for i in self.known_idx} for name in self.params}
        self.obs_time = {int(i): 0 for i in self.known_idx}

        self.surprise_maps = {name: np.zeros((GRID_N, GRID_N)) for name in self.params}
        self.last_surprise = None
        self.history = []

        self.pred = {}         # name -> field
        self.uncertainty = {}  # name -> field
        self._fit()

    # ---------- fitting ----------
    def _recompute_truth(self):
        for name, cfg in self.params.items():
            f = self.base_fields[name].copy()
            if self.scheduled_events:
                t0, period = EVENT_SCHEDULE[name]
                inten, spread, _ = event_state(self.t, t0, period, EVENT_TIMING.get(name))
                if self.hab and name == "chl":
                    # the bloom only forms if nutrients are present AND the season is warm enough
                    n_t0, n_per = EVENT_SCHEDULE["nutr"]
                    n_int, _, _ = event_state(self.t, n_t0, n_per, EVENT_TIMING.get("nutr"))
                    inten = inten * n_int * float(np.clip((self.warmth - 0.55) / 0.3, 0.0, 1.0))
                for (hx, hy, hr, depth) in cfg["hotspots"]:
                    if self.hab and name == "temp":
                        depth = depth * self.warmth
                    dist = np.sqrt((self.xx - hx) ** 2 + (self.yy - hy) ** 2)
                    f += inten * depth * np.exp(-(dist ** 2) / (2 * (hr * spread) ** 2))
            self.true_fields[name] = f + self.injected[name]
        if self.truth_hook is not None:
            for name, delta in self.truth_hook(self).items():
                if name in self.true_fields:
                    self.true_fields[name] = self.true_fields[name] + delta
        self._apply_coupling()

    def _static_hab_conditions(self):
        """Static lake: nutrient and warm-water hotspots are simply present; scale the bloom by the season's warmth."""
        if self.hab and "chl" in self.true_fields:
            strength = float(np.clip((self.warmth - 0.55) / 0.3, 0.0, 1.0))
            b = self.base_chl_baseline_static()
            self.true_fields["chl"] = b + strength * (self.true_fields["chl"] - b)
            tb = self.params["temp"]["baseline"]
            self.true_fields["temp"] = tb + self.warmth * (self.true_fields["temp"] - tb)

    def base_chl_baseline_static(self):
        return self.params["chl"]["baseline"]

    def _apply_coupling(self):
        """Bloom respiration: where algae are dense, dissolved oxygen drops (worst at night / when the bloom dies)."""
        if self.hab and "chl" in self.true_fields:
            excess = np.maximum(self.true_fields["chl"] - HAB_REFERENCE, 0.0)
            self.true_fields["do"] = self.true_fields["do"] - HAB_DO_COUPLING * excess   # always applied to a freshly built field

    def _fit_gp(self, name, length_scale, optimize):
        ids = [int(i) for i in self.known_idx if int(i) in self.obs[name]]   # a sensor may not report every parameter
        X_known = self.coords[ids]
        y_known = np.array([self.obs[name][i] for i in ids])
        if not USING_SKLEARN:
            gp = LiteGP(length_scale=length_scale, optimize=optimize).fit(X_known, y_known)
            mean, std = gp.predict(self.coords, return_std=True)
            return gp, mean.reshape(GRID_N, GRID_N), std.reshape(GRID_N, GRID_N)
        alpha = 1e-10
        if self.age_sigma > 0 and self.temporal:      # staleness-aware noise: a reading from hours ago says less about NOW
            ages = np.array([self.t - self.obs_time.get(i, 0) for i in ids], float)
            sig = np.minimum(self.age_sigma * ages, AGE_SIGMA_CAP) * self.params[name]["scale"]
            alpha = (sig / max(float(np.std(y_known)), 1e-6)) ** 2 + 1e-10
        if optimize:
            kernel = C(1.0, (1e-2, 1e2)) * RBF(length_scale=length_scale, length_scale_bounds=(0.05, 1.0)) \
                + WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-3, 1.0))
            gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=2, alpha=alpha, random_state=0)
        else:
            kernel = C(1.0, "fixed") * RBF(length_scale=length_scale, length_scale_bounds="fixed") \
                + WhiteKernel(noise_level=0.05, noise_level_bounds="fixed")
            gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, optimizer=None, random_state=0)
        gp.fit(X_known, y_known)
        mean, std = gp.predict(self.coords, return_std=True)
        return gp, mean.reshape(GRID_N, GRID_N), std.reshape(GRID_N, GRID_N)

    def _fit(self):
        for name, cfg in self.params.items():
            gp, mean, std = self._fit_gp(name, length_scale=0.3, optimize=True)
            self.pred[name] = mean
            self.uncertainty[name] = std

        # hypothesis discrimination + surprise map only live on the primary (DO) parameter
        if self.hab:
            self.hab_area_history.append(float(np.mean(self.pred["chl"] > HAB_PARAM["alert_high"]) * 100))
        self.gp_h1, self.h1_field, _ = self._fit_gp("do", length_scale=0.12, optimize=False)
        self.gp_h2, self.h2_field, _ = self._fit_gp("do", length_scale=0.55, optimize=False)
        self.disagreement = np.abs(self.h1_field - self.h2_field)

        ll1 = self.gp_h1.log_marginal_likelihood(self.gp_h1.kernel_.theta) / HYPOTHESIS_TEMPERATURE
        ll2 = self.gp_h2.log_marginal_likelihood(self.gp_h2.kernel_.theta) / HYPOTHESIS_TEMPERATURE
        m = max(ll1, ll2)
        e1, e2 = np.exp(ll1 - m), np.exp(ll2 - m)
        self.hypothesis_confidence = {"point_source": float(e1 / (e1 + e2)), "diffuse": float(e2 / (e1 + e2))}

    # ---------- scoring ----------
    def _param_score(self, name):
        cfg = self.params[name]
        u = _normalize(self.uncertainty[name])
        h = self.exposure()
        s = _normalize(self.surprise_maps[name])
        if cfg["primary"]:
            d = _normalize(self.disagreement)
            return W_UNCERTAINTY * u + W_HAZARD * h + W_SURPRISE * s + W_DISAGREEMENT * d
        # secondary parameters: no hypothesis-discrimination model, but they DO
        # get their own surprise tracking - without it they just chase whatever
        # corner of the grid is least-sampled, ignoring their own real anomaly
        return W_UNCERTAINTY_SECONDARY * u + W_HAZARD_SECONDARY * h + W_SURPRISE_SECONDARY * s

    def ages(self):
        a = np.full(GRID_N * GRID_N, -1, dtype=int)
        for i in self.known_idx:
            a[int(i)] = self.t - self.obs_time[int(i)]
        return a.reshape(GRID_N, GRID_N)

    def _candidate_idx(self):
        wm = self.water_mask.ravel() if self.water_mask is not None else None
        ok = (lambda i: True) if wm is None else (lambda i: bool(wm[i]))
        if not self.temporal:
            return [i for i in range(GRID_N * GRID_N) if i not in self.known_idx and ok(i)]
        known = set(int(i) for i in self.known_idx)
        return [i for i in range(GRID_N * GRID_N)
                if ok(i) and (i not in known or (self.t - self.obs_time[i]) >= STALE_TICKS)]

    def _p_bad_by_param(self):
        """Per parameter: chance each cell is outside its safe range (GP predictive normal CDF)."""
        from math import erf, sqrt
        cdf = lambda x: 0.5 * (1 + np.vectorize(erf)(x / sqrt(2)))
        out = {}
        for name, cfg in self.params.items():
            mu, sd = self.pred[name], np.maximum(self.uncertainty[name], 1e-6)
            p = np.zeros((GRID_N, GRID_N))
            if cfg["alert_low"] is not None:
                p = np.maximum(p, cdf((cfg["alert_low"] - mu) / sd))
            if cfg["alert_high"] is not None:
                p = np.maximum(p, 1 - cdf((cfg["alert_high"] - mu) / sd))
            out[name] = p
        return out

    def exposure(self):
        """People/ecology at risk. Never zero anywhere: a pH or silt problem far from the
        settlement still matters (it travels, and it harms the water body itself)."""
        base = EXPOSURE_FLOOR + (1 - EXPOSURE_FLOOR) * self.hazard_map
        if not self.risk_sources:
            return base
        near = np.zeros_like(base)
        for (sx, sy, sr) in self.risk_sources:           # water close to a known source deserves extra watching
            near = np.maximum(near, np.exp(-((self.xx - sx) ** 2 + (self.yy - sy) ** 2) / (2 * sr ** 2)))
        return np.clip(base + SOURCE_WEIGHT * near, 0.0, 1.0 + SOURCE_WEIGHT)

    def live_hazard(self):
        pb = self._p_bad_by_param()
        p_any = np.maximum.reduce(list(pb.values()))
        return (0.3 + 0.7 * p_any) * self.exposure(), p_any

    def _gate_masks(self):
        """One hazard gate PER parameter, so no parameter can be starved of candidates.
        Each admits its own top GATE_FRACTION/2 at-risk cells (union <= ~GATE_FRACTION*1.5);
        cells near that parameter's recent surprise always pass."""
        pb = self._p_bad_by_param()
        avail = np.array(self._candidate_idx())
        masks = {}
        for name in self.params:
            m = np.zeros(GRID_N * GRID_N, dtype=bool)
            if len(avail):
                # risk x exposure x "how little we know here": with no anomaly seen yet, p_bad is ~0 everywhere,
                # so uncertainty is what steers the gate toward unexplored, still-exposed water
                hz = ((0.3 + 0.7 * pb[name]) * self.exposure() * (GATE_UNCERT_FLOOR + _normalize(self.uncertainty[name]))).ravel()
                k = max(1, int(round(GATE_FRACTION / 2 * 3 / max(3, len(self.params)) * len(avail))))
                m[avail[np.argsort(-hz[avail])[:k]]] = True
            m |= (self.surprise_maps[name].ravel() >= GATE_SURPRISE_PASS)
            masks[name] = m.reshape(GRID_N, GRID_N)
        return masks

    def _scores_by_param(self):
        scores = {n: self._param_score(n) for n in self.params}
        if self.forecast_value is not None and self.policy == "forecast":
            fv = self.forecast_value
            scores = {n: s + W_FORECAST * fv for n, s in scores.items()}
        if self.policy in ("gated", "forecast"):
            masks = self._gate_masks()
            if self.policy == "forecast" and self.forecast_value is not None:
                for n in masks:
                    masks[n] = masks[n] | (self.forecast_value >= GATE_FORECAST)
            scores = {n: np.where(masks[n], scores[n] + 1e-6, 0.0) for n in self.params}
        return scores

    def score_map(self):
        combined = np.maximum.reduce(list(self._scores_by_param().values()))  # worst parameter governs
        if self.temporal:
            age = self.ages()
            stale = np.clip((age - STALE_TICKS) / STALE_RAMP, 0, 1) * (age >= 0)
            combined = combined + W_STALE * stale
        flat = combined.ravel().copy()
        cand = set(self._candidate_idx())
        for i in range(GRID_N * GRID_N):
            if i not in cand:
                flat[i] = -1
        return combined, flat

    def explain_next(self):
        """Why the next measurement would go where it does: weighted contribution of
        each term at the chosen cell, and whether the hazard gate admitted it."""
        idx = self.best_next_index()
        if idx is None:
            return None
        r, c = divmod(idx, GRID_N)
        sc_all = self._scores_by_param()
        best = max(((float(sc_all[n][r, c]), n) for n in self.params))
        name = best[1]; cfg = self.params[name]
        u = float(_normalize(self.uncertainty[name])[r, c]); h = float(self.exposure()[r, c])
        sv = float(_normalize(self.surprise_maps[name])[r, c])
        if cfg["primary"]:
            d = float(_normalize(self.disagreement)[r, c])
            terms = {"Uncertainty": W_UNCERTAINTY * u, "Hazard / exposure": W_HAZARD * h,
                     "Recent surprise": W_SURPRISE * sv, "Theory disagreement": W_DISAGREEMENT * d}
        else:
            terms = {"Uncertainty": W_UNCERTAINTY_SECONDARY * u, "Hazard / exposure": W_HAZARD_SECONDARY * h,
                     "Recent surprise": W_SURPRISE_SECONDARY * sv}
        p_bad = self._p_bad_by_param()[name]
        dominant = max(terms, key=terms.get)
        gated = self.policy in ("gated", "forecast")
        text = (f"Cell ({r},{c}) for {cfg['label']}: "
                + (f"it passed the {cfg['label']} hazard gate (top {int(GATE_FRACTION/2*100)}% most at-risk unmeasured cells"
                   f"{', or near a recent surprise' if sv > 0 else ''}), then ranked first mainly on {dominant.lower()}. "
                   if gated else f"highest combined score, driven mainly by {dominant.lower()}. ")
                + f"Chance it is outside the safe range: {float(p_bad[r, c])*100:.0f}%.")
        return {"row": r, "col": c, "parameter": name, "policy": self.policy,
                "terms": {k: round(v, 3) for k, v in terms.items()},
                "p_unsafe": round(float(p_bad[r, c]), 3), "text": text}

    def top_candidates(self, k=5):
        """The k best places to measure next, each with the parameter that drives it and its chance of being unsafe."""
        _, flat = self.score_map()
        sc, pb = self._scores_by_param(), self._p_bad_by_param()
        out = []
        for idx in np.argsort(-flat)[:k]:
            if flat[idx] < 0:
                break
            r, c = divmod(int(idx), GRID_N)
            name = max(self.params, key=lambda n: float(sc[n][r, c]))
            out.append({"row": r, "col": c, "parameter": name, "label": self.params[name]["label"],
                        "p_unsafe": round(float(pb[name][r, c]), 3)})
        return out

    def best_next_index(self):
        _, flat_score = self.score_map()
        if np.all(flat_score < 0):
            return None
        return int(np.argmax(flat_score))

    def random_next_index(self, rng=None):
        rng = rng or np.random.default_rng(0)
        remaining = self._candidate_idx()
        if not remaining:
            return None
        return int(rng.choice(remaining))

    # ---------- actions ----------
    def _apply_surprise(self, name, idx, z_score):
        smap = self.surprise_maps[name]
        smap *= SURPRISE_DECAY
        if abs(z_score) >= SURPRISE_Z_THRESHOLD:
            r, c = divmod(idx, GRID_N)
            cx, cy = self.xx[r, c], self.yy[r, c]
            dist2 = (self.xx - cx) ** 2 + (self.yy - cy) ** 2
            bump = min(abs(z_score) / 4.0, 1.0) * np.exp(-dist2 / (2 * SURPRISE_RADIUS ** 2))
            self.surprise_maps[name] = np.maximum(smap, bump)
        else:
            self.surprise_maps[name] = smap

    def step(self, method="priority"):
        if method == "priority" and np.random.default_rng(len(self.known_idx)).random() < EPSILON_EXPLORE:
            idx = self.random_next_index()  # forced exploration, still counted as a "priority" step
        else:
            idx = self.best_next_index() if method == "priority" else self.random_next_index()
        if idx is None:
            return None

        r, c = divmod(idx, GRID_N)

        # compute a surprise z-score for EVERY parameter at this cell, using
        # each parameter's own pre-reveal prediction/uncertainty - a
        # discharge could show up as a DO problem, a pH problem, or both
        z_scores = {}
        for name in self.params:
            pred_before = float(self.pred[name][r, c])
            std_before = max(float(self.uncertainty[name][r, c]), 1e-6)
            true_val = float(self.true_fields[name][r, c])
            z = (true_val - pred_before) / std_before
            z_scores[name] = z
            self._apply_surprise(name, idx, z)

        # report whichever parameter was surprised the most, so the banner
        # generalizes across all three instead of only ever talking about DO
        loudest = max(z_scores, key=lambda n: abs(z_scores[n]))
        is_surprising = abs(z_scores[loudest]) >= SURPRISE_Z_THRESHOLD
        self.last_surprise = {
            "parameter": loudest, "row": r, "col": c,
            "predicted": round(float(self.pred[loudest][r, c]), 3),
            "actual": round(float(self.true_fields[loudest][r, c]), 3),
            "z_score": round(z_scores[loudest], 2), "surprising": bool(is_surprising)
        } if (method == "priority" and is_surprising) else None

        for name in self.params:
            self.obs[name][int(idx)] = float(self.true_fields[name][r, c])
        self.obs_time[int(idx)] = self.t
        if idx not in self.known_idx:
            self.known_idx.append(idx)
        readings = {name: round(float(self.true_fields[name][r, c]), 3) for name in self.params}
        self.history.append({
            "step": len(self.history) + 1, "chosen_idx": idx, "method": method,
            "readings": readings, "z_scores": {k: round(v, 2) for k, v in z_scores.items()},
            "surprising": bool(is_surprising), "tick": self.t
        })
        if self.temporal and len(self.history) % self.sensors_per_tick == 0:
            self._advance()      # time moves on once every `sensors_per_tick` readings
        self._fit()
        return idx

    def ingest(self, idx, values, t=None, method="sensor", fit=True):
        """Take a reading that came from OUTSIDE (a virtual or real sensor) instead of reading the hidden truth.
        values: {parameter: measured value}. Missing parameters are simply not updated."""
        idx = int(idx); r, c = divmod(idx, GRID_N)
        if t is not None:
            self.t = int(t)
        z_scores = {}
        for name, val in values.items():
            if name not in self.params or val is None:
                continue
            pred_before = float(self.pred[name][r, c]); std_before = max(float(self.uncertainty[name][r, c]), 1e-6)
            z = (float(val) - pred_before) / std_before
            z_scores[name] = z
            self._apply_surprise(name, idx, z)
            self.obs[name][idx] = float(val)
        if not z_scores:
            return None
        self.obs_time[idx] = self.t
        if idx not in self.known_idx:
            self.known_idx.append(idx)
        loudest = max(z_scores, key=lambda n: abs(z_scores[n]))
        surpr = abs(z_scores[loudest]) >= SURPRISE_Z_THRESHOLD
        self.last_surprise = {"parameter": loudest, "row": r, "col": c, "predicted": round(float(self.pred[loudest][r, c]), 3),
                              "actual": round(float(values[loudest]), 3), "z_score": round(z_scores[loudest], 2), "surprising": bool(surpr)} if surpr else None
        self.history.append({"step": len(self.history) + 1, "chosen_idx": idx, "method": method,
                             "readings": {k: round(float(v), 3) for k, v in values.items() if v is not None and k in self.params},
                             "z_scores": {k: round(v, 2) for k, v in z_scores.items()}, "surprising": bool(surpr), "tick": self.t})
        if fit:
            self._fit()
        return idx

    def _advance(self):
        self.t += 1
        for name in self.params:
            self.injected[name] *= INJECT_DECAY
        self._recompute_truth()

    def bloom_risk_map(self, use_indicators=True):
        """Per-cell chance of a bloom, from what the twin currently believes.
        With indicators: max(P(chl over alert), P(nutrients high) x P(water warm)). Without: chlorophyll alone."""
        from math import erf, sqrt
        cdf = lambda x: 0.5 * (1 + np.vectorize(erf)(x / sqrt(2)))
        def p_over(name, thr):
            return 1 - cdf((thr - self.pred[name]) / np.maximum(self.uncertainty[name], 1e-6))
        p_chl = p_over("chl", HAB_PARAM["alert_high"])
        if not use_indicators:
            return p_chl
        return np.maximum(p_chl, p_over("nutr", NUTR_WATCH) * p_over("temp", TEMP_WATCH))

    def unsafe_measured(self):
        """How many distinct cells have a latest reading that was outside the safe range for any parameter."""
        n = 0
        for i in self.known_idx:
            i = int(i)
            for name, cfg in self.params.items():
                v = self.obs[name].get(i)
                if v is None:
                    continue
                if (cfg["alert_low"] is not None and v < cfg["alert_low"]) or (cfg["alert_high"] is not None and v > cfg["alert_high"]):
                    n += 1
                    break
        return n

    def hab_summary(self, use_indicators=True):
        if not self.hab:
            return None
        h = self.hab_area_history
        area = h[-1] if h else 0.0
        prev = h[-2] if len(h) > 1 else area
        trend = "rising" if area - prev > 0.5 else "falling" if prev - area > 0.5 else "steady"
        peak = float(self.pred["chl"].max())
        risk = self.bloom_risk_map(use_indicators)
        risk_area = float(np.mean(risk > 0.5) * 100)
        if area >= 5:
            level = "warning"
        elif risk_area >= 2:
            # same 2%-of-lake trigger for both rules; with indicators it can fire on nutrients + warmth
            # BEFORE chlorophyll crosses the alert line, without them only on predicted chlorophyll itself
            level = "early_warning" if use_indicators else "warning"
        elif peak >= 0.6 * HAB_PARAM["alert_high"]:
            level = "watch"
        else:
            level = "clear"
        return {"level": level, "area_pct": round(area, 1), "trend": trend, "peak_predicted": round(peak, 1),
                "alert": HAB_PARAM["alert_high"], "unit": HAB_PARAM["unit"],
                "risk_area_pct": round(risk_area, 1),
                "nutrients_peak": round(float(self.pred["nutr"].max()), 3), "temp_peak": round(float(self.pred["temp"].max()), 1)}

    def event_status(self):
        out = []
        for name in self.params:
            t0, period = EVENT_SCHEDULE[name]
            inten, _, phase = event_state(self.t, t0, period, EVENT_TIMING.get(name))
            out.append({"parameter": name, "label": self.params[name]["label"], "phase": phase, "intensity": round(inten, 2)})
        return out

    def manual_edit(self, row, col, field, new_value):
        if field not in self.params:
            raise ValueError(f"unknown field '{field}', must be one of {list(self.params)}")
        if not (0 <= row < GRID_N and 0 <= col < GRID_N):
            raise ValueError(f"row/col must be within 0..{GRID_N-1}")
        if self.temporal:
            self.injected[field][row, col] += new_value - self.true_fields[field][row, col]
            self._recompute_truth()
        else:
            self.true_fields[field][row, col] = new_value
        if int(row * GRID_N + col) in set(int(i) for i in self.known_idx):
            for name in self.params:
                self.obs[name][int(row * GRID_N + col)] = float(self.true_fields[name][row, col])
        self._fit()

    # ---------- metrics ----------
    def total_error(self):
        """Combined error across all three parameters, each normalized by its
        own characteristic scale so DO/pH/turbidity contribute fairly despite
        very different units."""
        errs = []
        for name, cfg in self.params.items():
            raw = float(np.mean(np.abs(self.pred[name] - self.true_fields[name])))
            errs.append(raw / cfg["scale"])
        return float(np.mean(errs))

    def alerts(self):
        out = []
        for name, cfg in self.params.items():
            field = self.pred[name]
            if cfg["alert_low"] is not None:
                for r, c in np.argwhere(field < cfg["alert_low"]):
                    out.append({"parameter": name, "row": int(r), "col": int(c),
                                "value": round(float(field[r, c]), 3), "direction": "low"})
            if cfg["alert_high"] is not None:
                for r, c in np.argwhere(field > cfg["alert_high"]):
                    out.append({"parameter": name, "row": int(r), "col": int(c),
                                "value": round(float(field[r, c]), 3), "direction": "high"})
        return out

    # ---------- serialization ----------
    def state(self):
        score_grid, _ = self.score_map()
        known_mask = np.zeros(GRID_N * GRID_N, dtype=bool)
        known_mask[self.known_idx] = True
        known_mask = known_mask.reshape(GRID_N, GRID_N)

        parameters = {}
        for name, cfg in self.params.items():
            parameters[name] = {
                "label": cfg["label"], "unit": cfg["unit"],
                "predicted": self.pred[name].round(3).tolist(),
                "uncertainty": self.uncertainty[name].round(3).tolist(),
                "alert_low": cfg["alert_low"], "alert_high": cfg["alert_high"],
                "scale": cfg["scale"],
            }

        observed = {}
        for name in self.params:
            g = [[None] * GRID_N for _ in range(GRID_N)]
            for i in self.known_idx:
                r, c = divmod(int(i), GRID_N)
                if int(i) in self.obs[name]:
                    g[r][c] = round(float(self.obs[name][int(i)]), 2)
            observed[name] = g

        return {
            "grid_n": GRID_N,
            "observed": observed,
            "env": self.env,
            "parameters": parameters,
            "hazard": self.hazard_map.round(3).tolist(),
            "surprise": {name: m.round(3).tolist() for name, m in self.surprise_maps.items()},
            "disagreement": self.disagreement.round(3).tolist(),
            "score": score_grid.round(3).tolist(),
            "known_mask": known_mask.tolist(),
            "alerts": self.alerts(),
            "total_error": round(self.total_error(), 4),
            "steps_taken": len(self.history),
            "history": self.history,
            "hypothesis_confidence": self.hypothesis_confidence,
            "last_surprise": self.last_surprise,
            "next_explanation": self.explain_next(),
            "policy": self.policy,
            "temporal": self.temporal, "tick": self.t, "sensors_per_tick": self.sensors_per_tick,
            "events": self.event_status() if self.temporal else [],
            "ages": self.ages().tolist(), "stale_ticks": STALE_TICKS,
            "hab": self.hab_summary(),
            "next_picks": self.top_candidates(3),
        }
