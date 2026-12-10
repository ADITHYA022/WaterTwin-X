"""
forecast.py - FUTURE-TIME water-quality forecasting (30 min, 1 h, 3 h).

IMPORTANT: this is different from the spatial Gaussian Process in engine.py.
  - The GP is SPATIAL INTERPOLATION: it estimates the lake NOW at places no sensor has measured.
  - This module is TEMPORAL FORECASTING: it estimates the lake LATER, from what the twin currently believes.
Nothing here can predict a pollution event that no sensor has seen yet. A forecast only has something to
work with once an anomaly has been observed (an "observable early indicator").

Three simple, explainable forecasters are provided so they can be compared before anything fancier is tried:
  persistence : the future looks like now.                       (the baseline to beat)
  trend       : each spot continues its recent trend.             (statistical, no physics)
  transport   : the observed anomaly (belief - clean background) is carried by the water flow, spreads and fades.
                An ensemble of slightly different flows gives the uncertainty.
                variant "transport_src" also assumes the source keeps leaking.

The transport forecaster deliberately uses an ASSUMED flow that is NOT the lake's true flow (see ASSUMED), so that
we do not grade a model on a world it was copied from.
"""
import numpy as np
from math import erf, sqrt
from engine import GRID_N
from scenario import SIM_N, BLOCK, _advect, _diffuse, WIND_DRIFT_PER_MS

HORIZONS = [30, 60, 180]
STEP = 10                      # transport sub-step, minutes
# what the forecaster ASSUMES about the lake (the real lake differs: it has a gyre, different diffusion/decay)
ASSUMED = {"flow_base": 0.24, "gyre": 0.0, "diffusion": 0.08, "decay": 0.006, "wind_gain": 1.0}
_cdf = np.vectorize(lambda x: 0.5 * (1 + erf(x / sqrt(2))))


def _up(a):        # 15x15 -> 45x45
    return np.kron(a, np.ones((BLOCK, BLOCK)))


def _down(a):      # 45x45 -> 15x15
    return a.reshape(GRID_N, BLOCK, GRID_N, BLOCK).mean(axis=(1, 3))


def _flow(weather, member):
    n = SIM_N; xs = (np.arange(n) + 0.5) / n; X, Y = np.meshgrid(xs, xs)
    ws = float((weather or {}).get("wind_ms") if (weather or {}).get("wind_ms") is not None else 3.0) * member["wind"]
    th = np.radians(float((weather or {}).get("wind_dir_deg") if (weather or {}).get("wind_dir_deg") is not None else 90.0) + member["rot"])
    d = min(0.35, WIND_DRIFT_PER_MS * ws * ASSUMED["wind_gain"])
    U = ASSUMED["flow_base"] * member["flow"] + ASSUMED["gyre"] * np.sin(np.pi * X) * np.cos(np.pi * Y) + d * (-np.sin(th))
    V = d * np.cos(th) + 0 * X
    return U, V


def _members(n, rng, spread=0.25):
    ms = [{"flow": 1.0, "wind": 1.0, "rot": 0.0, "diff": 1.0}]
    for _ in range(n - 1):
        ms.append({"flow": float(np.exp(rng.normal(0, spread))), "wind": float(np.exp(rng.normal(0, spread))),
                   "rot": float(rng.normal(0, 20.0)), "diff": float(np.exp(rng.normal(0, spread)))})
    return ms


class Forecaster:
    def __init__(self, params, weather=None, seed=0, n_members=8, source_variant=False):
        self.params, self.weather = params, dict(weather or {})
        self.rng = np.random.default_rng(seed + 9100)
        self.members = _members(n_members, self.rng)
        self.source_variant = bool(source_variant)
        self.history = []                      # (t_min, {param: pred}) snapshots, for the trend forecaster
        self.pred0 = None                      # clean background belief (from the initial survey)

    def set_baseline(self, pred):
        self.pred0 = {k: v.copy() for k, v in pred.items()}

    def observe(self, t_min, pred):
        self.history.append((t_min, {k: v.copy() for k, v in pred.items()}))
        self.history = self.history[-12:]

    # ---- transport of the observed anomaly
    def _anomaly(self, pred):
        a = {}
        for k, cfg in self.params.items():
            d = pred[k] - self.pred0[k]
            d = np.where(np.abs(d) < 0.15 * cfg["scale"], 0.0, d)        # ignore background-sized differences
            a[k] = d
        return a

    def _transport(self, anomaly, minutes, member, clamp=None):
        """Carry every anomaly field forward by `minutes`. Returns {param: 15x15}."""
        U, V = _flow(self.weather, member)
        out = {}
        steps = max(1, int(round(minutes / STEP)))
        for k, a in anomaly.items():
            A0 = _up(a)
            if not np.any(A0):
                out[k] = np.zeros((GRID_N, GRID_N)); continue
            A = A0.copy()
            for _ in range(steps):
                A = _advect(A, U, V); A = _diffuse(A, ASSUMED["diffusion"] * member["diff"]); A = A * (1 - ASSUMED["decay"])
                if clamp is not None:
                    A = np.where(clamp & (np.abs(A0) > np.abs(A)), A0, A)
            out[k] = _down(A)
        return out

    def _source_mask(self, anomaly):
        """Where the leak seems to come from: the upstream-most strongly anomalous cells (only used by transport_src)."""
        m = np.zeros((SIM_N, SIM_N), dtype=bool)
        tot = sum(np.abs(a) / self.params[k]["scale"] for k, a in anomaly.items())
        if tot.max() <= 0:
            return m
        r, c = np.unravel_index(np.argsort(-tot, axis=None)[:3], tot.shape)
        for i, j in zip(r, c):
            m[i * BLOCK:(i + 1) * BLOCK, j * BLOCK:(j + 1) * BLOCK] = True
        return m

    def advance_prior(self, pred, minutes):
        """The twin's belief carried forward `minutes` by the assumed flow (nominal member). Used as the prior for fusion."""
        an = self._anomaly(pred)
        tr = self._transport(an, minutes, self.members[0])
        return {k: self.pred0[k] + tr[k] for k in self.params}

    # ---- the three forecasters
    def forecast(self, method, pred, unc, t_min, horizons=HORIZONS):
        """-> {h: {"mean": {param: map}, "std": {param: map}}}"""
        out = {}
        if method == "persistence":
            for h in horizons:
                out[h] = {"mean": {k: v.copy() for k, v in pred.items()}, "std": {k: np.sqrt(unc[k] ** 2 + (0.03 * self.params[k]["scale"] * sqrt(h / 30.0)) ** 2) for k in pred}}
            return out
        if method == "trend":
            past = [s for s in self.history if t_min - s[0] >= 40]
            for h in horizons:
                mean, std = {}, {}
                for k in pred:
                    if past:
                        t0, p0 = past[-1]; slope = (pred[k] - p0[k]) / max(1.0, t_min - t0)
                        d = np.clip(slope * h, -2.5 * self.params[k]["scale"], 2.5 * self.params[k]["scale"])
                    else:
                        slope, d = 0.0, 0.0
                    mean[k] = pred[k] + d
                    std[k] = np.sqrt(unc[k] ** 2 + (0.5 * np.abs(d)) ** 2 + (0.03 * self.params[k]["scale"] * sqrt(h / 30.0)) ** 2)
                out[h] = {"mean": mean, "std": std}
            return out
        # transport / transport_src
        an = self._anomaly(pred)
        clamp = self._source_mask(an) if (method == "transport_src" or self.source_variant) else None
        for h in horizons:
            ens = [self._transport(an, h, m, clamp) for m in self.members]
            mean, std = {}, {}
            for k in pred:
                stack = np.stack([e[k] for e in ens])
                mu_a = stack.mean(0)
                mean[k] = self.pred0[k] + mu_a
                std[k] = np.sqrt(unc[k] ** 2 + stack.std(0) ** 2 + (0.2 * np.abs(mu_a)) ** 2 + (0.03 * self.params[k]["scale"] * sqrt(h / 30.0)) ** 2)
            out[h] = {"mean": mean, "std": std}
        return out

    # ---- derived products
    def p_unsafe(self, fc_h):
        """Chance each cell is outside its safe range at that horizon (normal approximation)."""
        p = np.zeros((GRID_N, GRID_N))
        for k, cfg in self.params.items():
            if k not in ("do", "ph", "turbidity", "chl"):
                continue
            mu, sd = fc_h["mean"][k], np.maximum(fc_h["std"][k], 1e-6)
            if cfg["alert_low"] is not None:
                p = np.maximum(p, _cdf((cfg["alert_low"] - mu) / sd))
            if cfg["alert_high"] is not None:
                p = np.maximum(p, 1 - _cdf((cfg["alert_high"] - mu) / sd))
        return p

    def arrival_times(self, pred, unc, thr=0.5, horizon=180):
        """Approximate minutes until each cell is predicted unsafe (None = not within the horizon). Transport forecaster only."""
        an = self._anomaly(pred); arr = np.full((GRID_N, GRID_N), np.nan)
        for t in range(STEP, horizon + 1, STEP):
            fc = self.forecast("transport", pred, unc, 0, horizons=[t])[t]
            p = self.p_unsafe(fc)
            arr = np.where(np.isnan(arr) & (p >= thr), t, arr)
        return arr

    def forecast_value(self, fcs, exposure=None):
        """How much a measurement at each cell would help: high where the forecast says 'might be unsafe' AND is unsure
        (p near 0.5), and where the predicted danger is high. Zero where nothing abnormal has been observed."""
        v = np.zeros((GRID_N, GRID_N))
        for h, fc in fcs.items():
            p = self.p_unsafe(fc)
            v = np.maximum(v, 0.6 * 4 * p * (1 - p) + 0.4 * p)
        v = np.where(v < 0.08, 0.0, v)
        return v if exposure is None else v * (0.6 + 0.4 * exposure / max(1e-6, exposure.max()))


def fuse_nowcast(twin, prior, length=0.25):
    """The combination method for the CURRENT map: use the transport-propagated belief as a physics-based prior and let the
    Gaussian Process explain only the RESIDUAL (reading minus prior). Returns (mean, std) per parameter."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
    mean, std = {}, {}
    for k, cfg in twin.params.items():
        ids = [int(i) for i in twin.known_idx if int(i) in twin.obs[k]]
        X = twin.coords[ids]; y = np.array([twin.obs[k][i] for i in ids]); pr = prior[k].ravel()[ids]
        res = (y - pr) / cfg["scale"]
        gp = GaussianProcessRegressor(kernel=C(0.2, "fixed") * RBF(length, "fixed") + WhiteKernel(0.005, "fixed"), optimizer=None, normalize_y=False, random_state=0)
        gp.fit(X, res)
        m, s = gp.predict(twin.coords, return_std=True)
        mean[k] = prior[k] + m.reshape(GRID_N, GRID_N) * cfg["scale"]
        std[k] = s.reshape(GRID_N, GRID_N) * cfg["scale"]
    return mean, std
