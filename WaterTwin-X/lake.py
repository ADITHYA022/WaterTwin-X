"""
lake.py - the VIRTUAL LAKE: a time-evolving simulated lake with a hidden ground truth.

It owns the truth. The AI (engine.py / forecast.py / pipeline.py) never reads it directly; it only
sees what virtual sensors measure (sensors.py). The only code allowed to look at the truth is the
evaluation code that scores the AI.

  - one real lake is the geographic reference (approximate outline, see LAKES; not surveyed)
  - a simulation clock in minutes (default step 5 min)
  - water-quality fields on the twin's 15x15 grid (DO, pH, turbidity, temperature, chlorophyll, nutrients)
  - configurable pollution sources: sewage, chemical (acid) and surface runoff, each with its own start/stop
  - simple pollution transport on a 45x45 grid: flow (gyre + wind drift) + diffusion + decay (NOT full hydrodynamics)
  - rainfall and temperature: rain adds runoff, a day/night temperature cycle changes oxygen
"""
import numpy as np
from engine import GRID_N, PARAMS, HAB_PARAM, HAB_TEMP, HAB_NUTR, apply_env, make_field
from scenario import (SIM_N, BLOCK, FLOW_BASE, GYRE, WIND_DRIFT_PER_MS, DIFFUSION, DECAY, SOURCE_RADIUS,
                      SCENARIOS, _advect, _diffuse, unsafe_mask)

STEP_MIN_PHYSICS = 10      # the physics constants in scenario.py are "per 10 minutes"

# Approximate outline of the reference lakes, as a polygon in the unit square (x east, y south), for drawing and for
# deciding which grid cells are water. Hand-drawn approximations, NOT surveyed boundaries.
LAKES = {
    "chembarambakkam": {"name": "Chembarambakkam Lake, Chennai", "lat": 13.0, "lon": 80.06, "approx_area_km2": 15.0,
                        "outline": [(0.02, 0.35), (0.10, 0.10), (0.35, 0.02), (0.70, 0.05), (0.95, 0.20), (0.98, 0.55),
                                    (0.88, 0.88), (0.55, 0.98), (0.22, 0.92), (0.04, 0.70)]},
    "puzhal": {"name": "Puzhal (Red Hills) Lake, Chennai", "lat": 13.16, "lon": 80.18, "approx_area_km2": 6.0,
               "outline": [(0.05, 0.30), (0.30, 0.05), (0.75, 0.08), (0.97, 0.40), (0.85, 0.90), (0.40, 0.97), (0.08, 0.75)]},
    "pallikaranai": {"name": "Pallikaranai Marsh, Chennai", "lat": 12.95, "lon": 80.21, "approx_area_km2": 12.0,
                     "outline": [(0.03, 0.25), (0.40, 0.03), (0.95, 0.15), (0.97, 0.80), (0.50, 0.97), (0.08, 0.85)]},
}


class PollutionSource:
    """A configurable pollution source. kind: 'sewage' | 'acid' (chemical) | 'silt' (surface runoff)."""
    def __init__(self, id, kind, x, y, rate=0.8, start_min=0, end_min=None, radius_cells=SOURCE_RADIUS):
        kind = {"chemical": "acid", "runoff": "silt"}.get(kind, kind)
        if kind not in SCENARIOS:
            raise ValueError("kind must be sewage, acid (chemical) or silt (runoff)")
        self.id, self.kind, self.x, self.y = id, kind, float(x), float(y)
        self.rate, self.start_min, self.end_min, self.radius = float(rate), float(start_min), (None if end_min is None else float(end_min)), float(radius_cells)

    def active(self, t_min):
        return t_min >= self.start_min and (self.end_min is None or t_min < self.end_min)

    def to_dict(self):
        return {"id": self.id, "kind": self.kind, "x": self.x, "y": self.y, "rate": self.rate, "start_min": self.start_min, "end_min": self.end_min}


class VirtualLake:
    def __init__(self, seed=7, weather=None, sources=None, dt_min=5, lake="chembarambakkam", hab=True, rain_runoff=True):
        self.seed, self.dt_min, self.t_min = seed, float(dt_min), 0.0
        self.lake_key = lake if lake in LAKES else "chembarambakkam"
        self.ref = LAKES[self.lake_key]
        self.weather = dict(weather or {})
        self.params = apply_env({**PARAMS, **({"chl": HAB_PARAM, "temp": HAB_TEMP, "nutr": HAB_NUTR} if hab else {})}, self.weather)
        self.base = {n: make_field(seed + i, {**c, "hotspots": []}) for i, (n, c) in enumerate(self.params.items())}   # the clean lake
        self.sources = list(sources or [])
        self.rain_runoff = bool(rain_runoff)
        self._build_flow()
        self.tracers = {}                                     # source id -> 45x45 concentration
        for s in self.sources:
            self._add_tracer(s)
        self.mask = self._water_mask()
        self._cache = None
        self._rain_src = None
        rain = float(self.weather.get("rain_mm") or 0.0)
        if self.rain_runoff and rain > 0.05:                  # rain washes silt in from the north-east shore
            self._rain_src = PollutionSource("rain_runoff", "silt", 0.92, 0.04, rate=min(0.6, 0.15 * rain), start_min=0)
            self.sources.append(self._rain_src); self._add_tracer(self._rain_src)

    # ---------- physics
    def _build_flow(self):
        n = SIM_N; xs = (np.arange(n) + 0.5) / n; X, Y = np.meshgrid(xs, xs)
        U = FLOW_BASE + GYRE * np.sin(np.pi * X) * np.cos(np.pi * Y); V = -GYRE * np.cos(np.pi * X) * np.sin(np.pi * Y)
        ws = float(self.weather.get("wind_ms") if self.weather.get("wind_ms") is not None else 3.0)
        th = np.radians(float(self.weather.get("wind_dir_deg") if self.weather.get("wind_dir_deg") is not None else 90.0))
        d = min(0.35, WIND_DRIFT_PER_MS * ws)
        self.U, self.V = U + d * (-np.sin(th)), V + d * np.cos(th)

    def _add_tracer(self, s):
        self.tracers[s.id] = np.zeros((SIM_N, SIM_N))

    def _footprint(self, s):
        ii, jj = np.meshgrid(np.arange(SIM_N), np.arange(SIM_N), indexing="ij")
        return np.exp(-((ii - (s.y * SIM_N - 0.5)) ** 2 + (jj - (s.x * SIM_N - 0.5)) ** 2) / (2 * s.radius ** 2))

    def _water_mask(self):
        from matplotlib.path import Path
        xs = np.linspace(0, 1, GRID_N); X, Y = np.meshgrid(xs, xs)
        return Path(self.ref["outline"]).contains_points(np.column_stack([X.ravel(), Y.ravel()])).reshape(GRID_N, GRID_N)

    def add_source(self, s):
        self.sources.append(s); self._add_tracer(s); self._cache = None

    def step(self, minutes=None):
        """Advance the lake clock. One call = one sub-step of dt_min minutes."""
        m = float(minutes or self.dt_min); f = m / STEP_MIN_PHYSICS
        for s in self.sources:
            C = self.tracers[s.id]
            if s.active(self.t_min):
                C = C + s.rate * f * self._footprint(s)
            C = _advect(C, self.U * f, self.V * f)
            C = _diffuse(C, DIFFUSION * f)
            self.tracers[s.id] = C * (1.0 - DECAY) ** f
        self.t_min += m; self._cache = None

    def run_to(self, t_min):
        while self.t_min + 1e-9 < t_min:
            self.step()

    # ---------- the truth (only evaluation code may call these)
    def _diurnal(self):
        """Day/night cycle: warmest mid-afternoon; warmer water holds less oxygen."""
        hour = (self.t_min / 60.0) % 24
        dT = 1.3 * np.sin(2 * np.pi * (hour - 9.0) / 24.0)
        return dT

    def fields(self):
        if self._cache is not None:
            return self._cache
        out = {n: f.copy() for n, f in self.base.items()}
        for s in self.sources:
            sat = self.tracers[s.id] / (self.tracers[s.id] + SCENARIOS[s.kind]["half"])
            for name, resp in SCENARIOS[s.kind]["responses"].items():
                if name in out:
                    out[name] = out[name] + resp * sat.reshape(GRID_N, BLOCK, GRID_N, BLOCK).mean(axis=(1, 3))
        dT = self._diurnal()
        if "temp" in out: out["temp"] = out["temp"] + dT
        out["do"] = out["do"] - 0.15 * dT
        out["do"] = np.maximum(out["do"], 0.0); out["turbidity"] = np.maximum(out["turbidity"], 0.0)
        self._cache = out
        return out

    def unsafe(self):
        return unsafe_mask(self.fields(), {n: c for n, c in self.params.items() if n in ("do", "ph", "turbidity", "chl")})

    def plume(self):
        """Combined pollution saturation 0..1 on the 45x45 grid (for drawing / for scoring region identification)."""
        tot = np.zeros((SIM_N, SIM_N))
        for s in self.sources:
            C = self.tracers[s.id]; tot = np.maximum(tot, C / (C + SCENARIOS[s.kind]["half"]))
        return tot

    def value_at(self, param, x, y):
        """Bilinear read of the truth at a position (x east, y south, 0..1). This is what a sensor 'feels'."""
        f = self.fields()[param]; fx, fy = min(1, max(0, x)) * (GRID_N - 1), min(1, max(0, y)) * (GRID_N - 1)
        i0, j0 = int(fx), int(fy); i1, j1 = min(GRID_N - 1, i0 + 1), min(GRID_N - 1, j0 + 1); tx, ty = fx - i0, fy - j0
        return float((f[j0, i0] * (1 - tx) + f[j0, i1] * tx) * (1 - ty) + (f[j1, i0] * (1 - tx) + f[j1, i1] * tx) * ty)

    def describe(self):
        return {"lake": self.ref["name"], "t_min": self.t_min, "dt_min": self.dt_min, "outline": self.ref["outline"], "approximate_outline": True,
                "sources": [s.to_dict() for s in self.sources], "weather": self.weather}
