"""
pipeline.py - connects the pieces:

   Virtual Lake -> Virtual Sensors -> WaterTwin-X AI (GP + hazard + surprise) -> Forecast -> Next-measurement decision

The AI side only ever receives (a) readings from the sensor network and (b) the grab samples it asks for itself.
It never reads the lake's hidden truth. The `evaluate` bookkeeping at the bottom is the ONLY place that compares
with the truth, and it is used for scoring, never for deciding.

Sampling policies for the adaptive (grab-sample) budget, all given the same sensors and the same budget:
  random | fixed | uncertainty | hazard | gated (the existing WaterTwin-X) | forecast (forecast-aware WaterTwin-X)
"""
import numpy as np
from engine import WaterTwin, GRID_N, _normalize
from lake import VirtualLake, PollutionSource
from sensors import SensorNetwork
from forecast import Forecaster, fuse_nowcast, HORIZONS
from scenario import unsafe_mask

POLICIES = ["random", "fixed", "uncertainty", "hazard", "gated", "forecast", "hybrid"]
FIXED_STATIONS = [(0.2, 0.2), (0.8, 0.2), (0.5, 0.5), (0.2, 0.8), (0.8, 0.8)]      # fixed-location grab-sample stations
GRAB_NOISE = {"do": 0.10, "ph": 0.04, "turbidity": 0.8, "temp": 0.08, "chl": 1.0, "nutr": 0.04}
CHECK = ("do", "ph", "turbidity")          # the parameters scored for error and unsafe regions
ALARM_CELLS = 3                            # the twin "raises an alarm" when it believes at least this many cells are unsafe
EPS_EXPLORE = 0.15
HYBRID_FV = 0.10                           # forecast value above which the hybrid policy switches from scouting to tracking


class Pipeline:
    def __init__(self, seed=7, weather=None, sources=None, policy="forecast", budget=1, tick_min=20, sensors_path="sensors.json",
                 fusion=False, forecast_method="transport", lake_key="chembarambakkam", registry=None, use_network=True, age_sigma=0.0, sensors_cfg=None):
        assert policy in POLICIES
        self.seed, self.policy, self.budget, self.tick_min, self.fusion, self.fmethod = seed, policy, budget, tick_min, fusion, forecast_method
        self.rng = np.random.default_rng(seed + 31)
        self.lake = VirtualLake(seed=seed, weather=weather, sources=sources, lake=lake_key)
        self.net = SensorNetwork.from_list(sensors_cfg, seed) if sensors_cfg is not None else (SensorNetwork.from_json(sensors_path, seed) if use_network else SensorNetwork([], seed))
        self.twin = WaterTwin(seed=seed, n_initial=7, policy="forecast" if policy in ("forecast", "hybrid") else "gated", temporal=True, hab=True,
                              env=weather, scheduled_events=False, risk_sources=registry)
        self.twin.water_mask = self.lake.mask; self.twin.age_sigma = float(age_sigma)
        self.fc = Forecaster(self.twin.params, weather, seed, source_variant=(forecast_method == "transport_src"))
        self.fc.set_baseline(self.twin.pred); self.fc.observe(0.0, self.twin.pred)
        self.tick_n = 0
        self.readings, self.picks, self.alerts, self.log = [], [], [], []
        self.fcs, self.p_unsafe, self.fv, self.arrival, self.prior = {}, {}, None, None, None
        self._pending = []                     # forecasts waiting for their target time, to be scored
        self.fc_err = {m: {h: [] for h in HORIZONS} for m in ("persistence", "trend", "transport", "transport_src")}
        self.fc_err_reg = {m: {h: [] for h in HORIZONS} for m in self.fc_err}      # same, but only over the polluted area
        self.reg_err = []
        self.first_unsafe = np.full((GRID_N, GRID_N), np.nan); self.first_warned = np.full((GRID_N, GRID_N), np.nan)
        self.alarm_t, self.detect_t = None, None
        self.events = []; self._prev_online = {}; self._first_bad = False
        self.bad_reads = []                    # (t_min, source) of every reading outside the safe range (sensor or grab sample)
        self._refresh_products()

    # ------------------------------------------------------------------ decisions
    def _out(self, name, v):
        if name not in CHECK or v is None:
            return False
        c = self.twin.params[name]
        return (c["alert_low"] is not None and v < c["alert_low"]) or (c["alert_high"] is not None and v > c["alert_high"])

    def _cands(self):
        return self.twin._candidate_idx()

    def choose(self):
        tw, cands = self.twin, self._cands()
        if not cands:
            return None
        if self.policy == "random":
            return int(self.rng.choice(cands))
        if self.policy == "fixed":
            cells = [int(round(y * (GRID_N - 1))) * GRID_N + int(round(x * (GRID_N - 1))) for x, y in FIXED_STATIONS]
            cell = cells[len(self.picks) % len(cells)]
            return cell                         # always the same few places, revisited in turn
        if self.policy == "uncertainty":
            u = np.maximum.reduce([_normalize(tw.uncertainty[k]) for k in CHECK]).ravel()
            return int(max(cands, key=lambda i: u[i]))
        if self.policy == "hazard":
            hz = tw.live_hazard()[0].ravel()
            return int(max(cands, key=lambda i: hz[i]))
        if self.policy == "hybrid":
            # scout until something abnormal is seen (cover the unknown, like uncertainty-only), then track it with the forecast
            tracking = float(self.fv.max()) >= HYBRID_FV or tw.surprise_maps["do"].max() > 0.25 or any(m.max() > 0.25 for m in tw.surprise_maps.values())
            if not tracking:
                u = np.maximum.reduce([_normalize(tw.uncertainty[k]) for k in CHECK]).ravel()
                return int(max(cands, key=lambda i: u[i]))
        # gated / forecast: the WaterTwin-X score (with the usual 15% forced exploration)
        if self.rng.random() < EPS_EXPLORE:
            return int(self.rng.choice(cands))
        return tw.best_next_index()

    def _grab(self, idx):
        r, c = divmod(idx, GRID_N); x, y = c / (GRID_N - 1), r / (GRID_N - 1)
        return {p: self.lake.value_at(p, x, y) + self.rng.normal(0, GRAB_NOISE.get(p, 0.0)) for p in self.twin.params}

    # ------------------------------------------------------------------ one tick = tick_min minutes of simulated time
    def tick(self):
        sub = int(round(self.tick_min / self.lake.dt_min)); new = []
        for _ in range(sub):
            self.lake.step(); new += self.net.poll(self.lake, self.lake.t_min)
        self.tick_n += 1; self.twin.t = self.tick_n
        self.readings = (self.readings + new)[-400:]
        agg = {}
        for r in new:
            if r["quality"] == "ok" and self._out(r["parameter"], r["value"]):
                self.bad_reads.append((r["t_min"], "sensor"))
            if r["quality"] == "ok":
                agg.setdefault((r["row"], r["col"]), {}).setdefault(r["parameter"], []).append(r["value"])
        for (row, col), vals in agg.items():          # average the readings that arrived during this tick (cuts sensor noise)
            self.twin.ingest(row * GRID_N + col, {k: float(np.mean(v)) for k, v in vals.items()}, t=self.tick_n, method="sensor", fit=False)
        self.twin._fit(); self._fuse(); self._refresh_products(pre_pick=True)
        idx = None
        for _ in range(self.budget):
            idx = self.choose()
            if idx is None:
                break
            g = self._grab(idx)
            if any(self._out(k, v) for k, v in g.items()):
                self.bad_reads.append((self.lake.t_min, "grab"))
            self.twin.ingest(idx, g, t=self.tick_n, method=self.policy, fit=False)
            self.picks.append({"tick": self.tick_n, "t_min": self.lake.t_min, "cell": [idx // GRID_N, idx % GRID_N]})
        if self.budget and idx is not None:
            self.twin._fit(); self._fuse()
        self._refresh_products()
        self._evaluate()
        self._note_events()
        return {"t_min": self.lake.t_min, "new_readings": len(new), "pick": self.picks[-1] if self.picks else None}

    def _fuse(self):
        """Combination method: transport-carried belief as a prior + GP on the residual (only when enabled)."""
        if not self.fusion or self.prior is None:
            return
        if self.fusion == "anomaly":
            self._fuse_anomaly(); return
        if self.fusion == "region2":
            self._fuse_region2(); return
        mean, std = fuse_nowcast(self.twin, self.prior)
        region = self._anomaly_region() if self.fusion == "region" else None
        for k in mean:
            if region is None:
                self.twin.pred[k] = mean[k]; self.twin.uncertainty[k] = np.maximum(std[k], 1e-3)
            else:                                     # only trust the physics prior where something abnormal has been seen
                self.twin.pred[k] = np.where(region, mean[k], self.twin.pred[k])
                self.twin.uncertainty[k] = np.where(region, np.maximum(std[k], 1e-3), self.twin.uncertainty[k])

    def _fuse_region2(self):
        """Inside the area where something abnormal has been seen: take the flow-carried anomaly as the prior (keeping the GP's
        background), then let a short-range GP correct it with the actual readings. Outside that area nothing changes."""
        tw = self.twin; an_now = self.fc._anomaly(tw.pred); region = self._anomaly_region()
        prior2 = {k: tw.pred[k] + (self.prior_anom[k] - an_now[k]) for k in tw.params}
        mean, std = fuse_nowcast(tw, prior2)
        for k in tw.params:
            tw.pred[k] = np.where(region, mean[k], tw.pred[k])

    def _fuse_anomaly(self):
        """Combination method v2: leave the background to the GP, and only blend the ANOMALY part with the flow-carried
        anomaly from the previous tick, trusting the carried anomaly more where the GP is unsure (no reading nearby)."""
        tw = self.twin; an_now = self.fc._anomaly(tw.pred)
        for k, cfg in tw.params.items():
            T = self.prior_anom[k]
            beta = 0.8 * np.clip(tw.uncertainty[k] / cfg["scale"] / 0.3, 0.0, 1.0)
            tw.pred[k] = tw.pred[k] + beta * (T - an_now[k])

    def _anomaly_region(self):
        """Cells near an observed anomaly (current belief or the carried-forward prior), widened by one cell."""
        an, pr = self.fc._anomaly(self.twin.pred), {k: self.prior[k] - self.fc.pred0[k] for k in self.twin.params}
        m = np.zeros((GRID_N, GRID_N), dtype=bool)
        for k, cfg in self.twin.params.items():
            m |= np.abs(an[k]) > 0; m |= np.abs(pr[k]) > 0.15 * cfg["scale"]
        w = m.copy()
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                w |= np.roll(np.roll(m, dr, 0), dc, 1)
        return w

    def _refresh_products(self, pre_pick=False):
        tw = self.twin; t = self.lake.t_min
        self.fcs = self.fc.forecast(self.fmethod, tw.pred, tw.uncertainty, t)
        self.p_unsafe = {h: self.fc.p_unsafe(f) for h, f in self.fcs.items()}
        self.fv = self.fc.forecast_value(self.fcs, tw.exposure())
        tw.forecast_value = self.fv if self.policy in ("forecast", "hybrid") else None
        if not pre_pick:
            self.fc.observe(t, tw.pred)
            self.prior = self.fc.advance_prior(tw.pred, self.tick_min)
            self.prior_anom = self.fc._transport(self.fc._anomaly(tw.pred), self.tick_min, self.fc.members[0])

    # ------------------------------------------------------------------ evaluation against the hidden truth (scoring only)
    def _nmae(self, pred, truth, region=None):
        wm = self.lake.mask if region is None else region
        if not wm.any():
            return None
        return float(np.mean([np.abs(pred[k] - truth[k])[wm].mean() / self.twin.params[k]["scale"] for k in CHECK]))

    def _affected(self):
        from forecast import _down
        return _down(self.lake.plume()) > 0.05

    def _evaluate(self):
        lk, tw, t = self.lake, self.twin, self.lake.t_min
        truth = lk.fields(); wm = lk.mask
        tm = unsafe_mask(truth, {k: tw.params[k] for k in CHECK}) & wm
        bm = unsafe_mask(tw.pred, {k: tw.params[k] for k in CHECK}) & wm
        # which cells are unsafe / warned for the first time
        self.first_unsafe = np.where(np.isnan(self.first_unsafe) & tm, t, self.first_unsafe)
        warned = bm.copy()
        for h, p in self.p_unsafe.items():
            warned |= (p >= 0.5) & wm
        self.first_warned = np.where(np.isnan(self.first_warned) & warned, t, self.first_warned)
        n_b = int(bm.sum())
        if n_b >= ALARM_CELLS and self.alarm_t is None:
            self.alarm_t = t
        # score every forecaster whose target time has now arrived
        due = [p for p in self._pending if p[0] <= t + 1e-9]
        self._pending = [p for p in self._pending if p[0] > t + 1e-9]
        aff = self._affected()
        for (target, m, h, mean) in due:
            self.fc_err[m][h].append(self._nmae(mean, truth))
            e = self._nmae(mean, truth, aff & wm)
            if e is not None:
                self.fc_err_reg[m][h].append(e)
        for m in self.fc_err:
            fc = self.fc.forecast(m, tw.pred, tw.uncertainty, t) if m != self.fmethod else self.fcs
            for h in HORIZONS:
                self._pending.append((t + h, m, h, {k: fc[h]["mean"][k].copy() for k in CHECK}))
        e = self._nmae(tw.pred, truth, aff & wm)
        if e is not None:
            self.reg_err.append(e)
        inter = int((tm & bm).sum()); union = int((tm | bm).sum())
        self.log.append({"t_min": t, "truth_unsafe": int(tm.sum()), "belief_unsafe": n_b, "iou": (inter / union) if union else None,
                         "f1": (2 * inter / (int(tm.sum()) + n_b)) if (int(tm.sum()) + n_b) else None,
                         "spatial_error": self._nmae(tw.pred, truth), "measurements": len(self.picks), "alarm": self.alarm_t is not None})

    # ------------------------------------------------------------------ for the API / UI
    def add_event(self, kind, text, t=None):
        self.events.append({"t_min": self.lake.t_min if t is None else t, "type": kind, "text": text})

    def _note_events(self):
        t = self.lake.t_min
        for s in self.net.status(t):
            was = self._prev_online.get(s["id"])
            if was is not None and was != (s["online"] and s["active"]):
                self.add_event("sensor", "Sensor %s went %s." % (s["id"], "online" if (s["online"] and s["active"]) else "offline"))
            self._prev_online[s["id"]] = s["online"] and s["active"]
        if self.bad_reads and not self._first_bad:
            self._first_bad = True; self.add_event("reading", "First out-of-range reading (%s)." % self.bad_reads[0][1])
        if self.alarm_t is not None and not any(e["type"] == "alarm" for e in self.events):
            self.add_event("alarm", "ALARM: the twin now believes at least %d cells are unsafe." % ALARM_CELLS, self.alarm_t)
        if self.picks and self.picks[-1]["tick"] == self.tick_n:
            c = self.picks[-1]["cell"]; self.add_event("pick", "Grab sample taken at row %d, col %d." % (c[0], c[1]))

    def explain(self):
        tw = self.twin; idx = tw.best_next_index()
        if idx is None:
            return None
        r, c = divmod(idx, GRID_N); ex = tw.explain_next() or {}
        fv = float(self.fv[r, c]) if self.fv is not None else 0.0
        txt = ex.get("text", "")
        if self.policy == "forecast" and fv > 0:
            hs = {h: float(p[r, c]) for h, p in self.p_unsafe.items()}
            best = max(hs, key=hs.get)
            txt += " The forecast also puts a %.0f%% chance of unsafe water here within %d minutes, and that is uncertain, so a reading here is valuable." % (100 * hs[best], best)
        return {"row": r, "col": c, "text": txt, "forecast_value": round(fv, 3), "terms": ex.get("terms", {})}

    def snapshot(self, param="do"):
        tw = self.twin
        arr = self.fc.arrival_times(tw.pred, tw.uncertainty) if np.any(self.fv > 0) else np.full((GRID_N, GRID_N), np.nan)
        return {"t_min": self.lake.t_min, "lake": self.lake.describe(), "sensors": self.net.status(self.lake.t_min), "recent_readings": self.readings[-40:],
                "forecast": {str(h): {"mean": f["mean"][param].round(3).tolist(), "std": f["std"][param].round(3).tolist(), "p_unsafe": self.p_unsafe[h].round(3).tolist()}
                             for h, f in self.fcs.items()},
                "forecast_method": self.fmethod, "arrival_min": [[None if np.isnan(x) else int(x) for x in row] for row in arr],
                "forecast_value": self.fv.round(3).tolist(), "explain": self.explain(), "picks": self.picks[-20:],
                "alarm_t_min": self.alarm_t, "note": "Spatial map = interpolation of what sensors see now. Forecast maps = a separate temporal model."}
