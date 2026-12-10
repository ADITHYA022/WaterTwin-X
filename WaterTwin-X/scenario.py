"""
WaterTwin-X - Scenario Lab.

One click runs a whole "what if" on the virtual lake: a polluting source starts leaking, the water carries the
pollution along (a simple flow + wind + spreading model), and the twin has to find it with its sensors while we
record what happens. At the end we hand back the numbers for a report.

This is SIMULATION, not a measurement of any real lake. The physics is deliberately simple (numpy only):
  - a steady west-to-east flow with a gentle circular eddy, plus a wind drift taken from the live weather,
  - the pollutant is a tracer that is carried along, spreads out slowly and fades (dilution + breakdown),
  - the tracer changes the water-quality numbers through simple saturating responses (more tracer -> more damage).
Every constant is written down below so a reviewer can see exactly what was assumed.
"""

import copy
import numpy as np

from engine import WaterTwin, GRID_N

SIM_N = 45                     # physics grid; 45 / 3 = 15 = the twin's grid
BLOCK = SIM_N // GRID_N
STEP_MIN = 10                  # one physics step = 10 minutes
STEPS_PER_TICK = 2             # one twin "time tick" = 2 steps = 20 minutes
TICK_MIN = STEP_MIN * STEPS_PER_TICK
DIFFUSION = 0.12               # spreading, cells^2 per step
DECAY = 0.003                  # per step: dilution and natural breakdown
FLOW_BASE = 0.30               # cells per step, west to east (about 2 cm/s on a ~2 km lake)
GYRE = 0.12                    # strength of the circular eddy
WIND_DRIFT_PER_MS = 0.035      # cells per step of surface drift for each m/s of wind (capped)
SOURCE_XY = (0.03, 0.30)       # the industry outfall on the west shore: (x east, y south), both 0..1
SOURCE_RADIUS = 1.6            # cells
RECOVERY_PCT = 1.0             # "back to safe" = less than 1% of the lake outside the safe range
DO_FISH_STRESS = 5.0           # mg/L, below this many fish are stressed

SCENARIOS = {
    "acid": {
        "title": "Industrial chemical leak (acid)", "short": "Acid leak",
        "what": "A factory pipe on the west shore starts leaking acidic wastewater into the lake.",
        "rate": 0.8, "half": 1.0,
        "responses": {"ph": -3.4, "do": -1.2},
    },
    "sewage": {
        "title": "Untreated sewage outflow", "short": "Sewage overflow",
        "what": "An overflowing drain on the west shore pours untreated sewage into the lake.",
        "rate": 0.8, "half": 1.0,
        "responses": {"do": -7.0, "turbidity": 24.0, "ph": -0.6},
    },
    "silt": {
        "title": "Runoff / silt from a construction site", "short": "Silt runoff",
        "what": "Muddy runoff from a construction site on the west shore washes into the lake.",
        "rate": 0.8, "half": 1.0,
        "responses": {"turbidity": 42.0, "do": -0.8},
    },
}

COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]


def compass(deg):
    return COMPASS[int(((float(deg) % 360) + 11.25) // 22.5) % 16]


def _advect(C, U, V):
    """Semi-Lagrangian step: each cell takes the value from where its water came from one step ago.
    Stable for any speed. Clean water enters and pollution leaves through the open edges."""
    n = C.shape[0]
    P = np.pad(C, 1)
    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    si = np.clip(ii - V + 1, 0, n + 1 - 1e-6)
    sj = np.clip(jj - U + 1, 0, n + 1 - 1e-6)
    i0, j0 = np.floor(si).astype(int), np.floor(sj).astype(int)
    fi, fj = si - i0, sj - j0
    return (P[i0, j0] * (1 - fi) * (1 - fj) + P[i0 + 1, j0] * fi * (1 - fj)
            + P[i0, j0 + 1] * (1 - fi) * fj + P[i0 + 1, j0 + 1] * fi * fj)


def _diffuse(C, d):
    P = np.pad(C, 1, mode="edge")
    return C + d * (P[:-2, 1:-1] + P[2:, 1:-1] + P[1:-1, :-2] + P[1:-1, 2:] - 4 * C)


class LakePhysics:
    def __init__(self, kind, weather=None):
        w = weather or {}
        self.kind, self.spec = kind, SCENARIOS[kind]
        n = SIM_N
        xs = (np.arange(n) + 0.5) / n
        X, Y = np.meshgrid(xs, xs)
        U = FLOW_BASE + GYRE * np.sin(np.pi * X) * np.cos(np.pi * Y)
        V = -GYRE * np.cos(np.pi * X) * np.sin(np.pi * Y)
        ws = float(w.get("wind_ms") if w.get("wind_ms") is not None else 3.0)
        th = np.radians(float(w.get("wind_dir_deg") if w.get("wind_dir_deg") is not None else 90.0))
        drift = min(0.35, WIND_DRIFT_PER_MS * ws)            # wind FROM direction th pushes the surface the other way
        self.U, self.V = U + drift * (-np.sin(th)), V + drift * np.cos(th)
        sx, sy = SOURCE_XY
        ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        self.footprint = np.exp(-((ii - (sy * n - 0.5)) ** 2 + (jj - (sx * n - 0.5)) ** 2) / (2 * SOURCE_RADIUS ** 2))
        rain = float(w.get("rain_mm") or 0.0)
        self.rate = self.spec["rate"] * (1.0 + min(1.0, rain / 2.0) if kind == "silt" else 1.0)
        temp = float(w.get("temp_c") if w.get("temp_c") is not None else 28.0)
        # warm water uses oxygen faster, so the same sewage hurts a bit more on a hot day
        self.scale = {"do": min(1.25, max(0.85, 1.0 + 0.04 * (temp - 27.0)))} if kind == "sewage" else {}
        self.C = np.zeros((n, n))
        self.steps = 0
        self.leak_on = False

    def step(self, k=1):
        for _ in range(k):
            if self.leak_on:
                self.C = self.C + self.rate * self.footprint
            self.C = _advect(self.C, self.U, self.V)
            self.C = _diffuse(self.C, DIFFUSION)
            self.C = self.C * (1.0 - DECAY)
            self.steps += 1

    def sat(self):
        return self.C / (self.C + self.spec["half"])

    def delta_twin(self):
        """How much the pollution changes each water-quality number, averaged onto the twin's 15x15 grid."""
        s = self.sat()
        out = {}
        for name, resp in self.spec["responses"].items():
            d = resp * self.scale.get(name, 1.0) * s
            out[name] = d.reshape(GRID_N, BLOCK, GRID_N, BLOCK).mean(axis=(1, 3))
        return out


def unsafe_mask(fields, params):
    m = np.zeros((GRID_N, GRID_N), dtype=bool)
    for name, cfg in params.items():
        f = fields.get(name)
        if f is None:
            continue
        if cfg["alert_low"] is not None:
            m |= f < cfg["alert_low"]
        if cfg["alert_high"] is not None:
            m |= f > cfg["alert_high"]
    return m


def _pct(mask):
    return round(float(mask.mean() * 100), 2)


class ScenarioRun:
    def __init__(self, kind, weather=None, ticks=90, leak_start=8, leak_ticks=30, seed=7, known_source=True):
        if kind not in SCENARIOS:
            raise ValueError("unknown scenario '%s'" % kind)
        self.kind, self.spec, self.weather = kind, SCENARIOS[kind], dict(weather or {})
        self.ticks, self.leak_start, self.leak_end = int(ticks), int(leak_start), int(leak_start) + int(leak_ticks)
        self.phys = LakePhysics(kind, self.weather)        # what really happens in the lake
        self.phys_cf = LakePhysics(kind, self.weather)     # the same lake if the leak were never stopped
        self.known_source = bool(known_source)
        # the industry is on the authority's register, so the twin knows to watch the water near it (it is NOT told it leaks)
        reg = [(SOURCE_XY[0] + 0.05, SOURCE_XY[1], 0.2)] if self.known_source else []
        mk = lambda: WaterTwin(seed=seed, n_initial=7, temporal=True, sensors_per_tick=10 ** 9,
                               env=self.weather, scheduled_events=False, risk_sources=reg)
        self.twin, self.shadow = mk(), mk()                # the twin, and a random-sampling baseline
        for tw in (self.twin, self.shadow):
            tw.truth_hook = lambda t: self.phys.delta_twin()
            tw._recompute_truth()
        self.tick = 0
        self.metrics, self.log = [], []
        self.detect_tick = self.detect_tick_random = self.surprise_tick = self.alert_tick = self.recover_tick = None
        self.first_unsafe = None

    # ---- helpers
    def _truth_unsafe_cf(self):
        d = self.phys_cf.delta_twin()
        f = {n: self.twin.base_fields[n] + d.get(n, 0) for n in self.twin.params}
        return _pct(unsafe_mask(f, self.twin.params))

    def _note(self, text):
        self.log.append({"tick": self.tick, "minutes": self.tick * TICK_MIN, "text": text})
        return text

    # ---- one tick of simulated time (20 minutes)
    def advance(self, measure=True):
        if self.tick >= self.ticks:
            return None
        self.tick += 1
        new = []
        if self.tick == self.leak_start:
            self.phys.leak_on = self.phys_cf.leak_on = True
            new.append(self._note("The leak starts at the outfall. The twin has not been told."))
        if self.tick == self.leak_end:
            self.phys.leak_on = False
            new.append(self._note("The leak source is stopped (simulated repair). The pollution already in the water keeps drifting."))
        self.phys.step(STEPS_PER_TICK)
        self.phys_cf.step(STEPS_PER_TICK)
        self.twin._advance(); self.shadow._advance()
        if measure:
            self.twin.step("priority"); self.shadow.step("random")
        tw = self.twin
        truth_m, belief_m = unsafe_mask(tw.true_fields, tw.params), unsafe_mask(tw.pred, tw.params)
        found = tw.unsafe_measured()
        m = {"tick": self.tick, "minutes": self.tick * TICK_MIN,
             "truth_unsafe": _pct(truth_m), "belief_unsafe": _pct(belief_m), "cf_unsafe": self._truth_unsafe_cf(),
             "min_do": round(float(tw.true_fields["do"].min()), 2), "min_ph": round(float(tw.true_fields["ph"].min()), 2),
             "max_turb": round(float(tw.true_fields["turbidity"].max()), 1),
             "do_stress_pct": _pct(tw.true_fields["do"] < DO_FISH_STRESS),
             "measurements": len(tw.history), "unsafe_found": found, "unsafe_found_random": self.shadow.unsafe_measured(),
             "error": round(tw.total_error(), 4), "error_random": round(self.shadow.total_error(), 4)}
        self.metrics.append(m)
        if self.tick >= self.leak_start:
            if found > 0 and self.detect_tick is None:
                self.detect_tick = self.tick
                h = tw.history[-1]
                bad = [k for k in tw.params if self._out_of_range(k, h["readings"][k])]
                self.first_unsafe = {"tick": self.tick, "cell": [h["chosen_idx"] // GRID_N, h["chosen_idx"] % GRID_N],
                                     "parameter": bad[0] if bad else None, "value": h["readings"][bad[0]] if bad else None}
                lbl = tw.params[bad[0]]["label"] if bad else "water quality"
                new.append(self._note("A sensor finds unsafe water: %s reads %s at spot (%d, %d)." % (
                    lbl, h["readings"][bad[0]] if bad else "?", h["chosen_idx"] // GRID_N, h["chosen_idx"] % GRID_N)))
            if self.shadow.unsafe_measured() > 0 and self.detect_tick_random is None:
                self.detect_tick_random = self.tick
            ls = tw.last_surprise
            big = ls and abs(ls["actual"] - ls["predicted"]) >= 0.25 * tw.params[ls["parameter"]]["scale"]   # ignore noise-sized surprises
            if ls and ls["surprising"] and big and self.surprise_tick is None:
                self.surprise_tick = self.tick
                new.append(self._note("Surprise: the twin predicted %s %s but the sensor found %s." % (
                    tw.params[ls["parameter"]]["label"], ls["predicted"], ls["actual"])))
            if m["belief_unsafe"] >= 2.0 and self.alert_tick is None:
                self.alert_tick = self.tick
                new.append(self._note("The twin raises an alert: about %.0f%% of the lake is now predicted unsafe." % m["belief_unsafe"]))
            if self.tick > self.leak_end and self.recover_tick is None and m["truth_unsafe"] < RECOVERY_PCT:
                self.recover_tick = self.tick
                new.append(self._note("The water is back within safe limits (less than 1% of the lake outside the safe range)."))
        return {"metrics": m, "events": new}

    def _out_of_range(self, name, v):
        c = self.twin.params[name]
        return (c["alert_low"] is not None and v < c["alert_low"]) or (c["alert_high"] is not None and v > c["alert_high"])

    def plume(self):
        return np.round(self.phys.sat(), 2).tolist()

    def meta(self):
        return {"kind": self.kind, "title": self.spec["title"], "what": self.spec["what"], "ticks": self.ticks,
                "leak_start": self.leak_start, "leak_end": self.leak_end, "tick_minutes": TICK_MIN,
                "source": {"x": SOURCE_XY[0], "y": SOURCE_XY[1]}, "known_source": self.known_source, "weather": self.weather,
                "flow": {"base": FLOW_BASE, "gyre": GYRE, "wind_drift_per_ms": WIND_DRIFT_PER_MS}}

    # ---- the numbers behind the report
    def _project(self, leak_on, max_ticks=160):
        p = copy.deepcopy(self.phys)
        p.leak_on = leak_on
        base, params = self.twin.base_fields, self.twin.params
        series, recovered = [], None
        for k in range(1, max_ticks + 1):
            p.step(STEPS_PER_TICK)
            d = p.delta_twin()
            pct = _pct(unsafe_mask({n: base[n] + d.get(n, 0) for n in params}, params))
            series.append(pct)
            if recovered is None and not leak_on and pct < RECOVERY_PCT:
                recovered = k
        return series, recovered

    def report(self):
        if not self.metrics:
            return {"error": "run the scenario first"}
        tw, ms = self.twin, self.metrics
        peak = max(ms, key=lambda m: m["truth_unsafe"])
        run_on = self.phys.leak_on
        stopped_series, recovered = self._project(run_on)
        cf_series, _ = self._project(True, max_ticks=72)
        last = ms[-1]
        picks = [{"step": h["step"], "tick": h["tick"], "cell": [h["chosen_idx"] // GRID_N, h["chosen_idx"] % GRID_N],
                  "surprising": h["surprising"], "method": h["method"]} for h in tw.history]
        delay = None if self.detect_tick is None else (self.detect_tick - self.leak_start) * TICK_MIN
        delay_r = None if self.detect_tick_random is None else (self.detect_tick_random - self.leak_start) * TICK_MIN
        return {
            "meta": self.meta(), "metrics": ms, "log": self.log,
            "peak": {"tick": peak["tick"], "minutes": peak["minutes"], "truth_unsafe": peak["truth_unsafe"],
                     "belief_unsafe": peak["belief_unsafe"], "min_do": min(m["min_do"] for m in ms),
                     "min_ph": min(m["min_ph"] for m in ms), "max_turb": max(m["max_turb"] for m in ms),
                     "do_stress_pct": max(m["do_stress_pct"] for m in ms)},
            "detection": {"delay_minutes": delay, "delay_minutes_random": delay_r, "first_unsafe": self.first_unsafe,
                          "alert_delay_minutes": None if self.alert_tick is None else (self.alert_tick - self.leak_start) * TICK_MIN,
                          "measurements_used": len(tw.history)},
            "projection": {"recovery_minutes_after_run": None if recovered is None else recovered * TICK_MIN,
                           "still_leaking": run_on, "stopped_series": stopped_series[::3],
                           "if_not_stopped_next_24h_pct": cf_series[-1] if cf_series else None,
                           "unsafe_at_end_of_run": last["truth_unsafe"]},
            "top_next": tw.top_candidates(5), "explain_next": tw.explain_next(),
            "picks": picks, "final": {"known_cells": len(tw.known_idx), "error": last["error"], "error_random": last["error_random"]},
            "advice": recommendations(self.kind, self.weather),
        }


def recommendations(kind, w):
    """Plain-language response steps. General good practice, to be confirmed with the responsible authority."""
    imm, short, follow = [], [], []
    if kind == "acid":
        imm += ["Isolate the leaking pipe or tank at the factory and stop the discharge. Stopping the source always comes first.",
                "Tell the State Pollution Control Board and the lake authority. Warn water intakes and villages downstream of the plume.",
                "Keep people, cattle and fishing boats out of the discolored or affected water."]
        short += ["Take confirmation samples at the spots the twin ranks highest, plus a ring around the edge of the plume (pH, conductivity and any metals the lab advises).",
                  "Only neutralise with expert supervision. Adding chemicals to a lake can make things worse.",
                  "Sample every hour near any drinking-water intake until pH is steady."]
        follow += ["Find the root cause (corrosion, valve failure, overflow) and fix it.",
                   "Fit a fixed pH and conductivity sensor at the outfall so the next leak is seen in minutes.",
                   "Keep sampling until pH stays normal for at least 48 hours."]
    elif kind == "sewage":
        imm += ["Stop or divert the overflow to a treatment plant and tell the authorities.",
                "Advise no swimming, washing or fishing near the affected water, and protect drinking-water intakes.",
                "Check the lake for fish in distress, especially before sunrise when oxygen is lowest."]
        short += ["Add aeration (aerators or fountains) near the affected zone to lift dissolved oxygen.",
                  "Sample dissolved oxygen, ammonia, BOD and coliform bacteria at the twin's top-ranked spots.",
                  "Watch for an algal bloom over the following days, because sewage carries nutrients."]
        follow += ["Repair the sewer or treatment plant fault behind the overflow.",
                   "Add a fixed dissolved-oxygen sensor near the outfall.",
                   "Re-test the lake until oxygen and bacteria counts are back to normal."]
    else:
        imm += ["Stop the muddy discharge at the site and put silt barriers or settling basins in place.",
                "Tell the site owner and the local authority, and check that water intakes can cope with the silt."]
        short += ["Sample turbidity and suspended solids at the twin's top-ranked spots, and watch dissolved oxygen.",
                  "Inspect intake filters, because heavy silt clogs them."]
        follow += ["Add erosion control: covered stockpiles, sediment traps and planted buffer strips along the shore.",
                   "Add a fixed turbidity sensor at the site discharge point."]
    ctx = []
    if w.get("wind_ms") is not None and w.get("wind_dir_deg") is not None:
        to = compass((float(w["wind_dir_deg"]) + 180) % 360)
        ctx.append("Wind from the %s at about %.0f km/h pushes the surface water towards the %s, so the plume leans that way." % (
            compass(w["wind_dir_deg"]), float(w["wind_ms"]) * 3.6, to))
    if (w.get("rain_mm") or 0) > 0:
        ctx.append("Rain is falling (%.1f mm): expect extra runoff, murkier water and faster flushing, and plan for harder field access." % float(w["rain_mm"]))
    if w.get("temp_c") is not None and float(w["temp_c"]) >= 31:
        ctx.append("The air is hot (%.0f C). Warm water holds less oxygen, so fish become stressed at lower pollution levels. Check oxygen early in the morning." % float(w["temp_c"]))
    return {"immediate": imm, "short_term": short, "follow_up": follow, "weather_notes": ctx}
