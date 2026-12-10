"""
sensors.py - VIRTUAL SENSOR NETWORK, independent of the AI.

A sensor asks the lake for the value at its location and time, adds noise, and may fail or go missing.
The output is a plain list of reading dicts, so a real sensor feed (MQTT, HTTP, CSV) can later be swapped in
without touching the AI:

    {"sensor_id": "S1", "t_min": 35.0, "x": 0.15, "y": 0.30, "row": 4, "col": 2,
     "parameter": "do", "value": 6.82, "quality": "ok"}          # quality: "ok" | "missing" (value is None)

The only thing a sensor needs from a lake is lake.value_at(parameter, x, y).
"""
import json
import zlib
import numpy as np

GRID_N = 15
LIMITS = {"ph": (0.0, 14.0), "do": (0.0, 25.0), "turbidity": (0.0, 2000.0)}


class VirtualSensor:
    def __init__(self, cfg, seed=0):
        self.id = cfg["id"]; self.x, self.y = float(cfg["x"]), float(cfg["y"])
        self.parameters = list(cfg.get("parameters", ["do", "ph", "turbidity", "temp"]))
        self.interval_min = float(cfg.get("interval_min", 5)); self.active = bool(cfg.get("active", True))
        self.noise = dict(cfg.get("noise", {})); self.dropout_prob = float(cfg.get("dropout_prob", 0.0))
        self.offline = [tuple(w) for w in cfg.get("offline", [])]
        self.last_t = None
        self.rng = np.random.default_rng(zlib.crc32(("%s|%s" % (self.id, seed)).encode()))
        self.cell = (int(round(self.y * (GRID_N - 1))), int(round(self.x * (GRID_N - 1))))

    def is_offline(self, t_min):
        return (not self.active) or any(a <= t_min < b for a, b in self.offline)

    def due(self, t_min):
        return self.last_t is None or t_min - self.last_t >= self.interval_min - 1e-9

    def read(self, lake, t_min):
        """-> list of reading dicts (empty if it is not time yet or the sensor is off)."""
        if not self.due(t_min) or self.is_offline(t_min):
            return []
        self.last_t = t_min
        out = []
        for p in self.parameters:
            if self.rng.random() < self.dropout_prob:
                v, q = None, "missing"
            else:
                v = lake.value_at(p, self.x, self.y) + self.rng.normal(0, self.noise.get(p, 0.0))
                lo, hi = LIMITS.get(p, (-1e9, 1e9)); v, q = float(min(hi, max(lo, v))), "ok"
            out.append({"sensor_id": self.id, "t_min": float(t_min), "x": self.x, "y": self.y, "row": self.cell[0], "col": self.cell[1],
                        "parameter": p, "value": v, "quality": q})
        return out

    def status(self, t_min):
        return {"id": self.id, "x": self.x, "y": self.y, "row": self.cell[0], "col": self.cell[1], "active": self.active,
                "online": not self.is_offline(t_min), "parameters": self.parameters, "interval_min": self.interval_min, "last_t_min": self.last_t}


class SensorNetwork:
    def __init__(self, sensors, seed=0):
        self.sensors = {s.id: s for s in sensors}
        self.seed = seed

    @classmethod
    def from_json(cls, path="sensors.json", seed=0):
        with open(path) as f:
            cfg = json.load(f)
        return cls([VirtualSensor(c, seed) for c in cfg["sensors"]], seed)

    @classmethod
    def from_list(cls, cfgs, seed=0):
        return cls([VirtualSensor(c, seed) for c in cfgs], seed)

    def poll(self, lake, t_min):
        out = []
        for s in self.sensors.values():
            out += s.read(lake, t_min)
        return out

    def set_active(self, sensor_id, active):
        self.sensors[sensor_id].active = bool(active)

    def status(self, t_min):
        return [s.status(t_min) for s in self.sensors.values()]
