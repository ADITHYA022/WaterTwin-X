"""
WaterTwin-X prototype - local API server.

Uses only Python's standard library (http.server) so there's nothing extra
to install beyond scikit-learn/numpy, which are already needed for engine.py.

Run:  python3 server.py
Then open frontend/index.html in a browser (it talks to http://localhost:8765).
"""

import json
import threading
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from engine import WaterTwin, GRID_N, PARAMS
from scenario import ScenarioRun, SCENARIOS
from pipeline import Pipeline, POLICIES
from lake import PollutionSource, LAKES

warnings.filterwarnings("ignore")  # quiet GP hyperparameter-bound convergence chatter

PORT = 8765
twin = WaterTwin(seed=7, n_initial=7)              # the "hero" twin - priority sampling
shadow_twin = WaterTwin(seed=7, n_initial=7)        # baseline - random sampling, for the live comparison chart
error_log = {"priority": [twin.total_error()], "random": [shadow_twin.total_error()]}
weather = {}                                        # latest local weather sent by the viewer (live data), used on the next reset / scenario
scn = None                                          # the running Scenario Lab run, if any
live = None                                         # the Live Lake pipeline: virtual lake + virtual sensors + AI + forecasts
state_lock = threading.Lock()  # ThreadingHTTPServer means concurrent requests are possible -
                                # guard the shared twin/shadow_twin/error_log against races


def _live_payload(param="do"):
    t = live.twin.state()
    errs = [l["spatial_error"] for l in live.log]
    t["total_error"] = errs[-1] if errs else 0.0         # scored against the hidden truth by the evaluator, never used for decisions
    return {"twin": t, "error_log": {"priority": errs, "random": []}, "live": live.snapshot(param), "log": live.log[-80:]}


def _truth():
    """The true (hidden) fields, for the optional "show hidden truth" view and click-inspect."""
    return {k: [[round(float(v), 2) for v in row] for row in f] for k, f in twin.true_fields.items()}


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, payload, status=200):
        if isinstance(payload.get("error_log"), dict):   # live "unsafe spots measured" counter, twin vs random
            payload["error_log"]["unsafe"] = {"priority": twin.unsafe_measured(), "random": shadow_twin.unsafe_measured()}
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self):
        length = int(self.headers.get("Content-Length", 0))
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {}

    def do_OPTIONS(self):
        self._send_json({})

    def do_GET(self):
        try:
            if self.path == "/state":
                with state_lock:
                    self._send_json({"twin": twin.state(), "error_log": error_log})
            elif self.path == "/weather":
                self._send_json({"weather": weather})
            elif self.path.startswith("/live/snapshot"):
                param = self.path.split("param=")[1].split("&")[0] if "param=" in self.path else "do"
                with state_lock:
                    self._send_json(_live_payload(param) if live else {"error": "start the live lake first"}, status=200 if live else 409)
            elif self.path == "/live/eval":
                import os
                f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "forecast_eval_report.md")
                self._send_json({"report": open(f).read() if os.path.exists(f) else "The comparison has not been run yet (python3 eval_forecast.py run 1 16, then report)."})
            elif self.path.startswith("/report/"):
                self._report_pdf()
            elif self.path == "/scenario/report":
                with state_lock:
                    self._send_json(scn.report() if scn else {"error": "no scenario has been run yet"}, status=200 if scn else 409)
            elif self._serve_static():
                pass
            else:
                self._send_json({"error": "not found"}, status=404)
        except Exception as e:
            self._send_json({"error": str(e)}, status=500)

    def _send_pdf(self, data, name):
        self.send_response(200)
        self.send_header("Content-Type", "application/pdf")
        self.send_header("Content-Disposition", 'attachment; filename="%s"' % name)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _report_pdf(self):
        import os, time
        try:
            import report_pdf as RP
        except ImportError:
            self._send_json({"error": "PDF export needs reportlab and matplotlib (pip install reportlab matplotlib). Use the Print view instead."}, status=501)
            return
        stamp = time.strftime("%Y%m%d-%H%M"); path = self.path.split("?")[0]
        here = os.path.dirname(os.path.abspath(__file__))
        if path == "/report/live.pdf":
            if live is None:
                self._send_json({"error": "start the live lake first"}, status=409); return
            with state_lock:
                data = RP.live_report(live)
            self._send_pdf(data, "watertwin-live-%s.pdf" % stamp)
        elif path == "/report/incident.pdf":
            with state_lock:
                rep = scn.report() if scn else None
                if not rep or rep.get("error"):
                    self._send_json({"error": "run an incident first"}, status=409); return
                data = RP.incident_report(rep)
            self._send_pdf(data, "watertwin-incident-%s.pdf" % stamp)
        elif path == "/report/eval.pdf":
            files = {"final": ("forecast_eval_report_final_seeds33-56.md", "Forecast-aware evaluation, fresh seeds 33-56"),
                     "dev": ("forecast_eval_report.md", "Forecast-aware evaluation, development seeds"),
                     "sensors": ("sensor_budget_study.md", "Sensor budget and placement study")}
            key = self.path.split("name=")[1].split("&")[0] if "name=" in self.path else "final"
            if key not in files or not os.path.exists(os.path.join(here, files[key][0])):
                self._send_json({"error": "that report is not available"}, status=404); return
            self._send_pdf(RP.eval_report(open(os.path.join(here, files[key][0])).read(), files[key][1]), "watertwin-%s-%s.pdf" % (key, stamp))
        else:
            self._send_json({"error": "not found"}, status=404)

    def _serve_static(self):
        """Serve the viewer itself (browsers block local ES-module files opened from disk). Whitelist only."""
        import os
        path = self.path.split("?")[0]
        if path in ("", "/"): path = "/index.html"
        here = os.path.dirname(os.path.abspath(__file__))
        ok = path in ("/index.html", "/index_offline.html") or (path.startswith("/vendor/") and path.endswith(".js") and ".." not in path)
        full = os.path.join(here, path.lstrip("/"))
        if not ok or not os.path.isfile(full):
            return False
        ctype = "text/html; charset=utf-8" if path.endswith(".html") else "text/javascript; charset=utf-8"
        data = open(full, "rb").read()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        return True

    def do_POST(self):
        global twin, shadow_twin, error_log, weather, scn, live
        try:
            body = self._read_json_body()

            if self.path == "/step":
                with state_lock:
                    idx = twin.step("priority")
                    shadow_twin.step("random")
                    if idx is None:
                        self._send_json({"error": "grid fully sampled - nothing left to check", "twin": twin.state(), "error_log": error_log}, status=409)
                        return
                    error_log["priority"].append(twin.total_error())
                    error_log["random"].append(shadow_twin.total_error())
                    self._send_json({"twin": twin.state(), "error_log": error_log})

            elif self.path == "/manual":
                row, col, field, value = body.get("row"), body.get("col"), body.get("field"), body.get("value")
                if row is None or col is None or field is None or value is None:
                    self._send_json({"error": "row, col, field, value required"}, status=400)
                    return
                row, col, value = int(row), int(col), float(value)
                if not (0 <= row < GRID_N and 0 <= col < GRID_N):
                    self._send_json({"error": f"row/col must be within 0..{GRID_N-1}"}, status=400)
                    return
                if field not in twin.params:
                    self._send_json({"error": f"field must be one of {list(twin.params)}"}, status=400)
                    return
                with state_lock:
                    twin.manual_edit(row, col, field, value)
                    self._send_json({"twin": twin.state(), "error_log": error_log})

            elif self.path == "/reset":
                seed = int(body.get("seed", 7))
                policy = body.get("policy", twin.policy)
                if policy not in ("gated", "blend"):
                    self._send_json({"error": "policy must be 'gated' or 'blend'"}, status=400)
                    return
                temporal = bool(body.get("temporal", twin.temporal))
                hab = bool(body.get("hab", getattr(twin, "hab", False)))
                spt = max(1, min(10, int(body.get("sensors_per_tick", twin.sensors_per_tick))))
                with state_lock:
                    scn = None
                    twin = WaterTwin(seed=seed, n_initial=7, policy=policy, temporal=temporal, sensors_per_tick=spt, hab=hab, env=weather)
                    shadow_twin = WaterTwin(seed=seed, n_initial=7, temporal=temporal, sensors_per_tick=spt, hab=hab, env=weather)
                    error_log = {"priority": [twin.total_error()], "random": [shadow_twin.total_error()]}
                    self._send_json({"twin": twin.state(), "error_log": error_log})

            elif self.path == "/weather":
                keep = ("temp_c", "wind_ms", "wind_dir_deg", "rain_mm", "cloud_pct", "is_day", "place", "source", "time")
                with state_lock:
                    weather = {k: body[k] for k in keep if k in body}
                self._send_json({"weather": weather})

            elif self.path == "/live/start":
                policy = body.get("policy", "forecast")
                if policy not in POLICIES:
                    self._send_json({"error": "policy must be one of %s" % POLICIES}, status=400)
                    return
                with state_lock:
                    live = Pipeline(seed=int(body.get("seed", 7)), weather=weather, sources=[], policy=policy, budget=int(body.get("budget", 1)),
                                    fusion=(body.get("fusion") if body.get("fusion") in ("anomaly", "region") else False), age_sigma=0.02 if body.get("fusion") == "anomaly" else 0.0, lake_key=body.get("lake", "chembarambakkam"))
                    self._send_json(_live_payload(body.get("param", "do")))

            elif self.path == "/live/tick":
                if live is None:
                    self._send_json({"error": "start the live lake first"}, status=409)
                    return
                with state_lock:
                    for _ in range(max(1, min(6, int(body.get("n", 1))))):
                        live.tick()
                    self._send_json(_live_payload(body.get("param", "do")))

            elif self.path == "/live/source":
                if live is None:
                    self._send_json({"error": "start the live lake first"}, status=409)
                    return
                try:
                    with state_lock:
                        t = live.lake.t_min
                        live.lake.add_source(PollutionSource("src%d" % (len(live.lake.sources) + 1), body.get("kind", "acid"), float(body.get("x", 0.05)), float(body.get("y", 0.3)),
                                                             rate=float(body.get("rate", 1.0)), start_min=t, end_min=t + float(body.get("minutes", 360))))
                        live.add_event("source", "Injected a %s source at (%.2f, %.2f) for %d min." % (body.get("kind", "acid"), float(body.get("x", 0.05)), float(body.get("y", 0.3)), int(float(body.get("minutes", 360)))))
                        self._send_json(_live_payload(body.get("param", "do")))
                except ValueError as e:
                    self._send_json({"error": str(e)}, status=400)

            elif self.path == "/live/sensor":
                if live is None:
                    self._send_json({"error": "start the live lake first"}, status=409)
                    return
                with state_lock:
                    try:
                        live.net.set_active(body.get("id"), bool(body.get("active", True)))
                    except KeyError:
                        self._send_json({"error": "unknown sensor id"}, status=404)
                        return
                    self._send_json(_live_payload(body.get("param", "do")))

            elif self.path == "/scenario/start":
                kind = body.get("kind", "acid")
                if kind not in SCENARIOS:
                    self._send_json({"error": "kind must be one of %s" % list(SCENARIOS)}, status=400)
                    return
                with state_lock:
                    scn = ScenarioRun(kind, weather, ticks=int(body.get("ticks", 90)))
                    twin, shadow_twin = scn.twin, scn.shadow
                    error_log = {"priority": [twin.total_error()], "random": [shadow_twin.total_error()]}
                    self._send_json({"twin": twin.state(), "error_log": error_log, "scenario": {"meta": scn.meta(), "plume": scn.plume(), "truth": _truth()}})

            elif self.path == "/scenario/tick":
                with state_lock:
                    if scn is None:
                        self._send_json({"error": "start a scenario first"}, status=409)
                        return
                    measure = bool(body.get("measure", True))
                    res = scn.advance(measure)
                    if res is None:
                        self._send_json({"error": "scenario finished", "finished": True}, status=409)
                        return
                    if measure:
                        error_log["priority"].append(twin.total_error())
                        error_log["random"].append(shadow_twin.total_error())
                    self._send_json({"twin": twin.state(), "error_log": error_log,
                                     "scenario": {"tick": scn.tick, "metrics": res["metrics"], "events": res["events"],
                                                  "plume": scn.plume(), "truth": _truth(), "finished": scn.tick >= scn.ticks}})

            else:
                self._send_json({"error": "not found"}, status=404)
        except Exception as e:
            self._send_json({"error": str(e)}, status=500)

    def log_message(self, fmt, *args):
        print("[server]", fmt % args)


if __name__ == "__main__":
    print(f"WaterTwin-X backend running on localhost, port {PORT} (local use only)")
    print("Endpoints: POST /live/start | POST /live/tick | POST /live/source | POST /live/sensor | GET /live/snapshot | GET /live/eval | GET /state | POST /step | POST /manual | POST /reset | POST /weather | POST /scenario/start | POST /scenario/tick | GET /scenario/report")
    ThreadingHTTPServer(("localhost", PORT), Handler).serve_forever()

