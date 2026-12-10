"""
report_pdf.py - downloadable PDF reports for WaterTwin-X.
  live_report(pipeline)  -> bytes : prediction report for the Live Lake (maps, forecasts, sensors, events, accuracy, limits)
  incident_report(dict)  -> bytes : Incident Lab report (from ScenarioRun.report())
  eval_report(markdown)  -> bytes : any of the markdown evaluation reports, with tables
Everything is SIMULATED data unless stated; the PDFs say so on every first page.
"""
import io, math, re, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether
from xml.sax.saxutils import escape

NAVY = colors.HexColor("#0b3a5b"); GREY = colors.HexColor("#5b6770"); LIGHT = colors.HexColor("#eef3f7")
SS = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=SS["Title"], textColor=NAVY, fontSize=20, leading=24, alignment=0)
H2 = ParagraphStyle("H2", parent=SS["Heading2"], textColor=NAVY, fontSize=13, spaceBefore=10, spaceAfter=4)
H3 = ParagraphStyle("H3", parent=SS["Heading3"], textColor=NAVY, fontSize=11, spaceBefore=6, spaceAfter=2)
B = ParagraphStyle("B", parent=SS["BodyText"], fontSize=9.5, leading=13)
SM = ParagraphStyle("SM", parent=B, fontSize=8, leading=10.5, textColor=GREY)
CELL = ParagraphStyle("CELL", parent=B, fontSize=8, leading=10)


def P(t, st=B):
    return Paragraph(t, st)


def esc(x):
    return escape(str(x))


def _footer(title):
    def f(c, d):
        c.saveState(); c.setFont("Helvetica", 7.5); c.setFillColor(GREY)
        c.drawString(15 * mm, 9 * mm, "WaterTwin-X  |  %s  |  simulated data - research prototype, not an operational warning system" % title)
        c.drawRightString(A4[0] - 15 * mm, 9 * mm, "Page %d" % d.page); c.restoreState()
    return f


def _doc(title):
    buf = io.BytesIO()
    return buf, SimpleDocTemplate(buf, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=14 * mm, bottomMargin=16 * mm, title=title, author="WaterTwin-X")


def _table(rows, widths=None, head=True, font=8):
    data = [[c if not isinstance(c, str) else Paragraph(esc(c), CELL) for c in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1 if head else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#c9d3db")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
    if head:
        st += [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
        data[0] = [Paragraph("<font color='white'><b>%s</b></font>" % esc(c), CELL) if isinstance(c, str) else c for c in rows[0]]
        t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle(st)); return t


def _png(fig, maxw=178 * mm):
    from PIL import Image as PI
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=150, bbox_inches="tight"); plt.close(fig); b.seek(0)
    w, h = PI.open(b).size; b.seek(0); k = min(1.0, maxw / (w * 72.0 / 150.0))
    return Image(b, width=w * 72.0 / 150.0 * k, height=h * 72.0 / 150.0 * k)


def _maps(items, mask, cols=3, size=2.3, outline=None):
    """items: list of (title, 15x15 array, cmap, vmin, vmax, unit). Land is blanked using the water mask."""
    rows = (len(items) + cols - 1) // cols
    fig, axs = plt.subplots(rows, cols, figsize=(cols * size, rows * (size + 0.25)), squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for ax, (ttl, arr, cmap, lo, hi, unit) in zip(axs.ravel(), items):
        a = np.ma.array(np.array(arr, dtype=float), mask=~mask if mask is not None else None)
        im = ax.imshow(a, cmap=cmap, vmin=lo, vmax=hi, origin="upper", interpolation="nearest")
        ax.set_title(ttl, fontsize=7.5); cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02); cb.ax.tick_params(labelsize=6)
        if unit:
            cb.set_label(unit, fontsize=6)
    fig.tight_layout(); return _png(fig)


def _line(series, labels, title, ylabel, size=(6.2, 2.2), hlines=None):
    fig, ax = plt.subplots(figsize=size)
    for (x, y), lb in zip(series, labels):
        ax.plot(x, y, label=lb, lw=1.4)
    for v, lb in (hlines or []):
        ax.axhline(v, color="#c0392b", ls="--", lw=0.8); ax.text(ax.get_xlim()[0], v, " " + lb, fontsize=6, color="#c0392b", va="bottom")
    ax.set_title(title, fontsize=8); ax.set_ylabel(ylabel, fontsize=7); ax.set_xlabel("minutes", fontsize=7); ax.tick_params(labelsize=6)
    if len(labels) > 1:
        ax.legend(fontsize=6)
    ax.grid(alpha=0.25); fig.tight_layout(); return _png(fig, 150 * mm)


def _cover(story, title, sub, note):
    story += [P(title, H1), P(sub, SM), Spacer(1, 4),
              Table([[P(note, B)]], colWidths=[180 * mm], style=TableStyle([("BACKGROUND", (0, 0), (-1, -1), LIGHT), ("BOX", (0, 0), (-1, -1), 0.5, NAVY), ("LEFTPADDING", (0, 0), (-1, -1), 6), ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)])), Spacer(1, 6)]


# ============================================================================ LIVE LAKE
def live_report(live):
    from engine import PARAMS
    from pipeline import CHECK, HORIZONS
    tw, lk = live.twin, live.lake
    mask = lk.mask; truth = lk.fields()
    now = time.strftime("%d %b %Y, %H:%M")
    buf, doc = _doc("WaterTwin-X live prediction report"); S = []
    _cover(S, "Live lake prediction report", "Generated %s  |  lake: %s  |  simulated minute %d (hour %.1f)  |  policy: %s" % (now, lk.ref["name"], lk.t_min, lk.t_min / 60.0, live.policy),
           "<b>What this is.</b> A snapshot of what the AI water twin believes and predicts right now. The lake, the sensors and the pollution are <b>simulated</b>, "
           "and the lake outline is approximate. The twin never sees the hidden truth; the truth is used here only to score it.")
    last = live.log[-1] if live.log else {}
    unsafe_now = int(last.get("belief_unsafe", 0)); truth_n = int(last.get("truth_unsafe", 0))
    p1 = live.p_unsafe.get(60); n60 = int(((p1 >= 0.5) & mask).sum()) if p1 is not None else 0
    S += [P("1. Summary", H2)]
    status = "ALARM raised at minute %d." % live.alarm_t if live.alarm_t is not None else "No alarm raised."
    S.append(_table([["Item", "Value"],
                     ["Alarm status", status],
                     ["Cells the twin believes are unsafe now", "%d of %d water cells" % (unsafe_now, int(mask.sum()))],
                     ["Cells forecast as more likely than not unsafe in 1 hour", "%d" % n60],
                     ["Active pollution sources (hidden from the twin)", "%d" % len(lk.sources)],
                     ["Grab samples taken so far", "%d" % len(live.picks)],
                     ["Sensors online", "%d of %d" % (sum(1 for s in live.net.status(lk.t_min) if s["online"] and s["active"]), len(live.net.sensors))]],
                    [75 * mm, 105 * mm]))
    # --- current maps
    S.append(P("2. Current water quality (what the twin believes)", H2))
    S.append(P("Maps interpolate what the sensors and grab samples have seen. Blank = land.", SM))
    items = []
    cm = {"do": "RdYlBu", "ph": "PiYG", "turbidity": "YlOrBr"}
    rng = {"do": (0, 10), "ph": (4, 10), "turbidity": (0, 60)}
    for k in CHECK:
        items.append((PARAMS[k]["label"], tw.pred[k], cm[k], rng[k][0], rng[k][1], PARAMS[k]["unit"]))
    S.append(_maps(items, mask))
    # --- forecast maps
    S.append(P("3. Forecasts: dissolved oxygen at +30, +60, +180 minutes", H2))
    S.append(P("Method: <b>%s</b>. Honest note: in our tests this forecast was no better than simply assuming 'nothing changes' (persistence) at these horizons; its value is the chance-of-unsafe and uncertainty layers, not sharper numbers." % esc(live.fmethod), SM))
    items = [("DO, %d min ahead" % h, live.fcs[h]["mean"]["do"], "RdYlBu", 0, 10, "mg/L") for h in HORIZONS if h in live.fcs]
    S.append(_maps(items, mask))
    items = [("Chance unsafe, %d min" % h, live.p_unsafe[h], "Reds", 0, 1, "prob.") for h in HORIZONS if h in live.p_unsafe]
    S.append(_maps(items, mask))
    # --- uncertainty and arrival
    S.append(P("4. Uncertainty, forecast value and arrival times", H2))
    arr = live.fc.arrival_times(tw.pred, tw.uncertainty) if live.fv is not None and np.any(live.fv > 0) else np.full(mask.shape, np.nan)
    items = [("Uncertainty (DO)", tw.uncertainty["do"], "Purples", None, None, "std"),
             ("Forecast value (where a reading helps most)", live.fv, "Greens", 0, max(0.05, float(np.nanmax(live.fv))), ""),
             ("Earliest expected arrival of unsafe water (min)", arr, "cool", 0, 180, "min")]
    S.append(_maps(items, mask))
    ar = [(r, c, float(arr[r, c])) for r in range(arr.shape[0]) for c in range(arr.shape[1]) if mask[r, c] and not np.isnan(arr[r, c])]
    ar.sort(key=lambda x: x[2])
    if ar:
        S.append(_table([["Row", "Col", "Expected minutes until unsafe"]] + [[str(r), str(c), "%.0f" % m] for r, c, m in ar[:12]], [25 * mm, 25 * mm, 70 * mm]))
    else:
        S.append(P("No cell is currently expected to turn unsafe within the forecast window.", B))
    # --- next sample
    S.append(P("5. Recommended next sample", H2))
    ex = live.explain()
    if ex:
        S.append(P("Take the next grab sample at <b>row %d, column %d</b>. %s" % (ex["row"], ex["col"], esc(ex["text"])), B))
    else:
        S.append(P("No recommendation available yet.", B))
    # --- sensors
    S.append(P("6. Sensor network", H2))
    rows = [["Sensor", "Position (x, y)", "Cell", "Parameters", "Every", "Status"]]
    for s in live.net.status(lk.t_min):
        rows.append([s["id"], "%.2f, %.2f" % (s["x"], s["y"]), "%d, %d" % (s["row"], s["col"]), ", ".join(s["parameters"]), "%d min" % s["interval_min"],
                     ("online" if s["online"] else "OFFLINE") + ("" if s["active"] else " (switched off)")])
    S.append(_table(rows, [30 * mm, 30 * mm, 16 * mm, 56 * mm, 16 * mm, 32 * mm]))
    S.append(P("Recent readings (latest 15)", H3))
    rr = live.readings[-15:][::-1]
    S.append(_table([["Minute", "Sensor", "Parameter", "Value", "Quality"]] + [[str(int(r["t_min"])), r["sensor_id"], r["parameter"], ("%.2f" % r["value"]) if r["value"] is not None and not math.isnan(r["value"]) else "no data", r["quality"]] for r in rr],
                    [22 * mm, 40 * mm, 34 * mm, 28 * mm, 30 * mm]) if rr else P("No readings yet.", B))
    # --- events
    S.append(P("7. Alert and event history", H2))
    ev = live.events[-40:]
    S.append(_table([["Minute", "Type", "What happened"]] + [[str(int(e["t_min"])), e["type"], e["text"]] for e in ev], [22 * mm, 24 * mm, 134 * mm]) if ev else P("No events yet. Press Run in the Live Lake tab.", B))
    # --- accuracy
    S.append(P("8. How accurate has it been? (scored against the hidden truth)", H2))
    if live.log:
        t = [l["t_min"] for l in live.log]
        S.append(_line([(t, [l["spatial_error"] for l in live.log])], ["whole-lake error"], "Whole-lake error over time (lower is better)", "normalised error"))
        S.append(_line([(t, [l["truth_unsafe"] for l in live.log]), (t, [l["belief_unsafe"] for l in live.log])], ["truly unsafe cells", "cells the twin believes unsafe"], "Unsafe cells: truth vs belief", "cells"))
        S.append(_table([["Measure", "Latest"], ["Whole-lake error", "%.3f" % last["spatial_error"]] if last.get("spatial_error") is not None else ["Whole-lake error", "-"],
                         ["Region overlap (F1) with the true unsafe area", "%.2f" % last["f1"] if last.get("f1") is not None else "no unsafe area yet"],
                         ["Forecast error, 60 min: persistence vs transport", "%s vs %s" % tuple("%.3f" % np.mean(live.fc_err[m][60]) if live.fc_err[m][60] else "-" for m in ("persistence", "transport"))]], [95 * mm, 85 * mm]))
    else:
        S.append(P("Run the live lake for a few steps to see accuracy.", B))
    # --- limits
    S.append(P("9. Method and limits", H2))
    for t in ["Spatial maps come from a Gaussian-process model fitted to sensor readings and grab samples; forecasts come from a separate transport model that is deliberately given an imperfect flow assumption.",
              "In our fresh-seed tests (24 simulated leaks) forecast-aware sampling found the polluted region better than random sampling (region F1 0.24 vs 0.11); it did not reduce whole-lake map error and the forecast was not better than persistence.",
              "All numbers here come from a virtual lake. Real-lake accuracy has not been shown. Do not use this report for real safety decisions."]:
        S.append(P("&bull; " + esc(t), B))
    doc.build(S, onFirstPage=_footer("Live prediction report"), onLaterPages=_footer("Live prediction report")); return buf.getvalue()


# ============================================================================ INCIDENT
def incident_report(r):
    if not r or r.get("error"):
        raise ValueError("no incident has been run yet")
    m, pk, det, pj = r["meta"], r["peak"], r["detection"], r["projection"]
    buf, doc = _doc("WaterTwin-X incident report"); S = []
    _cover(S, "Incident report: " + m["title"], "Generated %s  |  %d steps of %d min  |  leak from step %s to %s" % (time.strftime("%d %b %Y, %H:%M"), m["ticks"], m["tick_minutes"], m["leak_start"], m["leak_end"]),
           "<b>What happened.</b> %s This is a <b>simulated</b> incident." % esc(m["what"]))
    S.append(P("1. Key numbers", H2))
    f = lambda x, u="": "not detected" if x is None else "%s%s" % (x, u)
    S.append(_table([["Item", "Value"],
                     ["Detection delay, WaterTwin-X", f(det["delay_minutes"], " min")], ["Detection delay, random sampling", f(det["delay_minutes_random"], " min")],
                     ["First alert", f(det["alert_delay_minutes"], " min after leak start")], ["Measurements used", str(det["measurements_used"])],
                     ["Peak unsafe cells (truth)", "%s at minute %s" % (pk["truth_unsafe"], pk["minutes"])], ["Lowest oxygen / pH / highest turbidity", "%.1f mg/L / %.1f / %.0f NTU" % (pk["min_do"], pk["min_ph"], pk["max_turb"])],
                     ["Fish stress (share of lake)", "%.0f%%" % pk["do_stress_pct"]],
                     ["Recovery after the leak is stopped", f(pj["recovery_minutes_after_run"], " min")],
                     ["Final map error: twin vs random", "%.3f vs %.3f" % (r["final"]["error"], r["final"]["error_random"])]], [85 * mm, 95 * mm]))
    ms = r["metrics"]; t = [x["minutes"] for x in ms]
    S.append(P("2. Timeline", H2))
    S.append(_line([(t, [x["truth_unsafe"] for x in ms]), (t, [x["belief_unsafe"] for x in ms])], ["truly unsafe cells", "cells the twin believes unsafe"], "Unsafe cells over time", "cells"))
    S.append(_line([(t, [x["error"] for x in ms]), (t, [x["error_random"] for x in ms])], ["WaterTwin-X", "random"], "Map error over time", "normalised error"))
    S.append(_line([(t, [x["min_do"] for x in ms])], ["lowest DO"], "Lowest dissolved oxygen in the lake", "mg/L", hlines=[(3.0, "unsafe below 3")]))
    S.append(P("3. Where to sample next", H2))
    ex = r.get("explain_next") or {}
    if ex.get("text"):
        S.append(P(esc(ex["text"]), B))
    top = r.get("top_next") or []
    if top:
        S.append(_table([["Rank", "Row", "Col", "Parameter", "Chance unsafe"]] + [[str(i + 1), str(c.get("row", "-")), str(c.get("col", "-")), str(c.get("label", "-")), "%.0f%%" % (100 * c["p_unsafe"]) if "p_unsafe" in c else "-"] for i, c in enumerate(top)], [20 * mm, 20 * mm, 20 * mm, 50 * mm, 35 * mm]))
    S.append(P("4. Recommended response", H2))
    adv = r.get("advice", {})
    for key, ttl in (("immediate", "Immediately"), ("short_term", "Next hours"), ("follow_up", "Follow-up"), ("weather_notes", "Weather notes")):
        if adv.get(key):
            S.append(P(ttl, H3))
            for a in adv[key]:
                S.append(P("&bull; " + esc(a), B))
    S.append(P("General good practice only; confirm with the responsible authority. If nothing is done, the model projects %s%% of the lake at risk after 24 h." % esc(pj["if_not_stopped_next_24h_pct"]) if pj.get("if_not_stopped_next_24h_pct") is not None else "General good practice only; confirm with the responsible authority.", SM))
    S.append(P("5. Limits", H2)); S.append(P("&bull; Simulated incident on an approximate lake. If the polluting factory is not registered as a known risk source, the twin can be slower than random sampling; registered sources are a disclosed design option, not a free advantage.", B))
    doc.build(S, onFirstPage=_footer("Incident report"), onLaterPages=_footer("Incident report")); return buf.getvalue()


# ============================================================================ MARKDOWN -> PDF
def _inline(s):
    s = esc(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s); s = re.sub(r"`(.+?)`", r"<font face='Courier'>\1</font>", s); s = re.sub(r"(?<!\*)\*(?!\*)(.+?)\*(?!\*)", r"<i>\1</i>", s)
    return s


def eval_report(md, title="WaterTwin-X evaluation report"):
    buf, doc = _doc(title); S = []; lines = md.splitlines(); i = 0
    S.append(P(esc(title), H1)); S.append(P("Generated %s. Simulated-data evaluation; read the confidence intervals, not just the averages." % time.strftime("%d %b %Y"), SM))
    while i < len(lines):
        ln = lines[i].rstrip()
        if ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                    rows.append(cells)
                i += 1
            n = max(len(r) for r in rows); rows = [r + [""] * (n - len(r)) for r in rows]
            data = [[Paragraph(("<font color='white'><b>%s</b></font>" if k == 0 else "%s") % _inline(c), CELL) for c in r] for k, r in enumerate(rows)]
            t = Table(data, colWidths=[180 * mm / n] * n, repeatRows=1)
            t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#c9d3db")), ("BACKGROUND", (0, 0), (-1, 0), NAVY), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                   ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]))
            S += [t, Spacer(1, 5)]; continue
        if ln.startswith("# "):
            S.append(P(_inline(ln[2:]), H2))
        elif ln.startswith("## "):
            S.append(P(_inline(ln[3:]), H2))
        elif ln.startswith("###"):
            S.append(P(_inline(ln.lstrip("# ")), H3))
        elif re.match(r"^\s*[-*] ", ln):
            S.append(P("&bull; " + _inline(re.sub(r"^\s*[-*] ", "", ln)), B))
        elif ln.strip():
            S.append(P(_inline(ln), B))
        i += 1
    doc.build(S, onFirstPage=_footer("Evaluation report"), onLaterPages=_footer("Evaluation report")); return buf.getvalue()
