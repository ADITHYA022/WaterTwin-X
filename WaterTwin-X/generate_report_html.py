"""
WaterTwin-X - renders real_data_report.md as a shareable HTML page, with a
sidebar containing an LLM plain-English explanation of the results.

This is presentation only - it reads the already-generated report and asks
the LLM to explain it. It does not re-run any experiment, touch the GP
engine, or change any number. If llm_narrate.py can't reach the API (no key
set), the sidebar shows a clear placeholder instead of failing silently or
crashing the rest of the page.

Run:  python3 generate_report_html.py
Output: real_data_report.html (open in any browser)
"""

import markdown as md_lib
import llm_narrate

REPORT_MD_PATH = "real_data_report.md"
OUTPUT_PATH = "real_data_report.html"

PAGE_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>WaterTwin-X - Real-Data Validation Report</title>
<style>
  :root {{
    --navy: #0B2A3D; --deep-blue: #0B4F6C; --teal: #1C7293;
    --ice: #CFE8F3; --paper: #F7FAFC; --ink: #13293D;
    --muted: #5B7A8C; --amber: #E8823C;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: -apple-system, "Segoe UI", Calibri, Arial, sans-serif;
    background: var(--paper); color: var(--ink);
  }}
  header {{
    background: var(--navy); color: white; padding: 28px 40px;
  }}
  header h1 {{ margin: 0 0 6px; font-size: 26px; }}
  header p {{ margin: 0; color: var(--ice); font-size: 14px; }}
  .layout {{
    display: flex; align-items: flex-start; gap: 28px;
    max-width: 1200px; margin: 0 auto; padding: 32px 24px 60px;
  }}
  main {{
    flex: 1 1 auto; min-width: 0;
    background: white; border-radius: 12px; padding: 32px 36px;
    box-shadow: 0 2px 12px rgba(11,42,61,0.08);
  }}
  aside {{
    flex: 0 0 320px; position: sticky; top: 24px;
    background: var(--navy); color: var(--ice); border-radius: 12px;
    padding: 22px 24px; box-shadow: 0 4px 16px rgba(11,42,61,0.25);
  }}
  aside h2 {{
    margin: 0 0 4px; font-size: 13px; letter-spacing: 1.5px;
    color: var(--amber); text-transform: uppercase;
  }}
  aside .sub {{ font-size: 11px; color: var(--muted); margin-bottom: 14px; }}
  aside p {{ font-size: 14px; line-height: 1.6; margin: 0 0 12px; }}
  aside .fallback {{
    font-size: 12.5px; line-height: 1.6; color: var(--ice);
    background: rgba(255,255,255,0.06); border-left: 3px solid var(--amber);
    padding: 10px 12px; border-radius: 6px;
  }}
  aside .fallback code {{
    background: rgba(0,0,0,0.3); padding: 1px 5px; border-radius: 4px; font-size: 11.5px;
  }}
  main h1 {{ font-size: 24px; color: var(--navy); border-bottom: 2px solid var(--ice); padding-bottom: 10px; }}
  main h2 {{ font-size: 18px; color: var(--deep-blue); margin-top: 32px; }}
  main p, main li {{ font-size: 14.5px; line-height: 1.65; }}
  main strong {{ color: var(--navy); }}
  main table {{ border-collapse: collapse; width: 100%; margin: 14px 0 20px; font-size: 13.5px; }}
  main th, main td {{ border: 1px solid var(--ice); padding: 8px 10px; text-align: left; }}
  main th {{ background: var(--paper); color: var(--deep-blue); }}
  main tr:nth-child(even) {{ background: #FBFDFE; }}
  @media (max-width: 860px) {{
    .layout {{ flex-direction: column; }}
    aside {{ position: static; width: 100%; flex-basis: auto; }}
  }}
</style>
</head>
<body>
<header>
  <h1>WaterTwin-X: Real-Data Validation Report</h1>
  <p>Generated from real CPCB water-quality data - see report for full source citation</p>
</header>
<div class="layout">
  <main>
    {report_html}
  </main>
  <aside>
    <h2>In plain language</h2>
    <div class="sub">Explained by Claude - narration only, does not affect the results above</div>
    {sidebar_html}
  </aside>
</div>
</body>
</html>
"""

FALLBACK_SIDEBAR = """
<div class="fallback">
  No plain-language explanation is shown here because <code>ANTHROPIC_API_KEY</code>
  is not set in the environment. The report on the left is complete and
  accurate on its own - this sidebar is an optional add-on, not a
  requirement.<br><br>
  To enable it: <code>export ANTHROPIC_API_KEY="sk-ant-..."</code>, then
  re-run <code>python3 generate_report_html.py</code>.
</div>
"""


def render():
    with open(REPORT_MD_PATH) as f:
        report_text = f.read()

    report_html = md_lib.markdown(report_text, extensions=["tables"])

    narration = llm_narrate.narrate_report(report_text)
    if narration:
        # split into paragraphs for readability rather than one dense block
        paragraphs = [p.strip() for p in narration.split("\n") if p.strip()]
        sidebar_html = "\n".join(f"<p>{p}</p>" for p in paragraphs)
    else:
        sidebar_html = FALLBACK_SIDEBAR

    html = PAGE_TEMPLATE.format(report_html=report_html, sidebar_html=sidebar_html)
    with open(OUTPUT_PATH, "w") as f:
        f.write(html)
    print(f"[generate_report_html] Wrote {OUTPUT_PATH}")
    if not narration:
        print("[generate_report_html] Sidebar used the no-API-key fallback - "
              "set ANTHROPIC_API_KEY and re-run to get the real explanation.")


if __name__ == "__main__":
    render()
