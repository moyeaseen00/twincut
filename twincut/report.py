"""One self-contained HTML report (images embedded) next to report.json and side_by_side.mp4."""
import base64
import glob
import html
import os

COLORS = {"PASS": "#1f9d55", "FAIL": "#d64545", "CHECK": "#d69e2e", "INFO": "#4a6fa5"}


def _img(path):
    return "data:image/jpeg;base64," + base64.b64encode(open(path, "rb").read()).decode()


def _curve_svg(curve, worst, w=900, h=160):
    if not curve:
        return ""
    t0, t1 = curve[0][0], max(curve[-1][0], curve[0][0] + 1e-3)
    m = max(d for _, d in curve) or 1
    pts = " ".join(f"{(t - t0) / (t1 - t0) * w:.1f},{h - d / m * (h - 10):.1f}" for t, d in curve)
    marks = "".join(f'<line x1="{(x["time"] - t0) / (t1 - t0) * w:.1f}" y1="0" x2="{(x["time"] - t0) / (t1 - t0) * w:.1f}" '
                    f'y2="{h}" stroke="#d64545" stroke-dasharray="3,3"/>' for x in worst)
    return (f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" role="img" aria-label="difference over time">'
            f'<polyline fill="none" stroke="#7aa2f7" stroke-width="2" points="{pts}"/>{marks}</svg>'
            f'<div class="axis"><span>{t0:.1f} s</span><span>{t1:.1f} s</span></div>')


def write_html(rep, out):
    counts = {k: sum(c["status"] == k for c in rep["checks"]) for k in COLORS}
    verdict = "Matches the reference" if counts["FAIL"] == 0 and counts["CHECK"] == 0 else \
        ("Close: look at the flagged moments" if counts["FAIL"] == 0 else f"{counts['FAIL']} check(s) failed")
    rows = "".join(
        f'<tr><td>{html.escape(c["check"])}</td><td><span class="pill" style="background:{COLORS[c["status"]]}">{c["status"]}</span></td>'
        f'<td>{html.escape(str(c["value"]))}</td><td class="hint">{html.escape(c["hint"])}</td></tr>' for c in rep["checks"])
    moments = "".join(
        f'<figure><img src="{_img(p)}" alt="moment"><figcaption>{float(os.path.basename(p)[7:-4]):.2f} s</figcaption></figure>'
        for p in sorted(glob.glob(os.path.join(out, "moment_*.jpg"))))
    def num(v, fmt):
        return "-" if v is None else format(v, fmt)
    cuts = "".join(f'<tr><td>{num(c["ref"], ".3f")}</td><td>{num(c["ours"], ".3f")}</td><td>{num(c["delta"], "+.3f")}</td>'
                   f'<td>{"ok" if c["ok"] else "off"}</td></tr>' for c in rep["cuts"]) \
        or '<tr><td colspan="4">no cuts in the reference</td></tr>'
    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>twincut report</title><style>
body{{font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:#0f1115;color:#e6e6e6;margin:0;padding:24px;max-width:1100px;margin:auto}}
h1{{font-size:22px;margin:0 0 4px}} h2{{font-size:17px;margin:28px 0 8px;color:#b8c0cc}}
.sub{{color:#8a93a0;font-size:13px}} .verdict{{font-size:20px;margin:16px 0;padding:14px 18px;border-radius:10px;background:#181b22}}
table{{width:100%;border-collapse:collapse}} td,th{{padding:7px 8px;border-bottom:1px solid #232733;text-align:left;vertical-align:top}}
.pill{{color:#fff;border-radius:999px;padding:2px 10px;font-size:12px;font-weight:600}} .hint{{color:#8a93a0;font-size:13px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:12px}} figure{{margin:0}} img{{width:100%;border-radius:8px}}
figcaption{{color:#8a93a0;font-size:12px}} .axis{{display:flex;justify-content:space-between;color:#8a93a0;font-size:12px}}
video{{width:100%;border-radius:8px;background:#000}} a{{color:#7aa2f7}}</style></head><body>
<h1>twincut report</h1><div class="sub">reference: {html.escape(rep["ref"])} &middot; ours: {html.escape(rep["ours"])}</div>
<div class="verdict">{html.escape(verdict)} &nbsp; <span class="sub">PASS {counts["PASS"]} &middot; FAIL {counts["FAIL"]} &middot; CHECK {counts["CHECK"]}</span></div>
<h2>Checks</h2><table><tr><th>Check</th><th></th><th>Result</th><th>Target</th></tr>{rows}</table>
<h2>Difference over time</h2><div class="sub">shape and pose difference at the same moment (colour grading removed); red lines = worst moments</div>{_curve_svg(rep["drift_curve"], rep["worst_moments"])}
<h2>Worst moments (reference | ours)</h2><div class="grid">{moments}</div>
<h2>Cuts</h2><table><tr><th>reference (s)</th><th>ours (s)</th><th>delta</th><th></th></tr>{cuts}</table>
<h2>Side by side</h2><video src="{html.escape(rep["side_by_side"])}" controls playsinline></video>
<p class="sub">Numbers flag where to look; they never replace watching both videos at full speed. Made with twincut.</p>
</body></html>"""
    open(os.path.join(out, "report.html"), "w", encoding="utf-8").write(doc)
