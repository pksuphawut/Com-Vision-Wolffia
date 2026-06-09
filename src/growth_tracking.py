"""
Growth Tracking — Wolffia Computer Vision Project
Task 3: วิเคราะห์การเปลี่ยนแปลง coverage และ density ตามลำดับภาพ (snapshot series)

Usage:
    python src/growth_tracking.py          # วิเคราะห์ → JSON + charts + HTML
    python src/growth_tracking.py --show   # แสดงกราฟด้วย matplotlib window
"""

import json
import base64
import io
import re
from pathlib import Path
from datetime import datetime

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches

# ── Thai font setup ─────────────────────────────────────────────────────────────
matplotlib.rcParams["font.family"] = ["TH Sarabun New", "Sarabun", "Tahoma", "DejaVu Sans"]

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).parent.parent
COV_JSON  = ROOT / "outputs" / "coverage_results.json"
DENS_JSON = ROOT / "outputs" / "density" / "density_summary.json"
OUT_DIR   = ROOT / "outputs" / "growth"
OUT_JSON  = OUT_DIR / "growth_tracking.json"
OUT_HTML  = OUT_DIR / "growth_report.html"


def _seq(filename: str) -> int:
    m = re.search(r"_(\d+)\.jpg$", filename, re.IGNORECASE)
    return int(m.group(1)) if m else 0


def _extract_date(filename: str) -> str:
    m = re.search(r"_(\d{6})_", filename)
    if m:
        d = m.group(1)
        return f"20{d[:2]}-{d[2:4]}-{d[4:6]}"
    return "unknown"


def load_data() -> list[dict]:
    cov_data  = json.loads(COV_JSON.read_text(encoding="utf-8"))
    dens_data = json.loads(DENS_JSON.read_text(encoding="utf-8"))
    dens_idx  = {d["image"]: d for d in dens_data}

    records = []
    for c in cov_data:
        img = c["image"]
        d   = dens_idx.get(img, {})
        tc  = d.get("total_cells", 1)
        records.append({
            "image":        img,
            "date":         _extract_date(img),
            "seq":          _seq(img),
            "coverage_pct": c["coverage_pct"],
            "wolffia_px":   c["wolffia_px"],
            "tank_roi_px":  c["tank_roi_px"],
            "n_dense":      d.get("n_dense", 0),
            "n_moderate":   d.get("n_moderate", 0),
            "n_sparse":     d.get("n_sparse", 0),
            "total_cells":  tc,
            "dense_pct":    round(d.get("n_dense",    0) / tc * 100, 2),
            "moderate_pct": round(d.get("n_moderate", 0) / tc * 100, 2),
            "sparse_pct":   round(d.get("n_sparse",   0) / tc * 100, 2),
        })

    records.sort(key=lambda r: (r["date"], r["seq"]))

    for i, r in enumerate(records):
        r["delta_pct"] = None if i == 0 else round(
            r["coverage_pct"] - records[i - 1]["coverage_pct"], 2)

    return records


def compute_summary(records: list[dict]) -> dict:
    covs   = [r["coverage_pct"] for r in records]
    deltas = [r["delta_pct"] for r in records if r["delta_pct"] is not None]
    peak   = max(records, key=lambda r: r["coverage_pct"])
    trough = min(records, key=lambda r: r["coverage_pct"])
    net    = round(covs[-1] - covs[0], 2)
    return {
        "n_snapshots":       len(records),
        "date_range":        f"{records[0]['date']} (snapshot {records[0]['seq']}–{records[-1]['seq']})",
        "coverage_min":      min(covs),
        "coverage_max":      max(covs),
        "coverage_avg":      round(sum(covs) / len(covs), 2),
        "coverage_range":    round(max(covs) - min(covs), 2),
        "peak_snapshot":     f"ภาพ {peak['seq']}",
        "trough_snapshot":   f"ภาพ {trough['seq']}",
        "overall_delta_pct": net,
        "avg_delta_pct":     round(sum(deltas) / len(deltas), 2) if deltas else 0.0,
        "growth_steps":      sum(1 for d in deltas if d > 0),
        "decline_steps":     sum(1 for d in deltas if d < 0),
        "trend":             "increasing" if net > 0 else ("decreasing" if net < 0 else "stable"),
    }


# ── Chart helpers ───────────────────────────────────────────────────────────────
def _to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    buf.seek(0)
    data = base64.b64encode(buf.read()).decode()
    plt.close(fig)
    return data


def make_coverage_chart(records: list[dict], summary: dict) -> str:
    seqs   = [r["seq"] for r in records]
    covs   = [r["coverage_pct"] for r in records]
    deltas = [r["delta_pct"] if r["delta_pct"] is not None else 0 for r in records]
    dcolors = ["#607d8b"] + ["#4CAF50" if d >= 0 else "#f44336" for d in deltas[1:]]

    fig = plt.figure(figsize=(12, 7), facecolor="#0d1117")
    gs  = gridspec.GridSpec(2, 1, height_ratios=[3, 2], hspace=0.45)

    # Panel 1 — trend line
    ax1 = fig.add_subplot(gs[0])
    ax1.set_facecolor("#0d1117")
    ax1.plot(seqs, covs, color="#52b788", lw=2.5, zorder=3,
             marker="o", markersize=8, markerfacecolor="#74c69d", markeredgecolor="#52b788")
    ax1.fill_between(seqs, covs, alpha=0.13, color="#52b788")

    avg = summary["coverage_avg"]
    ax1.axhline(avg, color="#b7e4c7", ls="--", lw=1, alpha=0.7)
    ax1.text(seqs[-1] + 0.1, avg + 0.5, f"เฉลี่ย {avg}%",
             color="#b7e4c7", fontsize=9, va="bottom")

    pk_i  = covs.index(max(covs))
    tr_i  = covs.index(min(covs))
    ax1.annotate(f"Peak\n{max(covs)}%", xy=(seqs[pk_i], covs[pk_i]),
                 xytext=(seqs[pk_i] + 0.3, covs[pk_i] - 5),
                 color="#74c69d", fontsize=9,
                 arrowprops=dict(arrowstyle="->", color="#74c69d"))
    ax1.annotate(f"Min\n{min(covs)}%", xy=(seqs[tr_i], covs[tr_i]),
                 xytext=(seqs[tr_i] + 0.3, covs[tr_i] + 3),
                 color="#f4a261", fontsize=9,
                 arrowprops=dict(arrowstyle="->", color="#f4a261"))

    for s, c in zip(seqs, covs):
        ax1.text(s, c + 1.8, f"{c}%", ha="center", va="bottom",
                 color="#d8f3dc", fontsize=8.5)

    ax1.set_xlim(min(seqs) - 0.5, max(seqs) + 1.1)
    ax1.set_ylim(50, 100)
    ax1.set_xticks(seqs)
    ax1.set_xticklabels([f"ภาพ {s}" for s in seqs], color="#aaa", fontsize=9)
    ax1.set_ylabel("Coverage (%)", color="#aaa", fontsize=10)
    ax1.set_title("Coverage Trend — Wolffia (2026-06-04)", color="#d8f3dc", fontsize=12, pad=10)
    ax1.tick_params(colors="#aaa"); ax1.yaxis.set_tick_params(labelcolor="#aaa")
    for sp in ax1.spines.values(): sp.set_edgecolor("#333")
    ax1.grid(True, color="#1e2a1e", lw=0.5, alpha=0.8)

    # Panel 2 — delta bars
    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor("#0d1117")
    bars = ax2.bar(seqs, deltas, color=dcolors, edgecolor="#333", lw=0.5)
    ax2.axhline(0, color="#555", lw=1)

    for bar, d in zip(bars, deltas):
        if d != 0:
            va, off = ("bottom", 0.2) if d > 0 else ("top", -0.2)
            ax2.text(bar.get_x() + bar.get_width() / 2, d + off,
                     f"{d:+.1f}%", ha="center", va=va, color="#ddd", fontsize=8.5)

    ax2.set_xlim(min(seqs) - 0.5, max(seqs) + 1.1)
    ax2.set_xticks(seqs)
    ax2.set_xticklabels([f"ภาพ {s}" for s in seqs], color="#aaa", fontsize=9)
    ax2.set_ylabel("Δ Coverage (%)", color="#aaa", fontsize=10)
    ax2.set_title("Coverage Change per Step (Δ%)", color="#d8f3dc", fontsize=11, pad=8)
    ax2.tick_params(colors="#aaa"); ax2.yaxis.set_tick_params(labelcolor="#aaa")
    for sp in ax2.spines.values(): sp.set_edgecolor("#333")
    ax2.grid(True, color="#1e2a1e", lw=0.5, alpha=0.6, axis="y")
    ax2.legend(handles=[
        mpatches.Patch(color="#4CAF50", label="เพิ่มขึ้น"),
        mpatches.Patch(color="#f44336", label="ลดลง"),
        mpatches.Patch(color="#607d8b", label="Snapshot แรก"),
    ], loc="upper right", facecolor="#1a2233", edgecolor="#333",
       labelcolor="#ddd", fontsize=8)

    return _to_b64(fig)


def make_density_chart(records: list[dict]) -> str:
    seqs     = [r["seq"] for r in records]
    dense    = [r["dense_pct"]    for r in records]
    moderate = [r["moderate_pct"] for r in records]
    sparse   = [r["sparse_pct"]   for r in records]

    fig, ax = plt.subplots(figsize=(11, 5), facecolor="#0d1117")
    ax.set_facecolor("#0d1117")
    x = np.arange(len(seqs)); w = 0.55

    ax.bar(x, dense,    w, label="Dense (≥66%)",     color="#c62828", edgecolor="#333")
    ax.bar(x, moderate, w, bottom=dense,              label="Moderate (33–66%)", color="#e65100", edgecolor="#333")
    bottom3 = [d + m for d, m in zip(dense, moderate)]
    ax.bar(x, sparse,   w, bottom=bottom3,            label="Sparse (<33%)",    color="#1565c0", edgecolor="#333")

    for i, (d, m, s) in enumerate(zip(dense, moderate, sparse)):
        if d > 5:
            ax.text(i, d / 2,       f"{d:.0f}%", ha="center", va="center",
                    color="white", fontsize=8.5, fontweight="bold")
        if m > 3:
            ax.text(i, d + m / 2,   f"{m:.0f}%", ha="center", va="center",
                    color="white", fontsize=8.5, fontweight="bold")
        if s > 5:
            ax.text(i, d + m + s/2, f"{s:.0f}%", ha="center", va="center",
                    color="white", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([f"ภาพ {s}" for s in seqs], color="#aaa", fontsize=9)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylim(0, 100)
    ax.set_xlabel("ลำดับภาพ (Snapshot)", color="#aaa", fontsize=10)
    ax.set_ylabel("สัดส่วน Grid Cells (%)", color="#aaa", fontsize=10)
    ax.set_title("Density Zone Distribution ต่อ Snapshot", color="#d8f3dc", fontsize=12, pad=10)
    ax.tick_params(colors="#aaa"); ax.yaxis.set_tick_params(labelcolor="#aaa")
    for sp in ax.spines.values(): sp.set_edgecolor("#333")
    ax.grid(True, color="#1e2a1e", lw=0.5, alpha=0.6, axis="y")
    ax.legend(facecolor="#1a2233", edgecolor="#333", labelcolor="#ddd",
              fontsize=9, loc="upper right")

    return _to_b64(fig)


def make_combined_heatmap(records: list[dict]) -> str:
    """Coverage + dense% side-by-side scatter trend for quick visual comparison."""
    seqs  = [r["seq"]         for r in records]
    covs  = [r["coverage_pct"] for r in records]
    dense = [r["dense_pct"]   for r in records]
    mod   = [r["moderate_pct"]for r in records]
    sp    = [r["sparse_pct"]  for r in records]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), facecolor="#0d1117")
    for ax, values, label, color in zip(
        axes,
        [covs, dense, sp],
        ["Coverage (%)", "Dense Zone (%)", "Sparse Zone (%)"],
        ["#52b788", "#c62828", "#1565c0"],
    ):
        ax.set_facecolor("#0d1117")
        ax.plot(seqs, values, color=color, lw=2, marker="o",
                markersize=7, markerfacecolor=color)
        ax.fill_between(seqs, values, alpha=0.12, color=color)
        for s, v in zip(seqs, values):
            ax.text(s, v + 1, f"{v:.1f}%", ha="center", va="bottom",
                    color="#ccc", fontsize=8)
        ax.set_xticks(seqs)
        ax.set_xticklabels([f"ภาพ{s}" for s in seqs], color="#aaa", fontsize=8)
        ax.set_ylabel(label, color="#aaa", fontsize=9)
        ax.tick_params(colors="#aaa"); ax.yaxis.set_tick_params(labelcolor="#aaa")
        for sp_ in ax.spines.values(): sp_.set_edgecolor("#333")
        ax.grid(True, color="#1e2a1e", lw=0.4, alpha=0.7)
        ax.set_title(label, color="#d8f3dc", fontsize=10)

    fig.suptitle("Coverage & Zone Trends — Snapshot Comparison", color="#74c69d",
                 fontsize=12, y=1.02)
    fig.tight_layout()
    return _to_b64(fig)


# ── HTML generator ──────────────────────────────────────────────────────────────
def generate_html(records: list[dict], summary: dict,
                  b64_cov: str, b64_dens: str, b64_combo: str) -> str:

    rows = ""
    for r in records:
        d = r["delta_pct"]
        if d is None:
            ds, dc, arrow = "—", "", "•"
        elif d > 0:
            ds, dc, arrow = f"+{d}%", "color:#74c69d", "▲"
        elif d < 0:
            ds, dc, arrow = f"{d}%", "color:#f4a261", "▼"
        else:
            ds, dc, arrow = "0.0%", "", "→"

        rows += f"""
        <tr>
          <td>ภาพ {r['seq']}</td>
          <td>{r['date']}</td>
          <td><b>{r['coverage_pct']}%</b></td>
          <td style="{dc}">{arrow} {ds}</td>
          <td>{r['dense_pct']:.1f}%</td>
          <td>{r['moderate_pct']:.1f}%</td>
          <td>{r['sparse_pct']:.1f}%</td>
          <td>{r['wolffia_px']:,}</td>
        </tr>"""

    now      = datetime.now().strftime("%Y-%m-%d %H:%M")
    trend_th = {"increasing": "เพิ่มขึ้น (Overall +)",
                "decreasing": "ลดลง (Overall −)",
                "stable":     "คงที่"}[summary["trend"]]
    r0, rl   = records[0], records[-1]

    return f"""<!DOCTYPE html>
<html lang="th">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Wolffia Growth Tracking — {r0['date']}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Sarabun:ital,wght@0,300;0,400;0,500;0,600;0,700;0,800;1,400&display=swap" rel="stylesheet">
<style>
  *{{box-sizing:border-box;margin:0;padding:0;font-family:'Sarabun','Segoe UI',system-ui,sans-serif}}
  body{{background:#0d1117;color:#c9d1d9;padding:2rem;max-width:1100px;margin:auto}}
  h1{{color:#74c69d;font-size:1.9rem;margin-bottom:.3rem}}
  h2{{color:#b7e4c7;font-size:1.15rem;margin:2rem 0 .8rem;border-left:4px solid #52b788;padding-left:10px}}
  .sub{{color:#8b949e;font-size:.88rem;margin-bottom:1.5rem}}
  .kgrid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px}}
  .kpi{{background:linear-gradient(135deg,#1a2a1a,#1e3a2e);border:1px solid #2d5a3d;border-radius:12px;padding:15px;text-align:center}}
  .kv{{font-size:1.9rem;font-weight:800;color:#74c69d}}
  .kl{{font-size:.73rem;color:#95d5b2;margin-top:4px}}
  .cw{{margin:1rem 0;text-align:center}}
  .cw img{{max-width:100%;border-radius:10px;border:1px solid #2d5a3d}}
  table{{width:100%;border-collapse:collapse;font-size:.88rem;background:#161b22;border-radius:10px;overflow:hidden}}
  th{{background:#1a3a2a;color:#95d5b2;padding:10px 12px;text-align:center;font-weight:600}}
  td{{padding:9px 12px;text-align:center;border-bottom:1px solid #21262d}}
  tr:hover td{{background:#1c2e1c}}
  .note{{background:#161b22;border:1px solid #2d5a3d;border-radius:8px;padding:14px 18px;margin-top:.8rem;font-size:.84rem;color:#8b949e;line-height:1.65}}
  .note strong{{color:#b7e4c7}}
  footer{{color:#555;font-size:.77rem;margin-top:2rem;text-align:center}}
</style>
</head>
<body>
<h1>Wolffia Growth Tracking Report</h1>
<div class="sub">ชุดข้อมูล: {summary['date_range']} &nbsp;·&nbsp; สร้างเมื่อ: {now} &nbsp;·&nbsp; Wolffia Vision Project</div>

<h2>สรุปภาพรวม</h2>
<div class="kgrid">
  <div class="kpi"><div class="kv">{summary['n_snapshots']}</div><div class="kl">Snapshots</div></div>
  <div class="kpi"><div class="kv">{summary['coverage_avg']}%</div><div class="kl">Coverage เฉลี่ย</div></div>
  <div class="kpi"><div class="kv">{summary['coverage_max']}%</div><div class="kl">สูงสุด ({summary['peak_snapshot']})</div></div>
  <div class="kpi"><div class="kv">{summary['coverage_min']}%</div><div class="kl">ต่ำสุด ({summary['trough_snapshot']})</div></div>
  <div class="kpi"><div class="kv">{summary['coverage_range']}%</div><div class="kl">Coverage Range</div></div>
  <div class="kpi"><div class="kv">{summary['avg_delta_pct']:+.2f}%</div><div class="kl">Δ เฉลี่ยต่อ Step</div></div>
  <div class="kpi"><div class="kv">{summary['growth_steps']}</div><div class="kl">Steps เพิ่มขึ้น</div></div>
  <div class="kpi"><div class="kv">{summary['decline_steps']}</div><div class="kl">Steps ลดลง</div></div>
</div>

<h2>Coverage Trend & Delta per Step</h2>
<div class="cw"><img src="data:image/png;base64,{b64_cov}" alt="Coverage Trend"></div>

<h2>Coverage & Zone Comparison (3-panel)</h2>
<div class="cw"><img src="data:image/png;base64,{b64_combo}" alt="Combined Trends"></div>

<h2>Density Zone Distribution</h2>
<div class="cw"><img src="data:image/png;base64,{b64_dens}" alt="Density Zones"></div>

<h2>ข้อมูลรายละเอียดต่อ Snapshot</h2>
<table>
  <thead>
    <tr>
      <th>Snapshot</th><th>วันที่</th><th>Coverage</th><th>Δ Coverage</th>
      <th>Dense Zone</th><th>Moderate Zone</th><th>Sparse Zone</th><th>Wolffia Pixels</th>
    </tr>
  </thead>
  <tbody>{rows}</tbody>
</table>

<h2>การตีความและข้อสังเกต</h2>
<div class="note">
  <strong>ชุดข้อมูลปัจจุบัน (2026-06-04, 7 snapshots):</strong><br>
  ภาพ 1–4 แสดง coverage <em>เพิ่มขึ้น</em> {r0['coverage_pct']}% → {records[3]['coverage_pct']}%
  (+{records[3]['coverage_pct'] - r0['coverage_pct']:.1f} pp) — อาจสะท้อนการตกตะกอนหรือการกระจายตัวของ Wolffia
  หลังถูกรบกวน (น้ำไหล / การเก็บเกี่ยวก่อนหน้า)<br><br>
  ภาพ 4–7 แสดง coverage <em>ลดลง</em> {records[3]['coverage_pct']}% → {rl['coverage_pct']}%
  ({rl['coverage_pct'] - records[3]['coverage_pct']:.1f} pp) — ลักษณะนี้มักเกิดจากการรบกวนพื้นผิว
  (ระบบหมุนเวียนน้ำ / การเก็บเกี่ยว)<br><br>
  <strong>Overall trend:</strong> {trend_th}
  ({summary['overall_delta_pct']:+.2f}% จาก snapshot แรกถึงสุดท้าย)<br><br>
  <strong>สำหรับ multi-day growth tracking ที่แม่นยำ:</strong><br>
  — ถ่ายภาพในเวลาเดียวกันทุกวัน (เช่น 08:00 น.) เพื่อ eliminate intraday variation<br>
  — ใช้ <code>shared_roi</code> ร่วมกันทุกวันเพื่อให้ reference area คงที่<br>
  — growth rate (% ต่อวัน) = (coverage[day+1] − coverage[day]) / Δt<br>
  — ถ้ากล้องขยับ ใช้ homography alignment ก่อนเปรียบเทียบ
</div>

<footer>Wolffia Vision Project &nbsp;·&nbsp; Coverage: HSV threshold + Shared ROI &nbsp;·&nbsp;
Density: 20×20 Grid &nbsp;·&nbsp; Generated {now}</footer>
</body>
</html>"""


# ── Main ────────────────────────────────────────────────────────────────────────
def run(show_plots: bool = False) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("โหลดข้อมูล coverage + density...")
    records = load_data()
    summary = compute_summary(records)

    print(f"  {summary['n_snapshots']} snapshots | {summary['coverage_min']}%–{summary['coverage_max']}%"
          f" (avg {summary['coverage_avg']}%)")
    print(f"  Peak: {summary['peak_snapshot']} | Trough: {summary['trough_snapshot']}")
    print(f"  Avg delta/step: {summary['avg_delta_pct']:+.2f}% | "
          f"Growth steps: {summary['growth_steps']} | Decline steps: {summary['decline_steps']}")

    output = {"summary": summary, "snapshots": records}
    OUT_JSON.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  JSON -> {OUT_JSON}")

    print("Building charts...")
    b64_cov   = make_coverage_chart(records, summary)
    b64_dens  = make_density_chart(records)
    b64_combo = make_combined_heatmap(records)

    for fname, data in [("coverage_trend.png", b64_cov),
                        ("density_zones.png",  b64_dens),
                        ("combined_trends.png", b64_combo)]:
        path = OUT_DIR / fname
        path.write_bytes(base64.b64decode(data))
        print(f"  PNG  -> {path}")

    print("Building HTML report...")
    html = generate_html(records, summary, b64_cov, b64_dens, b64_combo)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"  HTML -> {OUT_HTML}")

    if show_plots:
        matplotlib.use("TkAgg")
        import matplotlib.pyplot as _plt
        _plt.show()

    print("\nDone! Output -> outputs/growth/")
    return output


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true")
    run(show_plots=ap.parse_args().show)
