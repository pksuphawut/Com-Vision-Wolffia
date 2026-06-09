"""
Wolffia Vision Dashboard -- Streamlit App
run: python -m streamlit run app.py
"""

import streamlit as st
import json
import numpy as np
from pathlib import Path
from PIL import Image
import plotly.graph_objects as go
import pandas as pd
import sys

sys.path.insert(0, str(Path(__file__).parent / "src"))
from coverage_estimation import estimate_coverage, build_shared_roi
from density_analysis import analyze_density
from growth_tracking import load_data as load_growth_data, compute_summary as growth_summary

# -- Page config ----------------------------------------------------------------
st.set_page_config(
    page_title="Wolffia Vision Dashboard",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

WORK_DIR    = Path(__file__).parent
IMAGE_DIR   = WORK_DIR
COV_DIR     = WORK_DIR / "outputs" / "coverage"
DENS_DIR    = WORK_DIR / "outputs" / "density"
GROWTH_DIR  = WORK_DIR / "outputs" / "growth"
CONTAM_DIR  = WORK_DIR / "outputs" / "contamination"
COV_JSON    = WORK_DIR / "outputs" / "coverage_results.json"
DENS_JSON   = DENS_DIR / "density_summary.json"
GROWTH_JSON = GROWTH_DIR / "growth_tracking.json"
CONTAM_JSON = CONTAM_DIR / "contamination_summary.json"

# -- Design tokens --------------------------------------------------------------
C_BG       = "#0b0f1a"
C_SURFACE  = "#111827"
C_SURFACE2 = "#1a2236"
C_BORDER   = "#1e3a5f"
C_GREEN    = "#22c55e"
C_TEAL     = "#2dd4bf"
C_TEXT     = "#e2e8f0"
C_MUTED    = "#94a3b8"
C_RED      = "#ef4444"
C_AMBER    = "#f59e0b"
C_BLUE     = "#3b82f6"

FONT_STACK = "'Sarabun', 'Segoe UI', system-ui, sans-serif"

CHART_LAYOUT = dict(
    plot_bgcolor=C_BG,
    paper_bgcolor=C_SURFACE,
    font=dict(color=C_TEXT, family=FONT_STACK),
)

# -- Google Font + CSS ----------------------------------------------------------
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Sarabun:ital,wght@0,300;0,400;0,500;0,600;0,700;0,800;1,400&display=swap" rel="stylesheet">
""", unsafe_allow_html=True)

st.markdown(f"""
<style>
/* Google Font Sarabun -- Thai + Latin */
*, *::before, *::after {{ font-family: {FONT_STACK} !important; }}

/* Base */
html, body, [data-testid="stAppViewContainer"] {{
    background: {C_BG}; color: {C_TEXT};
}}
[data-testid="stMain"] {{ background: {C_BG}; }}
.block-container {{ padding: 1.5rem 2rem 3rem; max-width: 1400px; }}
section[data-testid="stSidebar"] {{
    background: {C_SURFACE}; border-right: 1px solid {C_BORDER};
}}
section[data-testid="stSidebar"] .block-container {{ padding: 1.5rem 1rem; }}

/* Hero */
.hero {{
    background: linear-gradient(135deg, #0d2137 0%, #0b1e38 40%, #0d2e28 100%);
    border: 1px solid {C_BORDER}; border-radius: 16px;
    padding: 28px 32px; margin-bottom: 20px;
    position: relative; overflow: hidden;
}}
.hero::before {{
    content: ""; position: absolute; top: -60px; right: -60px;
    width: 200px; height: 200px;
    background: radial-gradient(circle, rgba(34,197,94,.12) 0%, transparent 70%);
    pointer-events: none;
}}
.hero-title {{
    font-size: 1.9rem; font-weight: 800;
    background: linear-gradient(90deg, {C_GREEN} 0%, {C_TEAL} 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin: 0 0 6px;
}}
.hero-sub {{ color: {C_MUTED}; font-size: .9rem; margin: 0; }}
.hero-badge {{
    display: inline-block;
    background: rgba(34,197,94,.12); border: 1px solid rgba(34,197,94,.3);
    color: {C_GREEN}; border-radius: 20px;
    padding: 3px 12px; font-size: .78rem; font-weight: 600; margin-top: 10px;
}}

/* KPI cards */
.kpi-card {{
    background: {C_SURFACE2}; border: 1px solid {C_BORDER};
    border-radius: 14px; padding: 18px 20px 16px;
    position: relative; overflow: hidden; transition: border-color .2s;
}}
.kpi-card:hover {{ border-color: rgba(34,197,94,.5); }}
.kpi-card::after {{
    content: ""; position: absolute;
    top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, {C_GREEN} 0%, {C_TEAL} 100%);
    border-radius: 14px 14px 0 0;
}}
.kpi-icon {{ font-size: 1.3rem; margin-bottom: 6px; display: block; }}
.kpi-val  {{ font-size: 2rem; font-weight: 800; color: {C_GREEN}; line-height: 1.1; display: block; }}
.kpi-lbl  {{ font-size: .78rem; color: {C_MUTED}; margin-top: 4px; letter-spacing: .03em; display: block; }}
.kpi-card.red   {{ border-color: rgba(239,68,68,.3); }}
.kpi-card.red::after   {{ background: {C_RED}; }}
.kpi-card.red   .kpi-val {{ color: {C_RED}; }}
.kpi-card.amber {{ border-color: rgba(245,158,11,.3); }}
.kpi-card.amber::after {{ background: {C_AMBER}; }}
.kpi-card.amber .kpi-val {{ color: {C_AMBER}; }}
.kpi-card.blue  {{ border-color: rgba(59,130,246,.3); }}
.kpi-card.blue::after  {{ background: {C_BLUE}; }}
.kpi-card.blue  .kpi-val {{ color: {C_BLUE}; }}
.kpi-card.teal  {{ border-color: rgba(45,212,191,.3); }}
.kpi-card.teal::after  {{ background: {C_TEAL}; }}
.kpi-card.teal  .kpi-val {{ color: {C_TEAL}; }}

/* Section headers */
.sec-hdr {{
    display: flex; align-items: center; gap: 10px;
    font-size: .95rem; font-weight: 700;
    color: {C_TEXT}; margin: 24px 0 12px;
}}
.sec-hdr::before {{
    content: ""; display: block; width: 4px; height: 1.2em;
    background: linear-gradient(180deg, {C_GREEN} 0%, {C_TEAL} 100%);
    border-radius: 2px; flex-shrink: 0;
}}

/* Image cards */
.img-card {{
    background: {C_SURFACE2}; border: 1px solid {C_BORDER};
    border-radius: 12px; padding: 8px 8px 10px;
    transition: border-color .2s, transform .2s;
}}
.img-card:hover {{ border-color: rgba(34,197,94,.4); transform: translateY(-2px); }}
.img-caption {{
    font-size: .8rem; color: {C_MUTED}; margin-top: 8px;
    text-align: center; font-weight: 500;
}}
.badge {{
    display: inline-block; padding: 2px 8px; border-radius: 10px;
    font-size: .72rem; font-weight: 700;
}}
.badge-green {{ background: rgba(34,197,94,.15); color: {C_GREEN}; }}
.badge-amber {{ background: rgba(245,158,11,.15); color: {C_AMBER}; }}
.badge-red   {{ background: rgba(239,68,68,.15);  color: {C_RED}; }}

/* Tabs */
div[data-testid="stTabs"] > div:first-child {{
    gap: 4px; border-bottom: 1px solid {C_BORDER}; padding-bottom: 0;
}}
div[data-testid="stTabs"] button {{
    font-weight: 600; font-size: .9rem; border-radius: 8px 8px 0 0;
    color: {C_MUTED}; transition: color .2s;
}}
div[data-testid="stTabs"] button[aria-selected="true"] {{
    color: {C_GREEN}; background: rgba(34,197,94,.06);
    border-bottom: 2px solid {C_GREEN};
}}

/* Misc */
div[data-testid="stImage"] img {{ border-radius: 10px; }}
hr {{ border-color: {C_BORDER} !important; }}
.sidebar-stat {{
    display: flex; justify-content: space-between; align-items: center;
    padding: 8px 12px; border-radius: 8px;
    background: rgba(30,58,95,.3); margin-bottom: 6px; font-size: .84rem;
}}
.sidebar-stat-label {{ color: {C_MUTED}; }}
.sidebar-stat-val   {{ color: {C_GREEN}; font-weight: 700; }}
</style>
""", unsafe_allow_html=True)


# -- Helpers --------------------------------------------------------------------
def img_label(filename: str) -> str:
    return "ภาพ " + filename.split("_")[-1].replace(".jpg", "")


def kpi(val: str, lbl: str, icon: str = "", color: str = "") -> str:
    return (
        '<div class="kpi-card ' + color + '">'
        '<span class="kpi-icon">' + icon + '</span>'
        '<span class="kpi-val">' + val + '</span>'
        '<span class="kpi-lbl">' + lbl + '</span>'
        '</div>'
    )


def sec(label: str) -> None:
    st.markdown('<div class="sec-hdr">' + label + '</div>', unsafe_allow_html=True)


def chart_layout(**kw):
    return {**CHART_LAYOUT, **kw}


# -- Data loaders ---------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_coverage():
    images = sorted(IMAGE_DIR.glob("LINE_ALBUM*.jpg"))
    if not images:
        return []
    if COV_JSON.exists():
        return json.loads(COV_JSON.read_text(encoding="utf-8"))
    shared_roi = build_shared_roi(images)
    results = [estimate_coverage(p, shared_roi=shared_roi, debug=True) for p in images]
    COV_JSON.parent.mkdir(parents=True, exist_ok=True)
    COV_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return results


@st.cache_data(show_spinner=False)
def load_density():
    if DENS_JSON.exists():
        summary = json.loads(DENS_JSON.read_text(encoding="utf-8"))
        full = []
        for s in summary:
            stem = Path(s["image"]).stem
            detail_path = DENS_DIR / (stem + "_density.json")
            full.append(
                json.loads(detail_path.read_text(encoding="utf-8"))
                if detail_path.exists() else s
            )
        return full
    images = sorted(IMAGE_DIR.glob("LINE_ALBUM*.jpg"))
    if not images:
        return []
    shared_roi = build_shared_roi(images)
    results = [analyze_density(p, shared_roi, grid_n=20) for p in images]
    DENS_DIR.mkdir(parents=True, exist_ok=True)
    summary = [{k: v for k, v in r.items() if k != "cells"} for r in results]
    DENS_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return results


@st.cache_data(show_spinner=False)
def load_density_csv():
    csv_path = DENS_DIR / "density_cells.csv"
    return pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_contamination():
    if not CONTAM_JSON.exists():
        return []
    summary = json.loads(CONTAM_JSON.read_text(encoding="utf-8"))
    full = []
    for s in summary:
        stem = Path(s["image"]).stem
        detail = CONTAM_DIR / (stem + "_contamination.json")
        full.append(
            json.loads(detail.read_text(encoding="utf-8"))
            if detail.exists() else {**s, "blobs": []}
        )
    return full


@st.cache_data(show_spinner=False)
def load_growth():
    if GROWTH_JSON.exists():
        return json.loads(GROWTH_JSON.read_text(encoding="utf-8"))
    records = load_growth_data()
    summary = growth_summary(records)
    return {"summary": summary, "snapshots": records}


# -- Load data ------------------------------------------------------------------
with st.spinner("กำลังโหลดข้อมูล..."):
    cov_results    = load_coverage()
    dens_results   = load_density()
    contam_results = load_contamination()
    gdata          = load_growth()

if not cov_results:
    st.error("ไม่พบภาพ LINE_ALBUM*.jpg")
    st.stop()

coverages = [r["coverage_pct"] for r in cov_results]
avg_cov   = round(sum(coverages) / len(coverages), 1)


# -- Sidebar --------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div style="text-align:center;padding:12px 0 20px;'
        'border-bottom:1px solid ' + C_BORDER + ';margin-bottom:16px">'
        '<div style="font-size:1.3rem;font-weight:800;'
        'background:linear-gradient(90deg,' + C_GREEN + ',' + C_TEAL + ');'
        '-webkit-background-clip:text;-webkit-text-fill-color:transparent">'
        '\U0001f33f Wolffia Vision'
        '</div>'
        '<div style="color:' + C_MUTED + ';font-size:.75rem;margin-top:4px">'
        'Computer Vision Dashboard'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown("**ข้อมูล Dataset**")
    for label, val in [
        ("วันที่เก็บข้อมูล", "2026-06-04"),
        ("จำนวนภาพ", str(len(cov_results)) + " ภาพ"),
        ("Coverage เฉลี่ย",   str(avg_cov) + "%"),
        ("Coverage สูงสุด",   str(max(coverages)) + "%"),
        ("Coverage ต่ำสุด",   str(min(coverages)) + "%"),
    ]:
        st.markdown(
            '<div class="sidebar-stat">'
            '<span class="sidebar-stat-label">' + label + '</span>'
            '<span class="sidebar-stat-val">' + val + '</span>'
            '</div>', unsafe_allow_html=True)

    st.divider()
    st.markdown("**Pipeline Status**")
    for name, ok in [
        ("Coverage Analysis",     COV_JSON.exists()),
        ("Density Analysis",      DENS_JSON.exists()),
        ("Growth Tracking",       GROWTH_JSON.exists()),
        ("Contamination Detect.", CONTAM_JSON.exists()),
    ]:
        color = C_GREEN if ok else C_MUTED
        icon  = "✅" if ok else "⚪"
        st.markdown(
            '<div style="display:flex;align-items:center;gap:8px;padding:5px 10px;'
            'margin-bottom:4px;border-radius:6px;background:rgba(30,58,95,.25);font-size:.82rem;">'
            '<span>' + icon + '</span><span style="color:' + color + '">' + name + '</span></div>',
            unsafe_allow_html=True)

    st.divider()
    st.caption("Powered by OpenCV · Streamlit · Plotly")


# -- Hero -----------------------------------------------------------------------
st.markdown(
    '<div class="hero">'
    '<div class="hero-title">\U0001f33f Wolffia Vision Dashboard</div>'
    '<p class="hero-sub">'
    'Computer Vision — Indoor Hydroponic Cultivation Monitoring'
    '&nbsp;·&nbsp; Dataset: LINE_ALBUM 2026-06-04'
    '</p>'
    '<span class="hero-badge">7 Images · HSV + Shared ROI · 20×20 Grid</span>'
    '</div>',
    unsafe_allow_html=True,
)

tab_cov, tab_den, tab_growth, tab_contam = st.tabs([
    "\U0001f4ca  Coverage",
    "\U0001f5fa️  Density",
    "\U0001f4c8  Growth Tracking",
    "\U0001f50d  Contamination",
])


# ======================================================================
# TAB 1 -- COVERAGE
# ======================================================================
with tab_cov:
    max_cov = max(coverages)
    min_cov = min(coverages)
    max_lbl = img_label(cov_results[coverages.index(max_cov)]["image"])
    min_lbl = img_label(cov_results[coverages.index(min_cov)]["image"])

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: st.markdown(kpi(str(avg_cov) + "%", "Coverage เฉลี่ย", "\U0001f4ca"), unsafe_allow_html=True)
    with c2: st.markdown(kpi(str(max_cov) + "%", "สูงสุด · " + max_lbl, "\U0001f51d"), unsafe_allow_html=True)
    with c3: st.markdown(kpi(str(min_cov) + "%", "ต่ำสุด · " + min_lbl, "\U0001f4c9", "amber"), unsafe_allow_html=True)
    with c4: st.markdown(kpi(str(round(max_cov - min_cov, 1)) + "%", "Range", "↔️", "teal"), unsafe_allow_html=True)
    with c5: st.markdown(kpi(str(len(cov_results)), "ภาพทั้งหมด", "\U0001f5bc️", "blue"), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    sec("Coverage ต่อภาพ")

    labels = [img_label(r["image"]) for r in cov_results]
    fig_bar = go.Figure(go.Bar(
        x=labels, y=coverages,
        marker=dict(
            color=coverages,
            colorscale=[[0, "#f59e0b"], [0.5, "#22c55e"], [1, "#2dd4bf"]],
            cmin=60, cmax=95, showscale=True,
            colorbar=dict(
                title=dict(text="Coverage %"),
                tickfont=dict(color=C_MUTED),
                bgcolor=C_SURFACE, bordercolor=C_BORDER, thickness=12,
            ),
            line=dict(color="rgba(0,0,0,0)"),
        ),
        text=["{:.1f}%".format(c) for c in coverages], textposition="outside",
        textfont=dict(color=C_TEXT, size=12),
        hovertemplate="<b>%{x}</b><br>Coverage: %{y:.2f}%<extra></extra>",
    ))
    fig_bar.add_hline(
        y=avg_cov, line_dash="dash", line_color=C_TEAL, line_width=1.5,
        annotation_text="เฉลี่ย {:.1f}%".format(avg_cov),
        annotation_position="top right",
        annotation_font=dict(color=C_TEAL, size=12),
    )
    fig_bar.update_layout(
        **chart_layout(height=320, showlegend=False),
        yaxis=dict(range=[0, 115], gridcolor="#1e2a3a", title="Coverage (%)"),
        xaxis=dict(gridcolor="#1e2a3a"),
        bargap=0.35,
        margin=dict(t=28, b=16, l=16, r=16),
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    sec("Wolffia Coverage Overlay")
    cols = st.columns(4)
    for i, r in enumerate(cov_results):
        p = Path(r["output"])
        with cols[i % 4]:
            if p.exists():
                badge_cls = "badge-green" if r["coverage_pct"] >= avg_cov else "badge-amber"
                st.markdown('<div class="img-card">', unsafe_allow_html=True)
                st.image(Image.open(p), use_container_width=True)
                st.markdown(
                    '<div class="img-caption"><b>' + img_label(r["image"]) + '</b>'
                    '&nbsp;<span class="badge ' + badge_cls + '">' + str(r["coverage_pct"]) + '%</span></div>',
                    unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

    st.divider()
    sec("เปรียบเทียบ ต้นฉบับ vs Coverage Mask")
    sel = st.selectbox(
        "เลือกภาพ", range(len(cov_results)),
        format_func=lambda i: img_label(cov_results[i]["image"]) + " -- " + str(cov_results[i]["coverage_pct"]) + "%",
        key="sel_cov",
    )
    r = cov_results[sel]
    col_o, col_m = st.columns(2)
    with col_o:
        st.caption("\U0001f4f7 ภาพต้นฉบับ")
        p = IMAGE_DIR / r["image"]
        if p.exists():
            st.image(Image.open(p), use_container_width=True)
    with col_m:
        st.caption("\U0001f7e9 Coverage Mask")
        p = Path(r["output"])
        if p.exists():
            st.image(Image.open(p), use_container_width=True)

    with st.expander("\U0001f4cb Raw JSON Data"):
        st.json(cov_results)


# ======================================================================
# TAB 2 -- DENSITY
# ======================================================================
with tab_den:
    if not dens_results:
        st.warning("ยังไม่มีข้อมูล density — กรุณารัน `python src/density_analysis.py` ก่อน")
        st.stop()

    DENSE_THR, SPARSE_THR = 66.0, 33.0
    total_cells    = sum(r["total_cells"] for r in dens_results)
    total_dense    = sum(r["n_dense"]     for r in dens_results)
    total_moderate = sum(r["n_moderate"]  for r in dens_results)
    total_sparse   = sum(r["n_sparse"]    for r in dens_results)

    sec("ภาพรวม Zone Distribution")
    k1, k2, k3, k4 = st.columns(4)
    with k1: st.markdown(kpi(str(total_cells), "Grid Cells รวม (" + str(len(dens_results)) + "×400)", "\U0001f532"), unsafe_allow_html=True)
    with k2: st.markdown(kpi("{:.1f}%".format(total_dense / total_cells * 100), "Dense ≥{:.0f}% · {} cells".format(DENSE_THR, total_dense), "\U0001f534", "red"), unsafe_allow_html=True)
    with k3: st.markdown(kpi("{:.1f}%".format(total_moderate / total_cells * 100), "Moderate · {} cells".format(total_moderate), "\U0001f7e0", "amber"), unsafe_allow_html=True)
    with k4: st.markdown(kpi("{:.1f}%".format(total_sparse / total_cells * 100), "Sparse <{:.0f}% · {} cells".format(SPARSE_THR, total_sparse), "\U0001f535", "blue"), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    sec("Zone Distribution ต่อภาพ")

    img_labels = [img_label(r["image"]) for r in dens_results]
    pct_dense  = [r["n_dense"]    / r["total_cells"] * 100 for r in dens_results]
    pct_mod    = [r["n_moderate"] / r["total_cells"] * 100 for r in dens_results]
    pct_sparse = [r["n_sparse"]   / r["total_cells"] * 100 for r in dens_results]

    fig_stack = go.Figure()
    for name, vals, color in [
        ("Dense",    pct_dense,  C_RED),
        ("Moderate", pct_mod,    C_AMBER),
        ("Sparse",   pct_sparse, C_BLUE),
    ]:
        fig_stack.add_trace(go.Bar(
            name=name, x=img_labels, y=vals, marker_color=color,
            text=["{:.0f}%".format(v) for v in vals], textposition="inside",
            insidetextfont=dict(color="white", size=11),
            hovertemplate="<b>%{x}</b><br>" + name + ": %{y:.1f}%<extra></extra>",
        ))
    fig_stack.update_layout(
        **chart_layout(height=340, barmode="stack"),
        yaxis=dict(range=[0, 100], title="สัดส่วน (%)", gridcolor="#1e2a3a"),
        xaxis=dict(gridcolor="#1e2a3a"),
        legend=dict(orientation="h", x=0, y=1.1, bgcolor="rgba(0,0,0,0)"),
        bargap=0.3, margin=dict(t=40, b=16, l=16, r=16),
    )
    st.plotly_chart(fig_stack, use_container_width=True)

    st.divider()
    sec("วิเคราะห์รายภาพ")
    sel_d = st.selectbox(
        "เลือกภาพ", range(len(dens_results)),
        format_func=lambda i: (
            img_label(dens_results[i]["image"]) + "  --  "
            "Dense " + str(dens_results[i]["n_dense"]) + " | "
            "Moderate " + str(dens_results[i]["n_moderate"]) + " | "
            "Sparse " + str(dens_results[i]["n_sparse"])
        ),
        key="sel_den",
    )
    dr = dens_results[sel_d]

    col_a, col_b, col_c = st.columns(3)
    for col, cap, path_fn in [
        (col_a, "\U0001f4f7 ต้นฉบับ",       lambda: IMAGE_DIR / dr["image"]),
        (col_b, "\U0001f3a8 Density Overlay", lambda: Path(dr.get("overlay_path", ""))),
        (col_c, "\U0001f321️ Jet Heatmap",    lambda: Path(dr.get("heatmap_path", ""))),
    ]:
        with col:
            st.caption(cap)
            p = path_fn()
            if p.exists():
                st.image(Image.open(p), use_container_width=True)
            else:
                st.info("ไม่พบไฟล์")

    st.markdown("<br>", unsafe_allow_html=True)
    col_heat, col_pie = st.columns([3, 2])

    with col_heat:
        sec("Interactive Coverage Grid (20×20)")
        if "cells" in dr:
            grid_n = dr["grid_size"][0]
            matrix = np.full((grid_n, grid_n), np.nan)
            zone_mx = [[""] * grid_n for _ in range(grid_n)]
            for cell in dr["cells"]:
                ri, ci = cell["cell"]
                matrix[ri, ci]  = cell["coverage_pct"]
                zone_mx[ri][ci] = cell["zone"]
            hover = [[
                "Cell [{},{}]<br>Coverage: {:.1f}%<br>Zone: {}".format(r, c, matrix[r, c], zone_mx[r][c])
                if not np.isnan(matrix[r, c]) else "Outside ROI"
                for c in range(grid_n)] for r in range(grid_n)
            ]
            fig_grid = go.Figure(go.Heatmap(
                z=matrix,
                colorscale=[[0, "#1e3a5f"], [0.33, C_BLUE], [0.66, C_AMBER], [1, C_RED]],
                zmin=0, zmax=100,
                text=hover, hoverinfo="text",
                colorbar=dict(
                    title=dict(text="Coverage %"),
                    tickvals=[0, 33, 66, 100], ticktext=["0%", "33%", "66%", "100%"],
                    tickfont=dict(color=C_MUTED),
                    bgcolor=C_SURFACE, bordercolor=C_BORDER, thickness=12,
                ),
            ))
            fig_grid.update_layout(
                **chart_layout(height=420),
                xaxis=dict(showgrid=False, title="Column", zeroline=False,
                           tickvals=list(range(0, grid_n, 5)), tickfont=dict(color=C_MUTED)),
                yaxis=dict(showgrid=False, title="Row", zeroline=False,
                           autorange="reversed",
                           tickvals=list(range(0, grid_n, 5)), tickfont=dict(color=C_MUTED)),
                margin=dict(t=16, b=16, l=16, r=16),
            )
            st.plotly_chart(fig_grid, use_container_width=True)
        else:
            st.info("ไม่มีข้อมูล cell-level")

    with col_pie:
        sec("Zone Breakdown")
        tc = dr["total_cells"]
        fig_pie = go.Figure(go.Pie(
            labels=["Dense", "Moderate", "Sparse"],
            values=[dr["n_dense"], dr["n_moderate"], dr["n_sparse"]],
            marker=dict(colors=[C_RED, C_AMBER, C_BLUE],
                        line=dict(color=C_SURFACE, width=2)),
            hole=0.52, textinfo="label+percent",
            hovertemplate="<b>%{label}</b><br>%{value} cells (%{percent})<extra></extra>",
            textfont=dict(color="white", size=13),
        ))
        fig_pie.update_layout(
            **chart_layout(height=300),
            showlegend=False,
            margin=dict(t=16, b=16, l=16, r=80),
            annotations=[dict(
                text="<b>{}</b><br><span style='font-size:10px'>cells</span>".format(tc),
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=16, color=C_TEAL),
            )],
        )
        st.plotly_chart(fig_pie, use_container_width=True)
        st.markdown(
            "| Zone | Cells | % |\n"
            "|------|------:|--:|\n"
            "| \U0001f534 Dense | {} | {:.1f}% |\n".format(dr["n_dense"], dr["n_dense"] / tc * 100) +
            "| \U0001f7e0 Moderate | {} | {:.1f}% |\n".format(dr["n_moderate"], dr["n_moderate"] / tc * 100) +
            "| \U0001f535 Sparse | {} | {:.1f}% |\n".format(dr["n_sparse"], dr["n_sparse"] / tc * 100)
        )

    st.divider()
    sec("Density Overlay — ทุกภาพ")
    gcols = st.columns(4)
    for i, dr_i in enumerate(dens_results):
        p = Path(dr_i.get("overlay_path", ""))
        with gcols[i % 4]:
            if p.exists():
                tc_i = dr_i["total_cells"]
                st.markdown('<div class="img-card">', unsafe_allow_html=True)
                st.image(Image.open(p), use_container_width=True)
                st.markdown(
                    '<div class="img-caption"><b>' + img_label(dr_i["image"]) + '</b><br>'
                    '<span class="badge badge-red">{:.0f}%</span> '.format(dr_i["n_dense"] / tc_i * 100) +
                    '<span class="badge badge-amber">{:.0f}%</span> '.format(dr_i["n_moderate"] / tc_i * 100) +
                    '<span class="badge" style="background:rgba(59,130,246,.15);color:' + C_BLUE + '">'
                    '{:.0f}%</span></div>'.format(dr_i["n_sparse"] / tc_i * 100),
                    unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

    sec("Jet Heatmap Gallery")
    hcols = st.columns(4)
    for i, dr_i in enumerate(dens_results):
        p = Path(dr_i.get("heatmap_path", ""))
        with hcols[i % 4]:
            if p.exists():
                st.markdown('<div class="img-card">', unsafe_allow_html=True)
                st.image(Image.open(p), use_container_width=True)
                st.markdown(
                    '<div class="img-caption"><b>' + img_label(dr_i["image"]) + '</b></div>',
                    unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("\U0001f4cb ข้อมูล Cell-level CSV"):
        df = load_density_csv()
        if not df.empty:
            col_filter, col_dl = st.columns([3, 1])
            with col_filter:
                zone_filter = st.multiselect(
                    "กรอง Zone", ["Dense", "Moderate", "Sparse"],
                    default=["Dense", "Moderate", "Sparse"])
            filtered_df = df[df["zone"].isin(zone_filter)] if zone_filter else df
            st.dataframe(
                filtered_df.style.map(
                    lambda v: "color:" + C_RED if v == "Dense"
                    else ("color:" + C_AMBER if v == "Moderate" else "color:" + C_BLUE),
                    subset=["zone"],
                ),
                use_container_width=True, height=350,
            )
            with col_dl:
                st.download_button(
                    "⬇️ Download CSV",
                    data=filtered_df.to_csv(index=False).encode("utf-8"),
                    file_name="density_cells_filtered.csv", mime="text/csv",
                )


# ======================================================================
# TAB 3 -- GROWTH TRACKING
# ======================================================================
with tab_growth:
    snaps  = gdata["snapshots"]
    gsum   = gdata["summary"]
    labels = ["ภาพ " + str(r["seq"]) for r in snaps]
    covs   = [r["coverage_pct"] for r in snaps]
    deltas = [r["delta_pct"] for r in snaps]
    g_avg  = gsum["coverage_avg"]

    sec("สรุปภาพรวม Growth Analysis")
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    for col, val, lbl, icon, color in [
        (k1, "{:.1f}%".format(gsum["coverage_avg"]),         "Coverage เฉลี่ย",          "\U0001f4ca", ""),
        (k2, "{}%".format(gsum["coverage_max"]),              "Peak ({})".format(gsum["peak_snapshot"]),    "\U0001f51d", ""),
        (k3, "{}%".format(gsum["coverage_min"]),              "Min ({})".format(gsum["trough_snapshot"]),  "\U0001f4c9", "amber"),
        (k4, "{}%".format(gsum["coverage_range"]),            "Coverage Range",                            "↔️", "teal"),
        (k5, "{:+.2f}%".format(gsum["avg_delta_pct"]),        "Avg Δ / Step",                         "\U0001f4d0", "blue"),
        (k6, "{:+.2f}%".format(gsum["overall_delta_pct"]),    "Overall Δ",                            "\U0001f500", ""),
    ]:
        with col: st.markdown(kpi(val, lbl, icon, color), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    sec("Coverage Trend ตามลำดับภาพ")

    fig_line = go.Figure()
    fig_line.add_trace(go.Scatter(
        x=labels, y=covs,
        mode="lines+markers+text",
        line=dict(color=C_GREEN, width=3, shape="spline"),
        marker=dict(size=11, color=C_SURFACE, line=dict(color=C_GREEN, width=3)),
        text=["{:.1f}%".format(c) for c in covs], textposition="top center",
        textfont=dict(color=C_TEXT, size=11),
        hovertemplate="<b>%{x}</b><br>Coverage: %{y:.2f}%<extra></extra>",
        fill="tozeroy", fillcolor="rgba(34,197,94,0.07)", name="Coverage",
    ))
    fig_line.add_hline(
        y=g_avg, line_dash="dot", line_color=C_TEAL, line_width=1.5,
        annotation_text="เฉลี่ย {:.1f}%".format(g_avg),
        annotation_position="top right",
        annotation_font=dict(color=C_TEAL, size=11),
    )
    fig_line.update_layout(
        **chart_layout(height=330, showlegend=False),
        yaxis=dict(range=[55, 98], gridcolor="#1e2a3a", title="Coverage (%)"),
        xaxis=dict(gridcolor="#1e2a3a"),
        margin=dict(t=28, b=16, l=16, r=16),
    )
    st.plotly_chart(fig_line, use_container_width=True)

    col_delta, col_dual = st.columns(2)
    with col_delta:
        sec("Δ Coverage per Step")
        delta_vals   = [d if d is not None else 0 for d in deltas]
        delta_colors = ["#475569"] + [C_GREEN if d >= 0 else C_RED for d in delta_vals[1:]]
        fig_delta = go.Figure(go.Bar(
            x=labels, y=delta_vals,
            marker=dict(color=delta_colors, line=dict(color="rgba(0,0,0,0)")),
            text=["--" if d is None else "{:+.1f}%".format(d) for d in deltas],
            textposition="outside", textfont=dict(color=C_TEXT, size=10),
            hovertemplate="<b>%{x}</b><br>Δ: %{y:+.2f}%<extra></extra>",
        ))
        fig_delta.add_hline(y=0, line_color=C_BORDER, line_width=1.5)
        fig_delta.update_layout(
            **chart_layout(height=300, showlegend=False),
            yaxis=dict(range=[-13, 13], gridcolor="#1e2a3a", title="Δ Coverage (%)"),
            xaxis=dict(gridcolor="#1e2a3a"),
            bargap=0.35, margin=dict(t=28, b=16, l=16, r=16),
        )
        st.plotly_chart(fig_delta, use_container_width=True)

    with col_dual:
        sec("Coverage vs Dense Zone")
        dense_vals = [r["dense_pct"] for r in snaps]
        fig_dual = go.Figure()
        fig_dual.add_trace(go.Scatter(
            x=labels, y=covs, name="Coverage (%)",
            mode="lines+markers",
            line=dict(color=C_GREEN, width=2.5, shape="spline"),
            marker=dict(size=8, color=C_GREEN),
        ))
        fig_dual.add_trace(go.Scatter(
            x=labels, y=dense_vals, name="Dense Zone (%)",
            mode="lines+markers",
            line=dict(color=C_RED, width=2, dash="dot", shape="spline"),
            marker=dict(size=8, color=C_RED),
        ))
        fig_dual.update_layout(
            **chart_layout(height=300),
            yaxis=dict(range=[55, 100], gridcolor="#1e2a3a", title="(%)"),
            xaxis=dict(gridcolor="#1e2a3a"),
            legend=dict(orientation="h", x=0, y=1.12,
                        bgcolor="rgba(0,0,0,0)", font=dict(color=C_TEXT, size=11)),
            margin=dict(t=40, b=16, l=16, r=16),
        )
        st.plotly_chart(fig_dual, use_container_width=True)

    sec("ข้อมูลรายละเอียดต่อ Snapshot")
    df_growth = pd.DataFrame([{
        "Snapshot":      "ภาพ " + str(r["seq"]),
        "วันที่":        r["date"],
        "Coverage (%)":  r["coverage_pct"],
        "Δ Coverage":    ("--" if r["delta_pct"] is None else "{:+.2f}%".format(r["delta_pct"])),
        "Dense (%)":     r["dense_pct"],
        "Moderate (%)":  r["moderate_pct"],
        "Sparse (%)":    r["sparse_pct"],
        "Wolffia px":    "{:,}".format(r["wolffia_px"]),
    } for r in snaps])
    st.dataframe(df_growth, use_container_width=True, hide_index=True, height=280)

    col_dl1, col_dl2 = st.columns(2)
    with col_dl1:
        st.download_button(
            "⬇️ Export CSV",
            data=df_growth.to_csv(index=False).encode("utf-8-sig"),
            file_name="wolffia_growth.csv", mime="text/csv",
        )
    with col_dl2:
        html_path = GROWTH_DIR / "growth_report.html"
        if html_path.exists():
            st.download_button(
                "⬇️ Download HTML Report",
                data=open(html_path, encoding="utf-8").read().encode("utf-8"),
                file_name="wolffia_growth_report.html", mime="text/html",
            )

    with st.expander("\U0001f4cb Growth Summary JSON"):
        st.json(gsum)


# ======================================================================
# TAB 4 -- CONTAMINATION
# ======================================================================
with tab_contam:
    if not contam_results:
        st.warning("ยังไม่มีข้อมูล — กรุณารัน `python src/contamination.py` ก่อน")
        st.stop()

    threshold    = contam_results[0]["alert_threshold_pct"]
    contam_pcts  = [r["total_contamination_pct"] for r in contam_results]
    total_blobs  = sum(len(r["blobs"]) for r in contam_results)
    avg_contam   = round(sum(contam_pcts) / len(contam_pcts), 2)
    max_contam   = max(contam_pcts)
    min_contam   = min(contam_pcts)
    max_lbl_c    = img_label(contam_results[contam_pcts.index(max_contam)]["image"])
    alerts_count = sum(1 for r in contam_results if r["alert"])

    sec("ภาพรวม Contamination Detection")
    k1, k2, k3, k4, k5 = st.columns(5)
    for col, val, lbl, icon, color in [
        (k1, "{:.2f}%".format(avg_contam),  "Contamination เฉลี่ย",            "\U0001f52c", ""),
        (k2, "{:.2f}%".format(max_contam), "สูงสุด · " + max_lbl_c,     "\U0001f4c8", "red"),
        (k3, "{:.2f}%".format(min_contam), "ต่ำสุด",                          "\U0001f4c9", ""),
        (k4, str(total_blobs),             "Blobs ทั้งหมด",              "\U0001f7e4", "amber"),
        (k5, ("\U0001f6a8 " if alerts_count > 0 else "✅ ") + str(alerts_count),
             "Alerts (>{:.0f}%)".format(threshold), "⚠️", "red" if alerts_count > 0 else ""),
    ]:
        with col: st.markdown(kpi(val, lbl, icon, color), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    sec("Contamination % ต่อภาพ")

    labels_c     = [img_label(r["image"]) for r in contam_results]
    bar_colors_c = [
        C_RED if r["alert"] else (C_AMBER if r["total_contamination_pct"] >= avg_contam else C_GREEN)
        for r in contam_results
    ]
    fig_cbar = go.Figure()
    fig_cbar.add_trace(go.Bar(
        x=labels_c, y=contam_pcts,
        marker=dict(color=bar_colors_c, line=dict(color="rgba(0,0,0,0)")),
        text=["{:.2f}%".format(v) for v in contam_pcts], textposition="outside",
        textfont=dict(color=C_TEXT, size=11),
        customdata=[[len(r["blobs"])] for r in contam_results],
        hovertemplate="<b>%{x}</b><br>Contamination: %{y:.2f}%<br>Blobs: %{customdata[0]}<extra></extra>",
    ))
    fig_cbar.add_hline(
        y=threshold, line_dash="dash", line_color=C_RED, line_width=1.5,
        annotation_text="Threshold {:.0f}%".format(threshold),
        annotation_font=dict(color=C_RED, size=11), annotation_position="top right",
    )
    fig_cbar.add_hline(
        y=avg_contam, line_dash="dot", line_color=C_AMBER, line_width=1,
        annotation_text="เฉลี่ย {:.2f}%".format(avg_contam),
        annotation_font=dict(color=C_AMBER, size=11), annotation_position="bottom right",
    )
    fig_cbar.update_layout(
        **chart_layout(height=300, showlegend=False),
        yaxis=dict(range=[0, max(threshold + 2, max_contam + 2)],
                   gridcolor="#1e2a3a", title="Contamination (%)"),
        xaxis=dict(gridcolor="#1e2a3a"),
        bargap=0.35, margin=dict(t=28, b=16, l=16, r=16),
    )
    st.plotly_chart(fig_cbar, use_container_width=True)

    col_blob_bar, col_status = st.columns([3, 2])
    with col_blob_bar:
        sec("จำนวน Blobs ต่อภาพ")
        blob_counts = [len(r["blobs"]) for r in contam_results]
        fig_blobs = go.Figure(go.Bar(
            x=labels_c, y=blob_counts,
            marker=dict(
                color=[C_RED if r["alert"] else C_GREEN for r in contam_results],
                line=dict(color="rgba(0,0,0,0)"),
            ),
            text=blob_counts, textposition="outside",
            textfont=dict(color=C_TEXT, size=11),
            hovertemplate="<b>%{x}</b><br>Blobs: %{y}<extra></extra>",
        ))
        fig_blobs.update_layout(
            **chart_layout(height=260, showlegend=False),
            yaxis=dict(gridcolor="#1e2a3a", title="จำนวน Blobs"),
            xaxis=dict(gridcolor="#1e2a3a"),
            bargap=0.35, margin=dict(t=28, b=16, l=16, r=16),
        )
        st.plotly_chart(fig_blobs, use_container_width=True)

    with col_status:
        sec("สถานะต่อภาพ")
        status_rows = [{
            "ภาพ":           img_label(r["image"]),
            "Contamination": "{:.2f}%".format(r["total_contamination_pct"]),
            "Blobs":         len(r["blobs"]),
            "Status":        "\U0001f6a8 ALERT" if r["alert"] else "✅ OK",
        } for r in contam_results]
        st.dataframe(
            pd.DataFrame(status_rows), use_container_width=True, hide_index=True, height=260)

    st.divider()
    sec("Contamination Overlay — ทุกภาพ")
    gcols = st.columns(4)
    for i, r in enumerate(contam_results):
        p = Path(r["output"])
        with gcols[i % 4]:
            if p.exists():
                icon_c    = "\U0001f6a8" if r["alert"] else ("\U0001f534" if r["total_contamination_pct"] >= avg_contam else "\U0001f7e2")
                badge_cls = "badge-red" if r["alert"] else ("badge-amber" if r["total_contamination_pct"] >= avg_contam else "badge-green")
                st.markdown('<div class="img-card">', unsafe_allow_html=True)
                st.image(Image.open(p), use_container_width=True)
                st.markdown(
                    '<div class="img-caption"><b>' + img_label(r["image"]) + '</b><br>'
                    '<span class="badge ' + badge_cls + '">' + icon_c + ' {:.2f}%</span>'.format(r["total_contamination_pct"]) +
                    '&nbsp;<span style="color:' + C_MUTED + ';font-size:.75rem">' + str(len(r["blobs"])) + ' blobs</span></div>',
                    unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

    st.divider()
    sec("วิเคราะห์รายภาพ (Blob Detail)")
    sel_c = st.selectbox(
        "เลือกภาพ", range(len(contam_results)),
        format_func=lambda i: (
            img_label(contam_results[i]["image"]) + "  --  "
            "{:.2f}%  ({} blobs)".format(
                contam_results[i]["total_contamination_pct"],
                len(contam_results[i]["blobs"]))
        ),
        key="sel_contam",
    )
    cr = contam_results[sel_c]
    col_orig, col_vis = st.columns(2)
    with col_orig:
        st.caption("\U0001f4f7 ภาพต้นฉบับ")
        p = IMAGE_DIR / cr["image"]
        if p.exists():
            st.image(Image.open(p), use_container_width=True)
    with col_vis:
        st.caption("\U0001f534 Contamination Overlay")
        p = Path(cr["output"])
        if p.exists():
            st.image(Image.open(p), use_container_width=True)

    if cr["blobs"]:
        sec("รายละเอียด Blobs")
        col_tbl, col_scatter = st.columns([2, 3])
        with col_tbl:
            df_blobs = pd.DataFrame([{
                "ID":     b["blob_id"],
                "Area":   "{:,} px".format(b["area_px"]),
                "% Tank": "{:.3f}%".format(b["pct_of_tank"]),
                "Cx":     "{:.0f}".format(b["center"][0]),
                "Cy":     "{:.0f}".format(b["center"][1]),
                "Aspect": "{:.2f}".format(b["aspect_ratio"]),
                "Solid.": "{:.3f}".format(b["solidity"]),
            } for b in cr["blobs"]])
            st.dataframe(df_blobs, hide_index=True, use_container_width=True)
            st.markdown(
                "**Total:** {:,} px -- **{:.2f}%** of tank".format(
                    cr["total_contamination_px"], cr["total_contamination_pct"])
            )

        with col_scatter:
            sec("Blob Locations")
            orig_p = IMAGE_DIR / cr["image"]
            img_w, img_h = (Image.open(orig_p).size if orig_p.exists() else (1920, 1440))
            fig_scatter = go.Figure()
            for b in cr["blobs"]:
                bx, by, bw, bh = b["bbox"]
                fig_scatter.add_shape(
                    type="rect", x0=bx, y0=by, x1=bx + bw, y1=by + bh,
                    line=dict(color=C_RED, width=1.5),
                    fillcolor="rgba(239,68,68,0.08)",
                )
                fig_scatter.add_trace(go.Scatter(
                    x=[b["center"][0]], y=[b["center"][1]],
                    mode="markers+text",
                    marker=dict(size=10, color=C_RED, line=dict(color="white", width=1)),
                    text=["#" + str(b["blob_id"])],
                    textposition="top center",
                    textfont=dict(color=C_RED, size=11),
                    hovertemplate=(
                        "<b>Blob #{}</b><br>".format(b["blob_id"]) +
                        "Area: {:,} px<br>".format(b["area_px"]) +
                        "% tank: {:.3f}%<extra></extra>".format(b["pct_of_tank"])
                    ),
                    showlegend=False,
                ))
            fig_scatter.update_layout(
                **chart_layout(height=380),
                xaxis=dict(range=[0, img_w], showgrid=False, zeroline=False, title="X (px)"),
                yaxis=dict(range=[img_h, 0], showgrid=False, zeroline=False,
                           title="Y (px)", autorange=False),
                margin=dict(t=16, b=28, l=50, r=16),
            )
            st.plotly_chart(fig_scatter, use_container_width=True)
    else:
        st.info("ไม่พบ contamination blobs ในภาพนี้ ({:.2f}%)".format(cr["total_contamination_pct"]))

    with st.expander("\U0001f4cb Raw JSON"):
        st.json(cr)

    log_path = CONTAM_DIR / "alert_log.txt"
    if log_path.exists():
        with st.expander("\U0001f4cb Alert Log"):
            st.code(log_path.read_text(encoding="utf-8"), language="text")


# -- Footer ---------------------------------------------------------------------
st.markdown(
    '<div style="border-top:1px solid ' + C_BORDER + ';margin-top:2.5rem;padding-top:1.2rem;'
    'text-align:center;color:' + C_MUTED + ';font-size:.8rem;">'
    '\U0001f33f Wolffia Vision Dashboard &nbsp;·&nbsp; '
    'HSV Threshold + Shared ROI + 20×20 Grid Density &nbsp;·&nbsp; '
    'Powered by OpenCV &amp; Streamlit'
    '</div>',
    unsafe_allow_html=True,
)
