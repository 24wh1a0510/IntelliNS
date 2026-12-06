"""
IntelliNS Space Dashboard
=========================
Matches the UI in the screenshot:
  - Dark sidebar: Overview, 3D Digital Twin, Telemetry, Anomalies, Alerts, Logs, Settings
  - Top stats: Overall Health, Active Alerts, Subsystems, Last Update
  - Center: satellite image
  - Right: Subsystem Health table
  - Bottom-left: Telemetry Stream (Temperature, Battery, Power, Vibration)
  - Bottom-center: Anomaly Score gauge
  - Bottom-right: Latest Alert card

Runs entirely on the SpaceSimulator — no real ESA data needed.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "simulator"))

from space_simulator import SpaceSimulator, SUBSYSTEMS, CHANNELS

# ── helpers ───────────────────────────────────────────────────────────────────
import base64

def _img_b64(path: Path) -> str:
    """Return base64-encoded image string for inline HTML embedding."""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

# ── page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="IntelliNS Space",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS: dark theme matching the screenshot ───────────────────────────────────
st.markdown("""
<style>
/* ---------- base ---------- */
html, body, [class*="css"] {
    font-family: 'Inter', 'Segoe UI', sans-serif;
    background-color: #0d1117 !important;
    color: #e6edf3 !important;
}
.block-container { padding: 0 1rem 1rem 1rem !important; }
section[data-testid="stSidebar"] > div { padding-top: 0 !important; }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {
    background: #0d1117 !important;
    border-right: 1px solid #30363d !important;
    min-width: 210px !important;
    max-width: 210px !important;
}
[data-testid="stSidebar"] * { color: #e6edf3 !important; }

/* nav buttons */
[data-testid="stSidebar"] .stButton > button {
    background: #161b22 !important;
    color: #e6edf3 !important;
    border: 1px solid #30363d !important;
    border-radius: 8px !important;
    font-size: 0.95rem !important;
    font-weight: 500 !important;
    padding: 10px 14px !important;
    text-align: left !important;
    width: 100% !important;
    margin-bottom: 4px !important;
    transition: background 0.15s, border-color 0.15s;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background: #1f2d3d !important;
    border-color: #58a6ff !important;
    color: #58a6ff !important;
}
/* active page button highlight */
[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
    background: #1f6feb !important;
    border-color: #388bfd !important;
    color: #ffffff !important;
    font-weight: 700 !important;
}

/* ---------- hide default streamlit chrome ---------- */
#MainMenu, footer, header { visibility: hidden; }

/* ---------- stat cards ---------- */
.stat-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 16px 20px;
    height: 95px;
}
.stat-label { color: #c9d1d9; font-size: 0.82rem; text-transform: uppercase; letter-spacing: .07em; margin-bottom: 4px; font-weight: 600; }
.stat-value { font-size: 2rem; font-weight: 700; line-height: 1.1; }
.stat-sub   { color: #8b949e; font-size: 0.82rem; margin-top: 3px; }
.green  { color: #3fb950; }
.red    { color: #f85149; }
.white  { color: #e6edf3; }
.blue   { color: #58a6ff; }

/* ---------- section cards ---------- */
.panel {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 14px;
}
.panel-title {
    color: #c9d1d9;
    font-size: 0.88rem;
    text-transform: uppercase;
    letter-spacing: .07em;
    margin-bottom: 10px;
    font-weight: 600;
}

/* ---------- subsystem table rows ---------- */
.ss-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 7px 0;
    border-bottom: 1px solid #21262d;
    font-size: 0.93rem;
}
.ss-row:last-child { border-bottom: none; }
.ss-name { color: #e6edf3; font-weight: 500; }
.badge-normal   { color: #3fb950; font-size: 0.88rem; font-weight: 600; }
.badge-warning  { color: #d29922; font-size: 0.88rem; font-weight: 600; }
.badge-critical { color: #f85149; font-size: 0.88rem; font-weight: 600; }
.ss-pct { color: #c9d1d9; font-size: 0.9rem; font-weight: 600; min-width: 36px; text-align: right; }

/* ---------- alert card ---------- */
.alert-card {
    background: #1c1a1a;
    border: 1px solid #f8514940;
    border-radius: 8px;
    padding: 14px;
}
.alert-icon { font-size: 1.4rem; }
.alert-title { color: #e6edf3; font-size: 0.95rem; font-weight: 600; margin-top: 4px; }
.alert-meta  { color: #c9d1d9; font-size: 0.83rem; margin-top: 6px; }
.alert-btn {
    display: inline-block;
    margin-top: 10px;
    background: #1f6feb;
    color: #fff !important;
    padding: 6px 16px;
    border-radius: 6px;
    font-size: 0.85rem;
    font-weight: 600;
    text-decoration: none;
}
.no-alert-card {
    background: #0d2114;
    border: 1px solid #238636;
    border-radius: 8px;
    padding: 14px;
    color: #3fb950;
    font-size: 0.93rem;
    font-weight: 500;
}

/* ---------- nav item style ---------- */
.nav-item {
    padding: 8px 12px;
    border-radius: 6px;
    margin: 2px 0;
    cursor: pointer;
    font-size: 0.85rem;
}
.nav-active {
    background: #1f6feb;
    color: #fff !important;
}
</style>
""", unsafe_allow_html=True)

# ── session state ─────────────────────────────────────────────────────────────
if "sim" not in st.session_state:
    st.session_state.sim = SpaceSimulator()
if "running" not in st.session_state:
    st.session_state.running = False
if "alerts" not in st.session_state:
    st.session_state.alerts = []
if "anomaly_scores" not in st.session_state:
    st.session_state.anomaly_scores = []
if "page" not in st.session_state:
    st.session_state.page = "Overview"

sim: SpaceSimulator = st.session_state.sim

# ── sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    # Logo / brand
    st.markdown("""
    <div style='padding: 16px 12px 8px 12px; border-bottom: 1px solid #30363d; margin-bottom: 8px;'>
      <span style='color:#58a6ff; font-weight:700; font-size:1.1rem; letter-spacing:0.02em;'>🛰️ IntelliNS Space</span>
    </div>
    """, unsafe_allow_html=True)

    nav_items = [
        ("Overview",       "📊"),
        ("3D Digital Twin","🌐"),
        ("Telemetry",      "📡"),
        ("Anomalies",      "⚠️"),
        ("Alerts",         "🔔"),
        ("Logs",           "📋"),
        ("Settings",       "⚙️"),
    ]

    for label, icon in nav_items:
        active = st.session_state.page == label
        if st.button(f"{icon}  {label}", key=f"nav_{label}",
                     use_container_width=True,
                     type="primary" if active else "secondary"):
            st.session_state.page = label
            st.rerun()

    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

    # Control buttons
    st.markdown("<div style='border-top:1px solid #21262d; padding-top:12px;'></div>",
                unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    if col_a.button("▶ Start" if not st.session_state.running else "⏸ Pause",
                    use_container_width=True, key="btn_start"):
        st.session_state.running = not st.session_state.running
        if st.session_state.running:
            sim.start()
        else:
            sim.stop()

    if col_b.button("↺ Reset", use_container_width=True, key="btn_reset"):
        st.session_state.running = False
        st.session_state.alerts = []
        st.session_state.anomaly_scores = []
        sim.reset()

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    # Fault injection
    st.markdown("<div style='color:#c9d1d9;font-size:0.85rem;font-weight:600;text-transform:uppercase;"
                "letter-spacing:.07em;padding:6px 0 2px 0;'>⚡ Inject Fault</div>",
                unsafe_allow_html=True)
    fault_ss = st.selectbox("Subsystem", list(SUBSYSTEMS.keys()),
                             label_visibility="collapsed", key="fault_ss")
    if st.button("⚡ Inject", use_container_width=True, key="btn_inject"):
        sim.inject_fault(fault_ss)
        ts = time.strftime("%I:%M:%S %p")
        st.session_state.alerts.insert(0, {
            "title": f"Fault injected in {fault_ss}",
            "subsystem": fault_ss,
            "severity": "High",
            "time": ts,
        })

# ── step simulator ────────────────────────────────────────────────────────────
if st.session_state.running:
    for _ in range(3):
        row = sim.step()

    # Compute a simple anomaly score from recent data
    hist = sim.history_df()
    if len(hist) >= 10:
        recent = hist[CHANNELS].tail(20)
        # Z-score based anomaly: max absolute deviation across channels
        zscores = (recent - recent.mean()) / (recent.std() + 1e-9)
        score = float(np.clip(zscores.abs().max().max() / 6.0, 0.0, 1.0))
    else:
        score = 0.1
    st.session_state.anomaly_scores.append(score)
    if len(st.session_state.anomaly_scores) > 200:
        st.session_state.anomaly_scores.pop(0)

    # Auto-create alert when fault is active
    fault = sim.active_fault
    if fault and (not st.session_state.alerts or
                  st.session_state.alerts[0].get("subsystem") != fault.subsystem or
                  st.session_state.alerts[0].get("auto")):
        ts = time.strftime("%I:%M:%S %p")
        new_alert = {
            "title": f"High temperature detected in {fault.subsystem} subsystem"
                     if "Thermal" in fault.subsystem
                     else f"Anomaly detected in {fault.subsystem} subsystem",
            "subsystem": fault.subsystem,
            "severity": "High",
            "time": ts,
            "auto": True,
        }
        # Only insert if not already the top alert for this subsystem
        if not st.session_state.alerts or \
           st.session_state.alerts[0].get("subsystem") != fault.subsystem:
            st.session_state.alerts.insert(0, new_alert)

hist = sim.history_df()
sh   = sim.subsystem_health()
overall_health = sim.overall_health()
active_alerts  = sim.active_alerts()
last_update    = time.strftime("%I:%M:%S %p")
scores = st.session_state.anomaly_scores
current_score = scores[-1] if scores else 0.0

# ── header ────────────────────────────────────────────────────────────────────
page = st.session_state.page

# ── page header (title changes with nav) ──────────────────────────────────────
page_icons = {
    "Overview": "📊", "3D Digital Twin": "🌐", "Telemetry": "📡",
    "Anomalies": "⚠️", "Alerts": "🔔", "Logs": "📋", "Settings": "⚙️",
}
st.markdown(f"""
<div style='padding: 10px 0 8px 0; border-bottom: 1px solid #30363d; margin-bottom: 12px;
            display:flex; align-items:center; justify-content:space-between;'>
  <span style='font-size:1.2rem; font-weight:700; color:#e6edf3;'>{page_icons.get(page,'')} {page}</span>
  <span style='color:#8b949e; font-size:0.9rem;'>🔔 &nbsp; 🔔 &nbsp; ⚙️</span>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: 3D DIGITAL TWIN
# ══════════════════════════════════════════════════════════════════════════════
if page == "3D Digital Twin":
    fault = sim.active_fault
    body_color = "#f85149" if fault else "#1f6feb"
    twin = go.Figure()
    twin.add_trace(go.Mesh3d(
        x=[-1,1,1,-1,-1,1,1,-1], y=[-0.6,-0.6,0.6,0.6,-0.6,-0.6,0.6,0.6],
        z=[-0.8,-0.8,-0.8,-0.8,0.8,0.8,0.8,0.8],
        i=[7,0,0,0,4,4,6,6,4,0,3,2], j=[3,4,1,2,5,6,5,2,0,1,6,3],
        k=[0,7,2,3,6,7,1,1,5,5,7,6],
        color=body_color, opacity=0.9,
        lighting=dict(ambient=0.4, diffuse=0.8, specular=0.5),
    ))
    for px_off in [-2.8, 2.8]:
        twin.add_trace(go.Mesh3d(
            x=[px_off-0.9,px_off+0.9,px_off+0.9,px_off-0.9,px_off-0.9,px_off+0.9,px_off+0.9,px_off-0.9],
            y=[-0.05,-0.05,0.05,0.05,-0.05,-0.05,0.05,0.05],
            z=[-0.7,-0.7,-0.7,-0.7,0.7,0.7,0.7,0.7],
            i=[7,0,0,0,4,4,6,6,4,0,3,2], j=[3,4,1,2,5,6,5,2,0,1,6,3],
            k=[0,7,2,3,6,7,1,1,5,5,7,6],
            color="#ffd600", opacity=0.85, showscale=False,
        ))
    twin.add_trace(go.Scatter3d(
        x=[-3.7,3.7], y=[0,0], z=[0,0],
        mode="lines", line=dict(width=5, color="#546e7a"), showlegend=False,
    ))
    twin.update_layout(
        height=520,
        paper_bgcolor="#161b22",
        scene=dict(
            bgcolor="#0d1117",
            xaxis=dict(visible=False, range=[-4,4]),
            yaxis=dict(visible=False, range=[-2,2]),
            zaxis=dict(visible=False, range=[-2,2]),
            camera=dict(eye=dict(x=1.6, y=1.0, z=0.9)),
        ),
        margin=dict(l=0, r=0, t=0, b=0),
    )
    c1, c2 = st.columns([3, 1])
    with c1:
        st.plotly_chart(twin, use_container_width=True)
    with c2:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("<div class='panel-title'>Subsystem Status</div>", unsafe_allow_html=True)
        for name, info in sh.items():
            dot = "🟢" if info["status"]=="Normal" else ("🟡" if info["status"]=="Warning" else "🔴")
            st.markdown(f"<div class='ss-row'><span class='ss-name'>{dot} {name}</span>"
                        f"<span class='ss-pct'>{info['health']}%</span></div>",
                        unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    st.stop()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: TELEMETRY
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Telemetry":
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown("<div class='panel-title'>Live Telemetry — All Channels</div>", unsafe_allow_html=True)
    if len(hist) >= 2:
        palette = {"Temperature":"#f85149","Battery":"#d29922","Power":"#58a6ff","Vibration":"#3fb950"}
        fig = go.Figure()
        for ch in CHANNELS:
            fig.add_trace(go.Scatter(
                y=hist[ch].values.astype(float), mode="lines", name=ch,
                line=dict(color=palette[ch], width=2),
            ))
        fig.update_layout(
            height=420, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0d1117",
            font=dict(color="#c9d1d9", size=13),
            legend=dict(orientation="h", y=-0.12, font=dict(size=12)),
            margin=dict(l=8,r=8,t=8,b=8),
            xaxis=dict(showgrid=True,gridcolor="#21262d",color="#8b949e"),
            yaxis=dict(showgrid=True,gridcolor="#21262d",color="#8b949e"),
        )
        st.plotly_chart(fig, use_container_width=True)
        # Raw data table
        st.markdown("<div class='panel-title' style='margin-top:12px'>Recent Samples</div>",
                    unsafe_allow_html=True)
        st.dataframe(
            hist[CHANNELS].tail(20).round(3).reset_index(drop=True),
            use_container_width=True,
        )
    else:
        st.info("▶ Press Start to stream telemetry")
    st.markdown("</div>", unsafe_allow_html=True)
    st.stop()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: ANOMALIES
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Anomalies":
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("<div class='panel-title'>Anomaly Score History</div>", unsafe_allow_html=True)
        if len(scores) > 1:
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(
                y=scores, mode="lines", fill="tozeroy",
                line=dict(color="#58a6ff", width=2),
                fillcolor="rgba(88,166,255,0.15)",
            ))
            fig2.add_hline(y=0.5, line_dash="dash", line_color="#f85149",
                           annotation_text="Alert threshold", annotation_font_color="#f85149")
            fig2.update_layout(
                height=320, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0d1117",
                font=dict(color="#c9d1d9"), margin=dict(l=8,r=8,t=8,b=8),
                xaxis=dict(showgrid=True,gridcolor="#21262d",color="#8b949e"),
                yaxis=dict(showgrid=True,gridcolor="#21262d",range=[0,1],color="#8b949e"),
            )
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("Start telemetry to see anomaly history")
        st.markdown("</div>", unsafe_allow_html=True)
    with c2:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("<div class='panel-title'>Current Score</div>", unsafe_allow_html=True)
        score_now = scores[-1] if scores else 0.0
        risk = "🔴 High" if score_now>=0.7 else ("🟡 Medium" if score_now>=0.4 else "🟢 Low")
        st.markdown(f"""
        <div style='text-align:center;padding:30px 0'>
          <div style='font-size:3.5rem;font-weight:700;color:#e6edf3'>{score_now:.2f}</div>
          <div style='font-size:1.1rem;margin-top:8px'>Risk Level: {risk}</div>
        </div>""", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    st.stop()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: ALERTS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Alerts":
    alerts_list = st.session_state.alerts
    if not alerts_list:
        st.success("✓ No active alerts — all systems nominal")
    else:
        for i, alert in enumerate(alerts_list):
            sev_color = "#f85149" if alert.get("severity") == "High" else "#d29922"
            with st.expander(f"⚠️  {alert['title']}  —  {alert.get('time','')}", expanded=(i==0)):
                col1, col2, col3 = st.columns(3)
                col1.metric("Subsystem", alert.get("subsystem", "—"))
                col2.metric("Severity",  alert.get("severity", "—"))
                col3.metric("Time",      alert.get("time", "—"))
                st.markdown(f"""
                <div style='background:#161b22;border:1px solid #30363d;border-radius:8px;padding:14px;margin-top:8px'>
                  <div style='color:#c9d1d9;font-size:0.9rem;margin-bottom:8px'><b>Evidence:</b> Anomaly score exceeded threshold. {alert.get('subsystem','Unknown')} subsystem channel deviation detected.</div>
                  <div style='color:#c9d1d9;font-size:0.9rem;margin-bottom:8px'><b>Impact:</b> Subsystem health degraded. Monitor adjacent subsystems for correlation.</div>
                  <div style='color:#3fb950;font-size:0.9rem'><b>Recommended Action:</b> Verify sensor readings. If persistent, switch to backup system and notify ground control.</div>
                </div>""", unsafe_allow_html=True)
    st.stop()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: LOGS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Logs":
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown("<div class='panel-title'>Event Log</div>", unsafe_allow_html=True)
    if not st.session_state.alerts:
        st.info("No events logged yet. Start telemetry to begin.")
    else:
        log_data = []
        for a in st.session_state.alerts:
            log_data.append({
                "Time": a.get("time","—"),
                "Subsystem": a.get("subsystem","—"),
                "Event": a.get("title","—"),
                "Severity": a.get("severity","—"),
            })
        st.dataframe(pd.DataFrame(log_data), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
    st.stop()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: SETTINGS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Settings":
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown("<div class='panel-title'>System Settings</div>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Simulation**")
        st.slider("Fault magnitude (σ)", 1.0, 10.0, 5.0, key="fault_mag")
        st.slider("Fault duration (samples)", 10, 100, 40, key="fault_dur")
        st.slider("Anomaly alert threshold", 0.1, 0.9, 0.5, key="alert_thresh")
    with col2:
        st.markdown("**Display**")
        st.selectbox("Refresh rate", ["Fast (0.5s)", "Normal (1s)", "Slow (2s)"], key="refresh_rate")
        st.selectbox("Chart window", ["Last 50", "Last 100", "Last 200", "All"], key="chart_window")
    st.markdown("</div>", unsafe_allow_html=True)
    st.stop()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: OVERVIEW (default — falls through to existing content below)
# ══════════════════════════════════════════════════════════════════════════════

# ── top stats row ─────────────────────────────────────────────────────────────
s1, s2, s3, s4 = st.columns(4)

health_color = "green" if overall_health >= 75 else ("red" if overall_health < 50 else "white")
health_label = "Good" if overall_health >= 75 else ("Critical" if overall_health < 50 else "Warning")

with s1:
    st.markdown(f"""
    <div class='stat-card'>
      <div class='stat-label'>Overall Health</div>
      <div class='stat-value {health_color}'>{overall_health}%</div>
      <div class='stat-sub {health_color}'>{health_label}</div>
    </div>""", unsafe_allow_html=True)

with s2:
    alert_color = "red" if active_alerts > 0 else "green"
    alert_label = "Critical" if active_alerts > 0 else "None"
    st.markdown(f"""
    <div class='stat-card'>
      <div class='stat-label'>Active Alerts</div>
      <div class='stat-value {alert_color}'>{active_alerts}</div>
      <div class='stat-sub'>{alert_label}</div>
    </div>""", unsafe_allow_html=True)

with s3:
    st.markdown(f"""
    <div class='stat-card'>
      <div class='stat-label'>Subsystems</div>
      <div class='stat-value white'>{len(SUBSYSTEMS)}</div>
      <div class='stat-sub'>Monitored</div>
    </div>""", unsafe_allow_html=True)

with s4:
    st.markdown(f"""
    <div class='stat-card'>
      <div class='stat-label'>Last Update</div>
      <div class='stat-value blue' style='font-size:1.35rem'>{last_update}</div>
      <div class='stat-sub green'>● Live</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

# ── middle row: satellite image | subsystem health ────────────────────────────
mid_left, mid_right = st.columns([6, 4])

with mid_left:
    # Satellite image — check several locations and extensions
    sat_img = next(
        (p for p in [
            ROOT / "satellite.jpeg",
            ROOT / "satellite.jpg",
            ROOT / "satellite.png",
            ROOT / "dashboard" / "satellite.jpeg",
            ROOT / "dashboard" / "satellite.jpg",
            ROOT / "dashboard" / "satellite.png",
        ] if p.exists()),
        None,
    )
    if sat_img is not None:
        st.markdown(
            f"<div style='height:320px;overflow:hidden;border-radius:8px;background:#0d1117;'>"
            f"<img src='data:image/jpeg;base64,{_img_b64(sat_img)}' "
            f"style='width:100%;height:100%;object-fit:contain;object-position:center top;border-radius:8px;'/>"
            f"</div>",
            unsafe_allow_html=True,
        )
    else:
        # Render a 3D satellite twin as fallback
        fault = sim.active_fault
        body_color = "#f85149" if fault else "#1f6feb"

        twin = go.Figure()
        # Bus
        twin.add_trace(go.Mesh3d(
            x=[-1, 1, 1,-1,-1, 1, 1,-1],
            y=[-0.6,-0.6, 0.6, 0.6,-0.6,-0.6, 0.6, 0.6],
            z=[-0.8,-0.8,-0.8,-0.8, 0.8, 0.8, 0.8, 0.8],
            i=[7,0,0,0,4,4,6,6,4,0,3,2],
            j=[3,4,1,2,5,6,5,2,0,1,6,3],
            k=[0,7,2,3,6,7,1,1,5,5,7,6],
            color=body_color, opacity=0.9,
            lighting=dict(ambient=0.4, diffuse=0.8, specular=0.5),
        ))
        # Solar panels
        for px_off in [-2.8, 2.8]:
            twin.add_trace(go.Mesh3d(
                x=[px_off-0.9, px_off+0.9, px_off+0.9, px_off-0.9,
                   px_off-0.9, px_off+0.9, px_off+0.9, px_off-0.9],
                y=[-0.05,-0.05, 0.05, 0.05,-0.05,-0.05, 0.05, 0.05],
                z=[-0.7,-0.7,-0.7,-0.7, 0.7, 0.7, 0.7, 0.7],
                i=[7,0,0,0,4,4,6,6,4,0,3,2],
                j=[3,4,1,2,5,6,5,2,0,1,6,3],
                k=[0,7,2,3,6,7,1,1,5,5,7,6],
                color="#ffd600", opacity=0.85, showscale=False,
            ))
        twin.add_trace(go.Scatter3d(
            x=[-3.7, 3.7], y=[0,0], z=[0,0],
            mode="lines", line=dict(width=5, color="#546e7a"),
            showlegend=False,
        ))
        twin.update_layout(
            height=280,
            paper_bgcolor="#161b22",
            scene=dict(
                bgcolor="#0d1117",
                xaxis=dict(visible=False, range=[-4,4]),
                yaxis=dict(visible=False, range=[-2,2]),
                zaxis=dict(visible=False, range=[-2,2]),
                camera=dict(eye=dict(x=1.6, y=1.0, z=0.9)),
            ),
            margin=dict(l=0, r=0, t=0, b=0),
        )
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.plotly_chart(twin, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

with mid_right:
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown("<div class='panel-title'>Subsystem Health</div>", unsafe_allow_html=True)

    for name, info in sh.items():
        status = info["status"]
        pct    = info["health"]
        if status == "Normal":
            dot_color = "#3fb950"
            badge_cls = "badge-normal"
        elif status == "Warning":
            dot_color = "#d29922"
            badge_cls = "badge-warning"
        else:
            dot_color = "#f85149"
            badge_cls = "badge-critical"

        st.markdown(f"""
        <div class='ss-row'>
          <span class='ss-name'>{name}</span>
          <span class='{badge_cls}'>● {status}</span>
          <span class='ss-pct'>{pct}%</span>
        </div>""", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

# ── bottom row: telemetry | gauge | alert ─────────────────────────────────────
bot_left, bot_mid, bot_right = st.columns([5, 3, 4])

# ── telemetry chart ───────────────────────────────────────────────────────────
with bot_left:
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown("<div class='panel-title'>Telemetry Stream (Live)</div>",
                unsafe_allow_html=True)

    if len(hist) >= 2:
        fig = go.Figure()
        palette = {
            "Temperature": "#f85149",   # red
            "Battery":     "#d29922",   # yellow
            "Power":       "#58a6ff",   # blue
            "Vibration":   "#3fb950",   # green
        }
        # Normalize each channel to 0-100 for a shared y-axis (like screenshot)
        for ch in CHANNELS:
            vals = hist[ch].values.astype(float)
            vmin, vmax = vals.min(), vals.max()
            normalized = (vals - vmin) / (vmax - vmin + 1e-9) * 100
            fig.add_trace(go.Scatter(
                y=normalized,
                mode="lines",
                name=f"{ch} {'(°C)' if ch=='Temperature' else '(%)' if ch=='Battery' else '(W)' if ch=='Power' else '(mm/s)'}",
                line=dict(color=palette[ch], width=1.5),
            ))

        fig.update_layout(
            height=200,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#0d1117",
            font=dict(color="#8b949e", size=11),
            legend=dict(
                orientation="v", x=1.01, y=1,
                font=dict(size=10), bgcolor="rgba(0,0,0,0)",
                itemwidth=30,
            ),
            margin=dict(l=4, r=110, t=4, b=30),
            xaxis=dict(
                showgrid=True, gridcolor="#21262d",
                color="#8b949e", tickfont=dict(size=10),
                title=None,
            ),
            yaxis=dict(
                showgrid=True, gridcolor="#21262d",
                color="#8b949e", range=[0, 110],
                title=None,
            ),
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.markdown(
            "<div style='color:#8b949e;text-align:center;padding:40px 0;font-size:0.85rem'>"
            "▶ Press Start to stream telemetry</div>",
            unsafe_allow_html=True,
        )

    st.markdown("</div>", unsafe_allow_html=True)

# ── anomaly score gauge ───────────────────────────────────────────────────────
with bot_mid:
    st.markdown("<div class='panel' style='text-align:center'>", unsafe_allow_html=True)
    st.markdown("<div class='panel-title'>Anomaly Score</div>", unsafe_allow_html=True)

    score = current_score
    # Gauge color: green < 0.4, yellow < 0.7, red >= 0.7
    if score < 0.4:
        gauge_color = "#3fb950"
        risk_label  = "Low"
        risk_color  = "#3fb950"
    elif score < 0.7:
        gauge_color = "#d29922"
        risk_label  = "Medium"
        risk_color  = "#d29922"
    else:
        gauge_color = "#f85149"
        risk_label  = "High"
        risk_color  = "#f85149"

    gauge_fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number=dict(font=dict(size=36, color="#e6edf3"), valueformat=".2f"),
        gauge=dict(
            axis=dict(
                range=[0, 1],
                tickfont=dict(color="#8b949e", size=10),
                tickcolor="#21262d",
            ),
            bar=dict(color=gauge_color, thickness=0.25),
            bgcolor="#0d1117",
            borderwidth=0,
            steps=[
                dict(range=[0, 0.4],  color="#0d2114"),
                dict(range=[0.4, 0.7], color="#2d1f00"),
                dict(range=[0.7, 1.0], color="#2d0505"),
            ],
            threshold=dict(
                line=dict(color="#8b949e", width=2),
                thickness=0.75,
                value=0.5,
            ),
        ),
    ))
    gauge_fig.update_layout(
        height=200,
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#8b949e"),
        margin=dict(l=10, r=10, t=10, b=10),
    )
    st.plotly_chart(gauge_fig, use_container_width=True)

    st.markdown(
        f"<div style='font-size:0.85rem; margin-top:-10px;'>"
        f"Risk Level: <span style='color:{risk_color};font-weight:600'>{risk_label}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

# ── latest alert ──────────────────────────────────────────────────────────────
with bot_right:
    alerts = st.session_state.alerts
    if alerts:
        latest = alerts[0]
        sev_color = "#f85149" if latest.get("severity") == "High" else "#d29922"
        st.markdown(f"""
        <div class='alert-card'>
          <div class='panel-title' style='display:flex;justify-content:space-between'>
            <span>Latest Alert</span>
            <span style='color:#8b949e;'>‹ ›</span>
          </div>
          <div style='display:flex;gap:10px;align-items:flex-start'>
            <div style='background:#f8514920;border-radius:6px;padding:8px;font-size:1.3rem'>⚠️</div>
            <div>
              <div class='alert-title'>{latest['title']}</div>
              <div class='alert-meta'>
                Time: {latest.get('time','—')} &nbsp;&nbsp; Severity:
                <span style='color:{sev_color};font-weight:600'>{latest.get('severity','—')}</span>
              </div>
            </div>
          </div>
        </div>""", unsafe_allow_html=True)
        if st.button("🔍 View Details", key="view_details_btn",
                     use_container_width=True):
            st.session_state.page = "Alerts"
            st.rerun()
    else:
        st.markdown("""
        <div class='panel-title'>Latest Alert</div>
        <div class='no-alert-card'>✓ No active alerts</div>
        """, unsafe_allow_html=True)

# ── auto-refresh ──────────────────────────────────────────────────────────────
if st.session_state.running:
    time.sleep(0.8)
    st.rerun()
