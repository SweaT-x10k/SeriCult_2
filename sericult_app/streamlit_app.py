"""SeriCult web application."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import predict as P


st.set_page_config(
    page_title="SeriCult",
    page_icon="S",
    layout="wide",
    initial_sidebar_state="expanded",
)

TARGET_LABELS = {
    "cocoon_weight": ("Cocoon weight", "g"),
    "shell_ratio": ("Shell ratio", ""),
    "filament_length": ("Filament length", "m"),
}
FEATURE_LABELS = {
    "temperature": "Temperature",
    "humidity": "Humidity",
    "leaf_quality": "Leaf quality",
    "feeding_frequency": "Feedings / day",
    "larval_density": "Larval density",
    "instar_duration": "Instar duration",
}

CSS = """
<style>
:root {
  --bg: #17060d;
  --panel: #2a0d18;
  --panel-2: #35101f;
  --line: #673147;
  --text: #fff8f4;
  --muted: #c9aeba;
  --accent: #f4c1cc;
  --green: #e89eb0;
  --red: #ff7994;
  --blue: #b94d70;
}
[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(circle at 88% 18%, rgba(205,120,145,.34), transparent 28rem),
    radial-gradient(circle at 72% 88%, rgba(128,37,57,.24), transparent 24rem),
    linear-gradient(90deg, #1a0309 0%, #390914 48%, #9a465d 100%);
  color: var(--text);
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { right: 16px; }
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #4c0013 0%, #2b0914 58%, #14050b 100%);
  border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] > div:first-child { padding: 18px 16px; }
.sidebar-intro {
  margin: -5px 2px 12px;
  color: #c9aeba;
  font-size: 10px;
  line-height: 1.5;
}
.sidebar-section {
  margin: 15px 2px 7px;
  color: #d99aaa;
  font-size: 9px;
  letter-spacing: 1.35px;
  text-transform: uppercase;
}
[data-testid="stSidebar"] [data-testid="stSlider"],
[data-testid="stSidebar"] [data-testid="stSelectSlider"],
[data-testid="stSidebar"] [data-testid="stSelectbox"] {
  margin: 0 0 13px;
  padding: 10px 11px 8px;
  border: 1px solid rgba(255,235,240,.12);
  border-radius: 9px;
  background: linear-gradient(145deg, rgba(255,255,255,.055), rgba(0,0,0,.10));
}
[data-testid="stSidebar"] [data-testid="stSlider"] label,
[data-testid="stSidebar"] [data-testid="stSelectSlider"] label,
[data-testid="stSidebar"] [data-testid="stSelectbox"] label {
  font-size: 12px;
  font-weight: 600;
  color: #fff4f3;
  margin-bottom: 4px;
}
[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stSliderThumb"],
[data-testid="stSidebar"] [data-testid="stSelectSlider"] [data-testid="stSliderThumb"] {
  background: #ff8296;
  border: 2px solid #fff4f3;
  box-shadow: 0 0 0 4px rgba(255,130,150,.16);
}
[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stSliderTrack"],
[data-testid="stSidebar"] [data-testid="stSelectSlider"] [data-testid="stSliderTrack"] {
  background: rgba(255,235,240,.20);
}
[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stSliderTrack"] > div,
[data-testid="stSidebar"] [data-testid="stSelectSlider"] [data-testid="stSliderTrack"] > div {
  background: linear-gradient(90deg, #802539, #ff8296);
}
[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stTickBar"],
[data-testid="stSidebar"] [data-testid="stSelectSlider"] [data-testid="stTickBar"] {
  display: none;
}
.sidebar-nav {
  display: flex; flex-direction: column; gap: 2px; margin-top: 8px;
}
.sidebar-nav .active {
  border-left: 2px solid #ff4d67;
  background: rgba(255,255,255,.055);
  color: #fff !important;
}
.sidebar-nav .nav-item {
  display: flex; align-items: center; gap: 10px;
  height: 38px; padding: 0 12px; border-left: 2px solid transparent;
  border-radius: 4px; color: #dfe5ef; font-size: 13px;
}
.sidebar-nav .nav-dot {
  width: 8px; height: 8px; border-radius: 50%;
  background: #802539; box-shadow: 0 0 12px rgba(128,37,57,.8);
}
[data-testid="stSidebar"] [role="radiogroup"] label {
  position: relative;
  border: 1px solid transparent;
  border-radius: 7px;
  min-height: 34px;
  padding: 6px 10px 6px 28px;
  transition: background .16s ease, border-color .16s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {
  background: rgba(255,255,255,.06);
  border-color: rgba(255,235,240,.12);
}
[data-testid="stSidebar"] [role="radiogroup"] label p {
  margin: 0;
  font-size: 12px;
}
[data-testid="stSidebar"] [role="radiogroup"] input {
  position: absolute;
  width: 1px;
  height: 1px;
  opacity: 0;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:focus-visible) {
  outline: 2px solid #e89eb0;
  outline-offset: 1px;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  border-color: rgba(232,158,176,.25);
  border-left: 2px solid #e89eb0;
  background: linear-gradient(90deg, rgba(128,37,57,.52), rgba(255,255,255,.04));
  color: #fff;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p::before {
  content: "";
  position: absolute;
  left: 11px;
  top: 50%;
  transform: translateY(-50%);
  display: inline-block;
  width: 6px; height: 6px; border-radius: 1px;
  background: #e89eb0;
  box-shadow: 0 0 9px rgba(232,158,176,.65);
}
.block-container {
  max-width: 1500px;
  padding: 1.2rem 2rem 3rem 2rem;
}
h1, h2, h3, p, span, label, [data-testid="stMetricLabel"] { color: var(--text); }
.brand {
  display: flex; align-items: center; gap: 10px;
  font-size: 20px; font-weight: 800; letter-spacing: -.4px;
  padding: 4px 4px 18px;
}
.brand-mark {
  width: 34px; height: 34px; border: 1px solid #44506a;
  border-radius: 10px; display: grid; place-items: center;
  color: var(--accent); background: linear-gradient(145deg,#1b2130,#10131a);
  font-family: Georgia, serif;
}
.topbar {
  display: flex; justify-content: space-between; align-items: center;
  height: 48px; margin-bottom: 14px;
}
.crumbs { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: 1.6px; }
.crumbs strong { color: var(--text); }
.status-pill {
  border: 1px solid var(--line); border-radius: 999px; padding: 7px 10px;
  color: var(--green); background: #10151a; font-size: 11px;
  text-transform: uppercase; letter-spacing: 1px;
}
.panel {
  background: rgba(17,20,28,.92);
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 18px;
  box-shadow: 0 16px 38px rgba(0,0,0,.12);
}
.hero-panel {
  position: relative;
  overflow: hidden;
  min-height: 170px;
  margin-bottom: 14px;
  border: 1px solid rgba(128,37,57,.62);
  border-radius: 14px;
  background:
    radial-gradient(ellipse at 82% 70%, rgba(244,193,204,.20), transparent 32%),
    radial-gradient(ellipse at 62% 118%, rgba(127,23,52,.34), transparent 42%),
    linear-gradient(135deg, #4c0013 0%, #280912 55%, #17060d 100%);
}
.liquid-hero {
  width: 100%;
  height: 480px;
  border: 1px solid rgba(255,183,198,.42);
  border-radius: 16px;
  overflow: hidden;
  background: #270710;
  margin-bottom: 14px;
}
.hero-panel:after {
  content: "";
  position: absolute;
  right: -80px; bottom: -230px;
  width: 520px; height: 520px;
  border-radius: 50%;
  background: radial-gradient(circle, rgba(128,37,57,.30), transparent 58%);
  pointer-events: none;
}
.hero-panel-inner {
  position: relative;
  z-index: 1;
  min-height: 170px;
  display: flex;
  flex-direction: column;
  justify-content: center;
  padding: 24px 28px;
}
.hero-kicker {
  color: #aeb7c8;
  font-size: 9px;
  letter-spacing: 1.8px;
  text-transform: uppercase;
  margin-bottom: 10px;
}
.hero-title {
  max-width: 650px;
  font-size: clamp(34px, 4vw, 58px);
  line-height: .98;
  letter-spacing: -2.8px;
  font-weight: 630;
}
.hero-copy {
  max-width: 620px;
  color: #a8afbd;
  font-size: 12px;
  margin-top: 12px;
}
.batch-title {
  text-wrap: balance;
  font-size: clamp(22px, 2.2vw, 34px);
  text-shadow: 0 8px 24px rgba(26,3,9,.18);
}
.glass-card {
  border: 1px solid rgba(128,37,57,.62);
  background: linear-gradient(145deg, rgba(128,37,57,.56), rgba(76,0,19,.78));
  box-shadow: 0 18px 45px rgba(76,0,19,.34);
  backdrop-filter: blur(14px);
}
.right-title { font-size: 18px; font-weight: 760; margin-bottom: 3px; }
.action-row { display: flex; gap: 8px; margin-top: 12px; }
.action-primary, .action-secondary {
  flex: 1; border-radius: 7px; padding: 9px 10px;
  text-align: center; font-size: 11px;
}
.action-primary { background: #f3f6fb; color: #11131a; }
.action-secondary { border: 1px solid #313746; color: #cfd5e1; }
.eyebrow {
  color: var(--muted); font-size: 10px; text-transform: uppercase;
  letter-spacing: 1.8px; margin-bottom: 7px;
}
.batch-title { font-size: 28px; line-height: 1.15; font-weight: 760; letter-spacing: -.8px; }
.subtle { color: var(--muted); font-size: 12px; }
.grade {
  display: inline-flex; align-items: center; gap: 7px;
  border: 1px solid #315342; color: var(--green); background: #101a16;
  border-radius: 999px; padding: 7px 10px; font-size: 11px;
  text-transform: uppercase; letter-spacing: 1px;
}
.grade.average { border-color: #5a4b31; color: #e4c17d; background: #1a1710; }
.grade.poor { border-color: #65404a; color: var(--red); background: #1b1115; }
.metric-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 16px; }
.metric-card {
  border: 1px solid #802539; border-radius: 10px; padding: 14px;
  background: linear-gradient(145deg, #7f1734, #4c0013);
}
.metric-card .label { color: var(--muted); font-size: 10px; text-transform: uppercase; letter-spacing: 1.2px; }
.metric-card .value { font-size: 24px; font-weight: 760; margin: 6px 0 3px; }
.metric-card .range { color: var(--muted); font-size: 10px; }
.data-row {
  display: grid; grid-template-columns: 56px 1fr 80px;
  align-items: center; border-bottom: 1px solid #1d222d; padding: 9px 2px;
  color: #cdd3df; font-size: 12px;
}
.data-row:last-child { border-bottom: 0; }
.data-row .num { color: var(--muted); font-family: monospace; }
.data-row .tag { justify-self: end; color: var(--green); font-size: 10px; }
div[data-testid="stMetric"] {
  background: var(--panel-2); border: 1px solid var(--line);
  border-radius: 10px; padding: 14px;
}
[data-testid="stMetricValue"] { font-size: 24px; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] { background: transparent; border: 0; color: var(--muted); }
.stTabs [aria-selected="true"] { color: var(--text); }
.stSlider [data-baseweb="slider"] > div > div { background: #31384a; }
.stButton button, .stDownloadButton button {
  border-radius: 8px; border: 1px solid #303746; background: #171b24; color: var(--text);
}
.stTextInput input, .stSelectbox div[data-baseweb="select"] > div {
  background: #151922; border-color: #303746; color: var(--text);
}
[data-testid="stDataFrame"],
[data-testid="stFileUploader"] section {
  border: 1px solid rgba(255,235,240,.15);
  border-radius: 10px;
  overflow: hidden;
}
@media (max-width: 900px) {
  .block-container { padding: 1rem; }
  .metric-grid { grid-template-columns: 1fr; }
}
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource
def load_model():
    try:
        P.load_bundle()
        return True
    except FileNotFoundError:
        import train
        if train.DATA_PATH.exists():
            train.train(verbose=False)
            P.load_bundle()
            return True
        return False


model_ready = load_model()
if not model_ready:
    st.error("Model files are unavailable. Run the notebook or `python sericult_app/train.py`.")
    st.stop()


with st.sidebar:
    st.markdown('<div class="brand"><div class="brand-mark">S</div><div>SeriCult</div></div>',
                unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">Batch setup</div>'
                '<div class="sidebar-intro">Tune the rearing profile to refresh your forecast.</div>',
                unsafe_allow_html=True)
    conditions = {}
    st.markdown('<div class="sidebar-section">Environment</div>', unsafe_allow_html=True)
    conditions["temperature"] = st.slider("Temperature (C)", 12.0, 40.0, 25.0, 0.5)
    conditions["humidity"] = st.slider("Humidity (%)", 43.0, 99.0, 68.0, 1.0)
    st.markdown('<div class="sidebar-section">Growth and feeding</div>', unsafe_allow_html=True)
    conditions["leaf_quality"] = st.slider("Leaf quality", 1.0, 10.0, 7.0, 0.5)
    conditions["feeding_frequency"] = st.select_slider("Feedings / day", [2, 3, 4, 5], value=4)
    conditions["larval_density"] = st.slider("Larval density", 1.0, 10.0, 4.0, 0.5)
    conditions["instar_duration"] = st.slider("Instar duration (days)", 3.0, 7.0, 5.0, 0.5)
    st.markdown('<div class="sidebar-section">Breed profile</div>', unsafe_allow_html=True)
    conditions["breed"] = st.selectbox("Breed", P.BREEDS, index=2)
    st.divider()
    st.markdown('<div class="sidebar-section">Workspace</div>', unsafe_allow_html=True)
    page = st.radio(
        "Workspace",
        ["Batch overview", "What-if", "Batch CSV", "Model results", "About"],
        label_visibility="collapsed",
    )

st.markdown(
    '<div class="topbar"><div class="crumbs">Sericulture / <strong>Prediction workspace</strong></div>'
    '<div class="status-pill">Model online</div></div>',
    unsafe_allow_html=True,
)


def range_text(target, pred, ranges):
    if not ranges:
        return "Likely range unavailable"
    lo, hi = ranges[target]
    if target == "shell_ratio":
        return f"{lo:.3f} - {hi:.3f}"
    if target == "filament_length":
        return f"{lo:.0f} - {hi:.0f} m"
    return f"{lo:.2f} - {hi:.2f} g"


@st.cache_data(show_spinner=False)
def load_simulated_batch_outputs():
    data_path = Path(__file__).resolve().parent.parent / "data" / "cocoon_dataset.csv"
    if not data_path.is_file():
        raise FileNotFoundError(f"Simulated batch dataset not found at {data_path}")
    data = pd.read_csv(data_path)
    if len(data) < 2500:
        raise ValueError(f"Expected at least 2,500 simulated batches, found {len(data)}")
    missing = [target for target in TARGET_LABELS if target not in data.columns]
    if missing:
        raise ValueError(f"Simulated batch dataset is missing targets: {', '.join(missing)}")
    return data.loc[:2499, list(TARGET_LABELS)].astype(float).to_dict(orient="list")


def batch_tray_html(batch_outputs, feature, current_value, target, prediction):
    values = batch_outputs[target]
    low, high = min(values), max(values)
    palette = [(76, 0, 19), (128, 37, 57), (185, 77, 112), (232, 158, 176), (255, 238, 242)]

    def batch_color(value):
        position = 0 if high == low else (value - low) / (high - low) * (len(palette) - 1)
        lower = min(int(position), len(palette) - 2)
        blend = position - lower
        rgb = tuple(round(palette[lower][i] * (1 - blend) + palette[lower + 1][i] * blend)
                    for i in range(3))
        return "#%02x%02x%02x" % rgb

    batch_colors = json.dumps([batch_color(value) for value in values])
    target_label, unit = TARGET_LABELS[target]
    unit_text = f" {unit}" if unit else ""
    feature_value = f"{float(current_value):g}"
    template = """
    <style>
      * { box-sizing:border-box; }
      html,body { margin:0; width:100%; height:100%; overflow:hidden; background:#17060d;
        color:#fff8f4; font-family:Inter,system-ui,-apple-system,'Segoe UI',sans-serif; }
      .stage { position:relative; height:100%; min-height:340px; overflow:hidden; isolation:isolate;
        border:1px solid rgba(255,183,198,.34); border-radius:17px;
        background:radial-gradient(ellipse at 51% 47%,rgba(185,77,112,.25),transparent 46%),
          radial-gradient(ellipse at 88% 20%,rgba(232,158,176,.12),transparent 36%),
          linear-gradient(130deg,#21040d 0%,#3b0c1b 57%,#681e35 100%);
        box-shadow:0 20px 55px rgba(14,0,6,.22); }
      .stage:before { content:""; position:absolute; inset:0; z-index:-1; opacity:.2;
        background-image:radial-gradient(rgba(255,225,232,.28) .6px,transparent .6px);
        background-size:18px 18px; mask-image:linear-gradient(90deg,transparent,#000 35%,#000); }
      .stage-head { position:absolute; top:17px; left:19px; z-index:3; color:#e7b5c2; pointer-events:none;
        font-size:8px; letter-spacing:1.55px; text-transform:uppercase; }
      .glass { position:absolute; z-index:3; border:1px solid rgba(255,225,232,.18);
        border-radius:10px; background:rgba(35,8,18,.61); backdrop-filter:blur(12px);
        box-shadow:0 10px 24px rgba(12,0,5,.2); pointer-events:none; }
      .batch-count { left:17px; top:43px; width:144px; padding:11px 13px; }
      .batch-count span,.reading span { display:block; color:#c49ba8; font-size:7px;
        letter-spacing:1.1px; text-transform:uppercase; }
      .batch-count strong { display:block; margin:4px 0 1px; color:#fff3f5;
        font-size:24px; font-weight:650; letter-spacing:-1px; }
      .batch-count small,.reading small { color:#b796a0; font-size:8px; }
      .reading { top:43px; right:17px; min-width:150px; padding:11px 13px; text-align:right; }
      .reading strong { display:block; margin:5px 0 2px; color:#fff3f5;
        font-size:20px; font-weight:650; }
      .scene-canvas { position:absolute; inset:0; z-index:1; display:block; width:100%; height:100%;
        cursor:grab; touch-action:none; }
      .scene-canvas.dragging { cursor:grabbing; }
      .scene-canvas:focus-visible { outline:2px solid #e89eb0; outline-offset:-4px; }
      .orbit-controls { position:absolute; top:11px; right:17px; z-index:4; display:flex;
        align-items:center; gap:9px; color:#c49ba8; font-size:7px; letter-spacing:.6px;
        pointer-events:none; }
      .orbit-controls button { pointer-events:auto; border:1px solid rgba(255,225,232,.22);
        border-radius:20px; padding:5px 9px; background:rgba(35,8,18,.72);
        color:#f5dce2; font:inherit; font-size:7px; cursor:pointer; }
      .orbit-controls button:hover { border-color:#e89eb0; color:#fff; }
      .orbit-controls button:focus-visible { outline:2px solid #e89eb0; outline-offset:2px; }
      .silkworm-tag { left:17px; bottom:15px; padding:8px 11px; }
      .silkworm-tag b { display:block; color:#fff2f4; font-size:10px; font-weight:600; }
      .silkworm-tag span { color:#c49ba8; font-size:7px; letter-spacing:.9px; text-transform:uppercase; }
      .legend { position:absolute; right:17px; bottom:18px; z-index:3; display:flex;
        align-items:center; gap:6px; color:#c49ba8; font-size:7px; letter-spacing:.6px;
        pointer-events:none; }
      .legend i { width:7px; height:7px; border-radius:50%; background:#4c0013; }
      .legend i:nth-of-type(2) { background:#802539; }
      .legend i:nth-of-type(3) { background:#b94d70; }
      .legend i:nth-of-type(4) { background:#e89eb0; }
      .legend i:nth-of-type(5) { background:#ffeeF2; }
      @media(max-width:620px) {
        .stage-head { top:13px; left:13px; }
        .batch-count { top:37px; left:12px; width:112px; padding:8px 9px; }
        .batch-count strong { font-size:19px; }
        .reading { top:37px; right:12px; min-width:120px; padding:8px 9px; }
        .reading strong { font-size:16px; }
        .silkworm-tag { left:12px; bottom:12px; }
        .legend { right:12px; bottom:14px; }
        .orbit-controls { top:11px; right:12px; }
        .orbit-controls span { display:none; }
      }
    </style>
    <div class="stage">
      <div class="stage-head">SeriCult / Scenario lab</div>
      <div class="glass batch-count"><span>Training population</span><strong>2,500</strong>
        <small>simulated batch samples</small></div>
      <div class="glass reading"><span>__TARGET_LABEL__</span><strong>__PREDICTION__</strong>
        <small>__FEATURE_LABEL__ · __FEATURE_VALUE__</small></div>
      <canvas class="scene-canvas" tabindex="0"
        aria-label="3D silkworm tray. Drag to rotate, Shift and drag to roll, scroll to zoom, or use the arrow keys."></canvas>
      <div class="orbit-controls"><span>DRAG TO ORBIT · SHIFT+DRAG TO ROLL · SCROLL TO ZOOM</span>
        <button type="button" id="reset-view">Reset view</button></div>
      <div class="glass silkworm-tag"><b>Silkworm</b><span>Bombyx mori</span></div>
      <div class="legend"><span>LOW</span><i></i><i></i><i></i><i></i><i></i><span>HIGH</span></div>
    </div>
    <script>
      const canvas=document.querySelector('.scene-canvas'),ctx=canvas.getContext('2d');
      const colors=__BATCH_COLORS__,resetButton=document.getElementById('reset-view');
      const widthHalf=320,depthHalf=190,thickness=38,cellsPerSide=50;
      const orbitSensitivity=.0035,zoomSensitivity=.00045;
      const state={yaw:-.35,pitch:.72,roll:0,zoom:1,drag:null};
      let width=0,height=0,ratio=1;
      function rotate(point){
        const cp=Math.cos(state.pitch),sp=Math.sin(state.pitch);
        const cy=Math.cos(state.yaw),sy=Math.sin(state.yaw);
        const cr=Math.cos(state.roll),sr=Math.sin(state.roll);
        const y=point.y*cp-point.z*sp,z=point.y*sp+point.z*cp;
        const x2=point.x*cy+z*sy,z2=-point.x*sy+z*cy;
        return {x:x2*cr-y*sr,y:x2*sr+y*cr,z:z2};
      }
      function project(point){
        const p=rotate(point),scale=1180*state.zoom/(1700-p.z);
        return {x:width/2+p.x*scale,y:height*.57-p.y*scale,z:p.z,scale};
      }
      function drawPolygon(points,fill,stroke,lineWidth=1){
        const projected=points.map(project);
        ctx.beginPath();ctx.moveTo(projected[0].x,projected[0].y);
        for(let i=1;i<projected.length;i++)ctx.lineTo(projected[i].x,projected[i].y);
        ctx.closePath();
        if(fill){ctx.fillStyle=fill;ctx.fill();}
        if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=lineWidth;ctx.stroke();}
        return projected.reduce((sum,p)=>sum+p.z,0)/projected.length;
      }
      function trayCorners(y){
        return [
          {x:-widthHalf,y,z:-depthHalf},{x:widthHalf,y,z:-depthHalf},
          {x:widthHalf,y,z:depthHalf},{x:-widthHalf,y,z:depthHalf}
        ];
      }
      function drawTray(){
        const top=trayCorners(0),bottom=trayCorners(-thickness);
        const faces=top.map((point,index)=>{
          const next=(index+1)%top.length;
          const face=[point,top[next],bottom[next],bottom[index]];
          const normal=rotate([
            {x:0,y:0,z:-1},{x:1,y:0,z:0},{x:0,y:0,z:1},{x:-1,y:0,z:0}
          ][index]);
          return {face,depth:face.reduce((sum,p)=>sum+project(p).z,0)/4,light:Math.max(0,normal.z)};
        }).sort((a,b)=>a.depth-b.depth);
        for(const face of faces){
          const light=face.light;
          const red=Math.round(38+light*54),green=Math.round(8+light*17),blue=Math.round(19+light*31);
          drawPolygon(face.face,'rgb('+red+','+green+','+blue+')','rgba(232,158,176,.38)',1.2);
        }
        const topNormal=rotate({x:0,y:1,z:0}).z;
        if(topNormal>.015){
          drawPolygon(top,'#32101d','rgba(244,193,204,.76)',2);
          const inset=trayCorners(1.5).map(p=>({
            x:p.x*0.955,y:p.y,z:p.z*0.94
          }));
          ctx.beginPath();
          inset.map(project).forEach((p,i)=>i?ctx.lineTo(p.x,p.y):ctx.moveTo(p.x,p.y));
          ctx.closePath();ctx.strokeStyle='rgba(232,158,176,.25)';ctx.lineWidth=1;ctx.stroke();
          drawBatchCells();
          drawPolygon(top,null,'rgba(244,193,204,.82)',2.2);
          drawSilkworm();
        }else{
          drawPolygon(bottom,'#250711','rgba(185,77,112,.7)',2);
          drawPolygon(bottom,null,'rgba(232,158,176,.55)',2);
        }
      }
      function drawBatchCells(){
        const cellWidth=widthHalf*2/cellsPerSide,cellDepth=depthHalf*2/cellsPerSide;
        ctx.lineWidth=.45;ctx.strokeStyle='rgba(255,230,236,.16)';
        for(let row=0;row<cellsPerSide;row++)for(let col=0;col<cellsPerSide;col++){
          const x=-widthHalf+(col+.5)*cellWidth,z=-depthHalf+(row+.5)*cellDepth;
          const corners=[
            {x:x-cellWidth*.4,y:2,z:z-cellDepth*.38},
            {x:x+cellWidth*.4,y:2,z:z-cellDepth*.38},
            {x:x+cellWidth*.4,y:2,z:z+cellDepth*.38},
            {x:x-cellWidth*.4,y:2,z:z+cellDepth*.38}
          ].map(project);
          ctx.beginPath();ctx.moveTo(corners[0].x,corners[0].y);
          for(let i=1;i<corners.length;i++)ctx.lineTo(corners[i].x,corners[i].y);
          ctx.closePath();ctx.fillStyle=colors[row*cellsPerSide+col];ctx.fill();
          ctx.stroke();
        }
      }
      function drawSilkworm(){
        const segments=Array.from({length:11},(_,i)=>{
          const t=i/10;
          return {x:-185+t*370,y:17+Math.sin(t*Math.PI)*22,
            z:Math.sin(t*Math.PI*2)*23};
        });
        const projected=segments.map(project);
        const ordered=segments.map((point,index)=>({point,index,depth:projected[index].z}))
          .sort((a,b)=>a.depth-b.depth);
        for(const item of ordered){
          const i=item.index,p=projected[i];
          const before=projected[Math.max(0,i-1)],after=projected[Math.min(10,i+1)];
          const angle=Math.atan2(after.y-before.y,after.x-before.x);
          const radius=(i===10?13:14)*p.scale;
          const shine=ctx.createRadialGradient(p.x-radius*.4,p.y-radius*.5,1,p.x,p.y,radius*1.6);
          shine.addColorStop(0,'#fff0e4');shine.addColorStop(.58,'#ecd0c5');shine.addColorStop(1,'#a85e72');
          ctx.beginPath();ctx.ellipse(p.x,p.y,radius,radius*1.18,angle,0,Math.PI*2);
          ctx.fillStyle=shine;ctx.fill();ctx.strokeStyle='#814357';ctx.lineWidth=1.1;ctx.stroke();
          if(i>1&&i<9){
            const leg=project({x:item.point.x,y:item.point.y-15,z:item.point.z});
            ctx.beginPath();ctx.moveTo(p.x,p.y+radius*.55);ctx.lineTo(leg.x,leg.y);
            ctx.strokeStyle='#a86778';ctx.lineWidth=1.7;ctx.stroke();
          }
        }
        const head=project({x:segments[10].x+15,y:segments[10].y+2,z:segments[10].z});
        ctx.beginPath();ctx.arc(head.x,head.y,11*head.scale,0,Math.PI*2);
        ctx.fillStyle='#f4ddd0';ctx.fill();ctx.strokeStyle='#9b596d';ctx.lineWidth=1.2;ctx.stroke();
        ctx.beginPath();ctx.arc(head.x+4*head.scale,head.y-2*head.scale,1.5*head.scale,0,Math.PI*2);
        ctx.fillStyle='#35101f';ctx.fill();
        ctx.beginPath();ctx.moveTo(head.x+2*head.scale,head.y-9*head.scale);
        ctx.quadraticCurveTo(head.x+6*head.scale,head.y-19*head.scale,head.x+11*head.scale,head.y-17*head.scale);
        ctx.moveTo(head.x-3*head.scale,head.y-9*head.scale);
        ctx.quadraticCurveTo(head.x-4*head.scale,head.y-18*head.scale,head.x+1*head.scale,head.y-21*head.scale);
        ctx.strokeStyle='#e4b7c1';ctx.lineWidth=1.2;ctx.stroke();
      }
      function draw(){
        ctx.clearRect(0,0,width,height);
        ctx.save();ctx.filter='blur(12px)';ctx.fillStyle='rgba(5,0,4,.48)';
        ctx.beginPath();ctx.ellipse(width/2,height*.78,width*.34,height*.055,0,0,Math.PI*2);
        ctx.fill();ctx.restore();ctx.filter='none';
        drawTray();
      }
      function resize(){
        const bounds=canvas.getBoundingClientRect();
        ratio=Math.min(devicePixelRatio||1,2);width=bounds.width;height=bounds.height;
        canvas.width=Math.round(width*ratio);canvas.height=Math.round(height*ratio);
        ctx.setTransform(ratio,0,0,ratio,0,0);draw();
      }
      function resetView(){
        state.yaw=-.35;state.pitch=.72;state.roll=0;state.zoom=1;draw();
      }
      canvas.addEventListener('pointerdown',event=>{
        if(event.button!==0)return;
        state.drag={x:event.clientX,y:event.clientY};
        canvas.focus({preventScroll:true});
        canvas.classList.add('dragging');canvas.setPointerCapture(event.pointerId);event.preventDefault();
      });
      canvas.addEventListener('pointermove',event=>{
        if(!state.drag)return;
        const dx=event.clientX-state.drag.x,dy=event.clientY-state.drag.y;
        if(event.shiftKey)state.roll=(state.roll+dx*orbitSensitivity)%(Math.PI*2);
        else{
          state.yaw=(state.yaw+dx*orbitSensitivity)%(Math.PI*2);
          state.pitch=(state.pitch+dy*orbitSensitivity)%(Math.PI*2);
        }
        state.drag={x:event.clientX,y:event.clientY};draw();
      });
      function endDrag(){state.drag=null;canvas.classList.remove('dragging');}
      canvas.addEventListener('pointerup',endDrag);
      canvas.addEventListener('pointercancel',endDrag);
      canvas.addEventListener('lostpointercapture',endDrag);
      canvas.addEventListener('wheel',event=>{
        const deltaScale=event.deltaMode===1?16:event.deltaMode===2?height:1;
        event.preventDefault();
        state.zoom=Math.max(.65,Math.min(1.7,state.zoom*Math.exp(-event.deltaY*deltaScale*zoomSensitivity)));
        draw();
      },{passive:false});
      canvas.addEventListener('keydown',event=>{
        const step=.05;
        if(event.key==='ArrowLeft')state.yaw-=step;
        else if(event.key==='ArrowRight')state.yaw+=step;
        else if(event.key==='ArrowUp')state.pitch-=step;
        else if(event.key==='ArrowDown')state.pitch+=step;
        else if(event.key==='+'||event.key==='=')state.zoom=Math.min(1.7,state.zoom+.08);
        else if(event.key==='-')state.zoom=Math.max(.65,state.zoom-.08);
        else if(event.key==='Home')resetView();
        else return;
        event.preventDefault();draw();
      });
      resetButton.addEventListener('click',resetView);
      new ResizeObserver(resize).observe(canvas);
      resize();
    </script>
    """
    return (
        template.replace("__BATCH_COLORS__", batch_colors)
        .replace("__TARGET_LABEL__", target_label)
        .replace("__PREDICTION__", f"{prediction:.2f}{unit_text}")
        .replace("__FEATURE_LABEL__", FEATURE_LABELS[feature])
        .replace("__FEATURE_VALUE__", feature_value)
    )


def gas_banner_html(conditions, pred, grade):
    forecast_rows = "".join(
        f"<tr><td>{label}</td><td>{value}</td><td><span class='healthy'>IN RANGE</span></td></tr>"
        for label, value in (
            ("Temperature", f"{conditions['temperature']:.1f} C"),
            ("Humidity", f"{conditions['humidity']:.0f}%"),
            ("Leaf quality", f"{conditions['leaf_quality']:.1f} / 10"),
            ("Larval density", f"{conditions['larval_density']:.1f} / 10"),
        )
    )
    condition_rows = "".join(
        f"<tr><td>{label}</td><td>{value}</td></tr>"
        for label, value in (
            ("Temperature", f"{conditions['temperature']:.1f} C"),
            ("Humidity", f"{conditions['humidity']:.0f}%"),
            ("Leaf quality", f"{conditions['leaf_quality']:.1f} / 10"),
            ("Feedings / day", f"{conditions['feeding_frequency']}"),
            ("Larval density", f"{conditions['larval_density']:.1f} / 10"),
            ("Instar duration", f"{conditions['instar_duration']:.1f} days"),
            ("Breed", conditions["breed"].title()),
        )
    )
    summary = (
        f"<div class='forecast-number'>{pred['cocoon_weight']:.2f}<small> g</small></div>"
        f"<div class='forecast-grade'>{grade.upper()} BATCH</div>"
    )
    overview = (
        f"<div class='overview-grid'>"
        f"<div class='overview-card'><span>COCOON WEIGHT</span><strong>{pred['cocoon_weight']:.2f} g</strong></div>"
        f"<div class='overview-card'><span>SHELL RATIO</span><strong>{pred['shell_ratio']:.3f}</strong></div>"
        f"<div class='overview-card'><span>FILAMENT</span><strong>{pred['filament_length']:.0f} m</strong></div>"
        f"</div><div class='insight-note'>Current forecast: <b>{grade}</b>. Adjust rearing conditions in the left panel to update these predictions.</div>"
    )
    template = """
    <style>
      * { box-sizing:border-box; }
      html,body { width:100%; height:100%; margin:0; overflow:hidden; background:#17060d;
        color:#fff8f4; font-family:Inter,system-ui,-apple-system,'Segoe UI',sans-serif; }
      .hero { position:relative; height:100%; padding:28px 30px 22px; overflow:hidden;
        border:1px solid rgba(255,183,198,.34); border-radius:15px;
        background:linear-gradient(115deg,#22050e 0%,#4c0013 56%,#802539 100%); }
      canvas { position:absolute; inset:0; z-index:2; width:100%; height:100%;
        opacity:.64; pointer-events:none; mix-blend-mode:screen; }
      .veil { position:absolute; inset:0; pointer-events:none;
        z-index:0; background:linear-gradient(90deg,rgba(18,2,8,.58),rgba(43,5,17,.30) 56%,rgba(128,37,57,.06)); }
      .content { position:relative; z-index:1; height:100%; display:flex; flex-direction:column; gap:20px; }
      .intro { display:grid; grid-template-columns:1.6fr .7fr; align-items:end; gap:28px; }
      .kicker { margin-bottom:9px; color:#e4aaba; font-size:9px; letter-spacing:2px; text-transform:uppercase; }
      h1 { margin:0; max-width:650px; color:#fff8f4; font-size:clamp(31px,4vw,48px);
        line-height:1.02; letter-spacing:-1.9px; font-weight:580; }
      .description { max-width:290px; color:#e2c4cd; font-size:12px; line-height:1.6; padding-bottom:3px; }
      .console { flex:1; min-height:0; display:grid; grid-template-columns:150px 1fr;
        border:1px solid rgba(255,230,236,.22); border-radius:11px; overflow:hidden;
        background:rgba(15,9,13,.56); box-shadow:0 14px 40px rgba(14,0,6,.28);
        backdrop-filter:blur(12px); }
      .rail { border-right:1px solid rgba(255,255,255,.10); padding:15px 11px; background:rgba(0,0,0,.17); }
      .window { display:flex; gap:5px; padding:2px 4px 19px; }
      .window i { width:6px; height:6px; border-radius:50%; background:#865364; }
      .rail-title { color:#f8e5e9; font-size:10px; font-weight:650; padding:0 6px 12px; }
      .rail-item { display:block; width:100%; color:#aa8994; font:inherit; font-size:9px;
        text-align:left; padding:8px 7px; border:0; border-radius:4px; background:transparent; cursor:pointer; }
      .rail-item:hover { color:#fff1f4; background:rgba(255,255,255,.07); }
      .rail-item:focus-visible { outline:2px solid #e89eb0; outline-offset:1px; }
      .rail-item.active { color:#fff1f4; background:rgba(185,77,112,.25); border-left:2px solid #e89eb0; }
      .console-main { padding:16px 19px 14px; min-width:0; display:flex; flex-direction:column; }
      .console-head { display:flex; justify-content:space-between; align-items:center; margin-bottom:12px; }
      .console-title { font-size:18px; font-weight:620; letter-spacing:-.3px; }
      .live { color:#edafbe; font-size:8px; letter-spacing:1.1px; border:1px solid rgba(232,158,176,.38);
        border-radius:20px; padding:6px 9px; white-space:nowrap; }
      .grid { width:100%; border-collapse:collapse; font-size:10px; }
      .grid th { color:#a98792; font-size:8px; font-weight:550; letter-spacing:1px; text-align:left;
        padding:8px 9px; border-bottom:1px solid rgba(255,255,255,.15); }
      .grid td { color:#f0dce1; padding:8px 9px; border-bottom:1px solid rgba(255,255,255,.075); }
      .grid tr:last-child td { border-bottom:0; }
      .healthy { color:#f0b5c3; font-size:8px; letter-spacing:.6px; }
      .console-foot { display:flex; justify-content:space-between; align-items:center; gap:12px;
        margin-top:auto; padding-top:12px; }
      .foot-note { color:#b79aa3; font-size:9px; }
      .forecast { display:flex; align-items:center; gap:9px; border:1px solid rgba(232,158,176,.29);
        background:rgba(128,37,57,.36); border-radius:7px; padding:7px 10px; }
      .forecast-number { color:#fff4f5; font-size:17px; font-weight:680; }
      .forecast-number small { color:#d5aebb; font-size:9px; font-weight:500; }
      .forecast-grade { border-left:1px solid rgba(255,255,255,.18); padding-left:9px;
        color:#f1bac8; font-size:8px; letter-spacing:.8px; }
      .view { display:none; flex:1; min-height:0; }
      .view.active { display:flex; flex-direction:column; }
      .overview-grid { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:10px; margin-top:10px; }
      .overview-card { border:1px solid rgba(255,255,255,.13); border-radius:7px;
        padding:14px 12px; background:rgba(128,37,57,.16); }
      .overview-card span { display:block; color:#b796a0; font-size:8px; letter-spacing:.8px; margin-bottom:9px; }
      .overview-card strong { color:#fff1f4; font-size:17px; }
      .insight-note { margin-top:auto; padding:12px; border-left:2px solid #e89eb0;
        color:#c7aab3; background:rgba(128,37,57,.15); font-size:10px; line-height:1.55; }
      .insight-note b { color:#fff1f4; }
      .model-copy { max-width:650px; color:#d5bcc4; font-size:11px; line-height:1.7; padding-top:12px; }
      .model-stats { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:10px; margin-top:13px; }
      .model-stats div { padding:12px; border:1px solid rgba(255,255,255,.12); border-radius:7px; }
      .model-stats strong { display:block; color:#fff1f4; font-size:16px; }
      .model-stats span { color:#b796a0; font-size:8px; letter-spacing:.8px; }
      @media(max-width:700px) {
        .hero { padding:20px 16px 16px; }
        .content { gap:14px; }
        .intro { grid-template-columns:1fr; gap:7px; }
        h1 { max-width:100%; font-size:27px; letter-spacing:-1px; overflow-wrap:anywhere; }
        .description { max-width:500px; font-size:10px; }
        .console { grid-template-columns:86px 1fr; }
        .rail { padding:12px 6px; }
        .console-main { min-width:0; padding:12px 9px; }
        .grid { font-size:8px; }
        .grid th,.grid td { padding:7px 4px; }
        .console-title { font-size:14px; }
        .console-foot { align-items:flex-start; flex-direction:column; gap:7px; }
        .forecast { align-self:flex-end; }
      }
    </style>
    <div class="hero">
      <canvas id="gas"></canvas><div class="veil"></div>
      <div class="content">
        <div class="intro">
          <div><div class="kicker">Sericulture / batch intelligence</div>
            <h1>A clearer view of every batch.</h1></div>
          <div class="description">Plan rearing conditions, preview cocoon quality, and see the details that shape each forecast.</div>
        </div>
        <div class="console">
          <aside class="rail">
            <div class="window"><i></i><i></i><i></i></div>
            <div class="rail-title">SeriCult</div>
            <button class="rail-item" type="button" data-view="overview" aria-pressed="false">Overview</button>
            <button class="rail-item active" type="button" data-view="forecast" aria-pressed="true">Batch forecast</button>
            <button class="rail-item" type="button" data-view="conditions" aria-pressed="false">Conditions</button>
            <button class="rail-item" type="button" data-view="insight" aria-pressed="false">Model insight</button>
          </aside>
          <div class="console-main">
            <div class="console-head"><div class="console-title" id="console-title">Batch forecast</div><div class="live">● LIVE PREDICTION</div></div>
            <section class="view" data-panel="overview">__OVERVIEW__</section>
            <section class="view active" data-panel="forecast">
              <table class="grid"><thead><tr><th>CONDITION</th><th>CURRENT SETTING</th><th>STATUS</th></tr></thead>
                <tbody>__FORECAST_ROWS__</tbody></table>
              <div class="console-foot"><div class="foot-note">Model forecast · synthetic training data</div>
                <div class="forecast">__SUMMARY__</div></div>
            </section>
            <section class="view" data-panel="conditions">
              <table class="grid"><thead><tr><th>REARING CONDITION</th><th>SELECTED SETTING</th></tr></thead>
                <tbody>__CONDITION_ROWS__</tbody></table>
            </section>
            <section class="view" data-panel="insight">
              <div class="model-copy">This forecast comes from a multi-output Random Forest trained on simulated sericulture batches. It estimates three outcomes together; use it to compare plans, not as a substitute for real-farm records.</div>
              <div class="model-stats">
                <div><strong>2,500</strong><span>SIMULATED BATCHES</span></div>
                <div><strong>3</strong><span>PREDICTED OUTCOMES</span></div>
              </div>
              <div class="insight-note">The model data is synthetic. Treat predictions as exploratory until validated with real batch measurements.</div>
            </section>
          </div>
        </div>
      </div>
    </div>
    <script>
      const canvas=document.getElementById('gas'),ctx=canvas.getContext('2d');
      let w,h,dpr,cloud=[],time=0;
      const pointer={x:-1000,y:-1000,vx:0,vy:0};
      const reducedMotion=matchMedia('(prefers-reduced-motion: reduce)').matches;
      const zones=[
        {x:.16,y:.64,sx:.22,sy:.48,color:[128,37,57]},
        {x:.51,y:.44,sx:.27,sy:.46,color:[185,77,112]},
        {x:.86,y:.56,sx:.22,sy:.5,color:[232,158,176]}
      ];
      function spread(scale){return (Math.random()+Math.random()+Math.random()+Math.random()-2)*scale;}
      function resize(){dpr=Math.min(devicePixelRatio||1,1.5);w=canvas.clientWidth;h=canvas.clientHeight;
        canvas.width=w*dpr;canvas.height=h*dpr;ctx.setTransform(dpr,0,0,dpr,0,0);cloud=[];
        for(let i=0;i<78;i++){const zone=zones[i%zones.length],x=zone.x*w+spread(zone.sx*w),y=zone.y*h+spread(zone.sy*h);
          const rx=25+Math.random()*65;
          cloud.push({x,y,homeX:x,homeY:y,vx:0,vy:0,rx,ry:rx*(.5+Math.random()*.8),
            phase:Math.random()*Math.PI*2,alpha:.16+Math.random()*.12,color:zone.color});}}
      function draw(){ctx.clearRect(0,0,w,h);ctx.globalCompositeOperation='screen';time+=.012;
        for(const p of cloud){const dx=p.x-pointer.x,dy=p.y-pointer.y,d=Math.hypot(dx,dy);
          const influence=d<190?Math.pow(1-d/190,1.7):0;
          if(influence){p.vx+=(dx/(d||1))*influence*.8+pointer.vx*influence*.008;
            p.vy+=(dy/(d||1))*influence*.8+pointer.vy*influence*.008;}
          const drift=reducedMotion?0:.02;
          p.vx+=(p.homeX-p.x)*.00075+Math.sin(time+p.phase)*drift;
          p.vy+=(p.homeY-p.y)*.00075+Math.cos(time*.8+p.phase)*drift;
          p.vx*=.96;p.vy*=.96;p.x+=p.vx;p.y+=p.vy;
          const pulse=reducedMotion?1:.88+Math.sin(time*1.3+p.phase)*.12;
          const gradient=ctx.createRadialGradient(p.x,p.y,0,p.x,p.y,p.rx);
          gradient.addColorStop(0,'rgba('+p.color.join(',')+','+(p.alpha*.82*pulse)+')');
          gradient.addColorStop(.42,'rgba('+p.color.join(',')+','+(p.alpha*.44*pulse)+')');
          gradient.addColorStop(1,'rgba('+p.color.join(',')+',0)');
          ctx.fillStyle=gradient;ctx.beginPath();ctx.ellipse(p.x,p.y,p.rx,p.ry,Math.sin(p.phase)*.2,0,Math.PI*2);ctx.fill();}
        pointer.vx*=.82;pointer.vy*=.82;
        ctx.globalCompositeOperation='source-over';requestAnimationFrame(draw);}
      const hero=document.querySelector('.hero');
      hero.addEventListener('pointermove',e=>{const r=hero.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top;
        pointer.vx=Math.max(-30,Math.min(30,x-pointer.x));
        pointer.vy=Math.max(-30,Math.min(30,y-pointer.y));pointer.x=x;pointer.y=y;});
      hero.addEventListener('pointerleave',()=>{pointer.x=-1000;pointer.y=-1000;pointer.vx=0;pointer.vy=0;});
      const titles={overview:'Overview',forecast:'Batch forecast',conditions:'Rearing conditions',insight:'Model insight'};
      document.querySelectorAll('.rail-item').forEach(button=>button.addEventListener('click',()=>{
        const selected=button.dataset.view;
        document.querySelectorAll('.rail-item').forEach(item=>{
          const active=item===button;item.classList.toggle('active',active);item.setAttribute('aria-pressed',String(active));});
        document.querySelectorAll('.view').forEach(panel=>panel.classList.toggle('active',panel.dataset.panel===selected));
        document.getElementById('console-title').textContent=titles[selected];
      }));
      addEventListener('resize',resize);resize();requestAnimationFrame(draw);
    </script>
    """
    return (
        template.replace("__FORECAST_ROWS__", forecast_rows)
        .replace("__CONDITION_ROWS__", condition_rows)
        .replace("__SUMMARY__", summary)
        .replace("__OVERVIEW__", overview)
    )


result = P.predict_one(**conditions)
pred = result["predictions"]
grade = result["grade"]


if page == "Batch overview":
    components.html(gas_banner_html(conditions, pred, grade), height=470)
    left, right = st.columns([1.65, 0.85], gap="large")
    with left:
        grade_class = "" if grade == "Good" else grade.lower()
        st.markdown(
            f'<div style="display:flex;justify-content:space-between;align-items:center">'
            f'<div><div class="eyebrow">Current batch</div>'
            f'<div class="batch-title">Cocoon production forecast</div></div>'
            f'<div class="grade {grade_class}"><span>●</span> {grade} batch</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="metric-grid">'
            f'<div class="metric-card"><div class="label">Cocoon weight</div>'
            f'<div class="value">{pred["cocoon_weight"]:.2f} g</div>'
            f'<div class="range">{range_text("cocoon_weight", pred["cocoon_weight"], result["ranges"])}</div></div>'
            f'<div class="metric-card"><div class="label">Shell ratio</div>'
            f'<div class="value">{pred["shell_ratio"]:.3f}</div>'
            f'<div class="range">{range_text("shell_ratio", pred["shell_ratio"], result["ranges"])}</div></div>'
            f'<div class="metric-card"><div class="label">Filament length</div>'
            f'<div class="value">{pred["filament_length"]:.0f} m</div>'
            f'<div class="range">{range_text("filament_length", pred["filament_length"], result["ranges"])}</div></div>'
            '</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div style="height:12px"></div>', unsafe_allow_html=True)
        ex = P.explain_one(**conditions)
        rows = ex["contributions"][:6]
        fig, ax = plt.subplots(figsize=(8, 3.4))
        fig.patch.set_alpha(0)
        ax.set_facecolor("#2a0d18")
        labels = [r["feature"].replace("_", " ").title() for r in rows]
        effects = [r["effect"] for r in rows]
        ax.barh(labels[::-1], effects[::-1],
                color=["#f4b5c4" if e >= 0 else "#802539" for e in effects[::-1]],
                height=.58)
        ax.axvline(0, color="#fff8f4", linewidth=.9)
        ax.tick_params(colors="#aab1bf", labelsize=9)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel("Effect on cocoon weight (g)", color="#8e96a8", fontsize=9)
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True)
        plt.close(fig)

    with right:
        st.markdown('<div class="panel glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="eyebrow">Batch detail</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="right-title">{conditions["breed"].title()} rearing batch</div>',
                    unsafe_allow_html=True)
        st.markdown(
            f'<div class="subtle">Predicted weight <strong style="color:#f4f6fb">'
            f'{pred["cocoon_weight"]:.2f} g</strong> / {grade} grade</div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div style="height:12px"></div>', unsafe_allow_html=True)
        for i, (key, value) in enumerate(conditions.items(), 1):
            label = FEATURE_LABELS.get(key, "Breed")
            display = value if isinstance(value, str) else f"{value:g}"
            st.markdown(
                f'<div class="data-row"><div class="num">{i:02}</div>'
                f'<div>{label}</div><div class="tag">{display}</div></div>',
                unsafe_allow_html=True,
            )
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div style="height:10px"></div>', unsafe_allow_html=True)
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown('<div class="eyebrow">Recommended action</div>', unsafe_allow_html=True)
        tips = []
        if abs(conditions["temperature"] - 25) > 3:
            tips.append("Move temperature toward 25 C.")
        if abs(conditions["humidity"] - 68) > 6:
            tips.append("Move humidity toward 68-70%.")
        if conditions["leaf_quality"] < 6:
            tips.append("Improve mulberry leaf quality.")
        if conditions["larval_density"] > 6:
            tips.append("Reduce larval crowding.")
        if not tips:
            tips.append("Conditions are close to the model's best range.")
        for tip in tips:
            st.markdown(f"<div class='subtle' style='padding:5px 0'>- {tip}</div>",
                        unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

elif page == "What-if":
    st.markdown('<div class="hero-kicker" style="padding-top:4px">Sensitivity analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title" style="font-size:44px">Explore one condition.</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-copy" style="margin-bottom:18px">Compare your scenario with 2,500 simulated batches.</div>', unsafe_allow_html=True)
    left, right = st.columns([0.85, 2.15], gap="large")
    with left:
        feature = st.selectbox("Condition", list(P.HARD_LIMITS),
                               format_func=lambda f: FEATURE_LABELS[f])
        target = st.selectbox("Prediction", list(TARGET_LABELS),
                              format_func=lambda t: TARGET_LABELS[t][0])
        lo, hi = P.TRAIN_RANGES[feature]
        selected_range = st.slider("Range", float(lo), float(hi), (float(lo), float(hi)))
    vals, preds = P.what_if_curve(feature, selected_range[0], selected_range[1],
                                  conditions, target=target)
    batch_outputs = load_simulated_batch_outputs()
    with right:
        components.html(
            batch_tray_html(batch_outputs, feature, conditions[feature], target, pred[target]),
            height=390,
        )
    st.markdown('<div class="eyebrow" style="padding-top:14px">Sensitivity curve</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="batch-title">How {FEATURE_LABELS[feature].lower()} affects {TARGET_LABELS[target][0].lower()}</div>',
        unsafe_allow_html=True,
    )
    fig, ax = plt.subplots(figsize=(12, 3.8))
    fig.patch.set_alpha(0)
    ax.set_facecolor("#2a0d18")
    ax.plot(vals, preds, color="#f4c1cc", linewidth=2)
    ax.fill_between(vals, preds, min(preds), color="#b94d70", alpha=.12)
    ax.axvline(conditions[feature], color="#e89eb0", linestyle=":",
               label="Current setting")
    ax.tick_params(colors="#aab1bf")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(axis="y", color="#252a36", linewidth=.6)
    ax.set_xlabel(FEATURE_LABELS[feature], color="#aab1bf")
    ax.set_ylabel(TARGET_LABELS[target][0], color="#aab1bf")
    ax.legend(frameon=False, labelcolor="#cdd3df")
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)

elif page == "Batch CSV":
    st.markdown('<div class="hero-kicker" style="padding-top:4px">Bulk prediction</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title" style="font-size:44px">Upload a batch list.</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-copy" style="margin-bottom:18px">Forecast many rearing plans in one clear workspace.</div>', unsafe_allow_html=True)
    template = pd.DataFrame([
        {"temperature": 25, "humidity": 68, "leaf_quality": 8, "feeding_frequency": 4,
         "larval_density": 3, "instar_duration": 5, "breed": "hybrid"},
        {"temperature": 31, "humidity": 55, "leaf_quality": 5, "feeding_frequency": 3,
         "larval_density": 7, "instar_duration": 4, "breed": "bivoltine"},
    ])
    st.download_button("Download template", template.to_csv(index=False),
                       "sericult_template.csv", "text/csv")
    uploaded = st.file_uploader("CSV file", type="csv")
    if uploaded:
        try:
            out = P.predict_batch(pd.read_csv(uploaded))
            out["grade"] = out["predicted_cocoon_weight"].map(P.grade)
            counts = out["grade"].value_counts()
            c1, c2, c3 = st.columns(3)
            c1.metric("Batches", len(out))
            c2.metric("Good", int(counts.get("Good", 0)))
            c3.metric("Needs attention",
                      int(counts.get("Average", 0) + counts.get("Poor", 0)))
            st.dataframe(out.round(3), use_container_width=True, hide_index=True)
            st.download_button("Download predictions",
                               out.to_csv(index=False),
                               "sericult_predictions.csv", "text/csv")
        except ValueError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Could not read that file: {exc}")

elif page == "Model results":
    st.markdown('<div class="hero-kicker" style="padding-top:4px">Validation</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title" style="font-size:44px">Model performance.</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-copy" style="margin-bottom:18px">How accurately each method explains unseen batches.</div>', unsafe_allow_html=True)
    results = P.load_results()
    if not results:
        st.info("No saved result tables found.")
    else:
        if "comparison" in results:
            comp = results["comparison"]
            st.dataframe(comp, use_container_width=True, hide_index=True)
            fig, ax = plt.subplots(figsize=(9, 3.8))
            fig.patch.set_alpha(0)
            ax.set_facecolor("#2a0d18")
            order = comp.sort_values("R2")
            colors = ["#802539", "#4c0013", "#7f1734", "#b94d70", "#d9889f",
                      "#e7aaba", "#f0bbc8", "#f7d0d8"]
            ax.barh(order["Model"], order["R2"], color=colors[-len(order):],
                    height=.62)
            ax.set_xlim(0, 1)
            ax.tick_params(colors="#aab1bf")
            for spine in ax.spines.values():
                spine.set_visible(False)
            fig.tight_layout()
            st.pyplot(fig, clear_figure=True)
            plt.close(fig)
        if "targets" in results:
            st.subheader("Target metrics")
            st.dataframe(results["targets"], use_container_width=True, hide_index=True)
        if "learning" in results:
            st.subheader("Learning curve")
            lc = results["learning"]
            fig, ax = plt.subplots(figsize=(9, 3.8))
            fig.patch.set_alpha(0)
            ax.set_facecolor("#2a0d18")
            ax.plot(lc["training_batches"], lc["train_R2"], marker="o",
                    color="#f4c1cc", label="Training")
            ax.plot(lc["training_batches"], lc["validation_R2"], marker="o",
                    color="#e89eb0", label="Cross-validation")
            ax.tick_params(colors="#aab1bf")
            ax.legend(frameon=False, labelcolor="#cdd3df")
            for spine in ax.spines.values():
                spine.set_visible(False)
            fig.tight_layout()
            st.pyplot(fig, clear_figure=True)
            plt.close(fig)

else:
    st.markdown('<div class="hero-kicker" style="padding-top:4px">Project information</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title" style="font-size:44px">About SeriCult.</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-copy" style="margin-bottom:18px">A clear prediction workspace for silk cocoon planning.</div>', unsafe_allow_html=True)
    st.markdown("""
SeriCult predicts cocoon weight, shell ratio and filament length from rearing conditions.

**Data:** 2,500 synthetic batches built around published sericulture findings,
including the strongest expected conditions near 25 C and 68-70% humidity.

**Model:** A tuned Random Forest predicts all three targets together.

**Important:** This dataset is synthetic. The interface demonstrates the prediction workflow,
but the model is not validated for real-farm decisions.
""")
