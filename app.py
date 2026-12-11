"""
🪐 Planet Prediction Lab  –  Streamlit app
Tab 1: full model (K-Prototypes cluster -> cluster-specific regressor, 8 features)
Tab 2: light model (RandomForest cluster classifier -> cluster-specific regressor, 2 features)

Run:  streamlit run app.py
Keep all .joblib files in the same folder as this file (or in ./models).
"""
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Planet Prediction Lab", page_icon="🪐", layout="wide", initial_sidebar_state="collapsed")

# ----------------------------------------------------------------------------
# Constants (taken from the saved models)
# ----------------------------------------------------------------------------
PLANET_TYPES = ["Gas Giant", "Neptune-like", "Super Earth", "Unknown"]
DETECTION_FULL = [
    "Astrometry", "Direct Imaging", "Disk Kinematics", "Eclipse Timing Variations",
    "Gravitational Microlensing", "Orbital Brightness Modulation", "Pulsar Timing",
    "Pulsation Timing Variations", "Radial Velocity", "Transit", "Transit Timing Variations",
]
# the 2-feature cluster-1 regressor was only trained on these methods
DETECTION_C1_2F = [
    "Direct Imaging", "Gravitational Microlensing", "Orbital Brightness Modulation",
    "Pulsar Timing", "Radial Velocity", "Transit", "Transit Timing Variations",
]
CLUSTER_INFO = {
    0: {"name": "Cluster 0 · Giant worlds", "emoji": "🟠", "color": "#ff9f43",
        "desc": "Massive, Jupiter-like planets – typically found with Radial Velocity."},
    1: {"name": "Cluster 1 · Compact worlds", "emoji": "🔵", "color": "#4dabf7",
        "desc": "Smaller Neptune-like / rocky planets – typically found by Transit."},
}
MASS_UNITS = {"Jupiter masses (M♃)": 1.898e27, "Earth masses (M⊕)": 5.972e24, "kg": 1.0}
RADIUS_UNITS = {"Jupiter radii (R♃)": 4.7789e-4, "Earth radii (R⊕)": 4.2635e-5, "AU": 1.0, "km": 1 / 1.496e8}

PRESETS = {
    "🟠 Hot Jupiter": dict(distance=300.0, mag=11.0, orbit=0.05, ecc=0.02, mass=1.0, mu="Jupiter masses (M♃)",
                           rad=1.2, ru="Jupiter radii (R♃)", ptype="Gas Giant", det="Transit"),
    "🪐 Cold Giant": dict(distance=60.0, mag=8.0, orbit=5.2, ecc=0.05, mass=1.5, mu="Jupiter masses (M♃)",
                         rad=1.0, ru="Jupiter radii (R♃)", ptype="Gas Giant", det="Radial Velocity"),
    "🔵 Mini-Neptune": dict(distance=1000.0, mag=13.0, orbit=0.1, ecc=0.02, mass=17.0, mu="Earth masses (M⊕)",
                           rad=3.9, ru="Earth radii (R⊕)", ptype="Neptune-like", det="Transit"),
    "🌍 Super-Earth": dict(distance=500.0, mag=12.5, orbit=0.08, ecc=0.05, mass=5.0, mu="Earth masses (M⊕)",
                          rad=1.7, ru="Earth radii (R⊕)", ptype="Super Earth", det="Transit"),
}

# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------
st.markdown(
    """
<style>
[data-testid="stSidebar"], [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"] {display:none !important;}
[data-testid="stAppViewContainer"], [data-testid="stHeader"] {background: transparent !important;}
.stApp {
  background:
    radial-gradient(1.5px 1.5px at 8% 12%, #fff, transparent),
    radial-gradient(1px 1px at 18% 70%, #cfe3ff, transparent),
    radial-gradient(1.5px 1.5px at 27% 35%, #fff, transparent),
    radial-gradient(1px 1px at 35% 88%, #fff, transparent),
    radial-gradient(2px 2px at 44% 18%, #ffe9c4, transparent),
    radial-gradient(1px 1px at 52% 60%, #fff, transparent),
    radial-gradient(1.5px 1.5px at 61% 8%, #cfe3ff, transparent),
    radial-gradient(1px 1px at 69% 47%, #fff, transparent),
    radial-gradient(2px 2px at 77% 78%, #fff, transparent),
    radial-gradient(1px 1px at 86% 30%, #ffe9c4, transparent),
    radial-gradient(1.5px 1.5px at 93% 62%, #fff, transparent),
    radial-gradient(1px 1px at 4% 92%, #fff, transparent),
    radial-gradient(ellipse at 20% 0%, #1b2a55 0%, #0b0f1e 50%, #04060d 100%);
}
/* transparent exoplanets floating in the background */
.stApp::before {  /* big banded gas giant, top right */
  content:""; position:fixed; z-index:0; pointer-events:none;
  width:420px; height:420px; right:-90px; top:-60px; border-radius:50%; opacity:.42;
  background:
    linear-gradient(172deg, transparent 0 18%, rgba(120,50,30,.35) 18% 24%, transparent 24% 40%,
      rgba(255,230,190,.25) 40% 47%, transparent 47% 62%, rgba(120,50,30,.3) 62% 70%, transparent 70%),
    radial-gradient(circle at 32% 30%, #ffe2b0 0%, #f0975a 38%, #a5482f 70%, #3b1420 100%);
  box-shadow: 0 0 80px 10px rgba(255,150,80,.25), inset -50px -40px 90px rgba(0,0,0,.6);
}
.stApp::after {  /* icy blue-green world, bottom left */
  content:""; position:fixed; z-index:0; pointer-events:none;
  width:520px; height:520px; left:-190px; bottom:-230px; border-radius:50%; opacity:.38;
  background: radial-gradient(circle at 70% 25%, #d9fbff 0%, #5fd0e6 30%, #2a7fb5 62%, #0c2a4d 100%);
  box-shadow: 0 0 90px 12px rgba(80,200,255,.25), inset 40px 30px 90px rgba(0,0,0,.55);
}
[data-testid="stMain"] {position: relative; z-index: 1;}
h1, h2, h3, h4, p, label, span, div {color: #e8ecf8;}
.hero {padding: 1.2rem 1.6rem; border-radius: 18px; margin-bottom: 1rem;
  background: linear-gradient(120deg, rgba(124,92,255,.22), rgba(0,200,255,.10));
  border: 1px solid rgba(255,255,255,.12); backdrop-filter: blur(4px);}
.hero h1 {margin: 0; font-size: 2.2rem; letter-spacing: .5px;}
.hero p {margin: .3rem 0 0 0; opacity: .8;}
.card {padding: 1.1rem 1.3rem; border-radius: 16px; background: rgba(255,255,255,.05);
  border: 1px solid rgba(255,255,255,.12); backdrop-filter: blur(6px); margin-bottom: .8rem;}
.big {font-size: 2.3rem; font-weight: 700; margin: .2rem 0;}
.badge {display:inline-block; padding: .25rem .8rem; border-radius: 999px; font-weight: 600;
  font-size: .85rem; color:#0b0f1e !important;}
.small {opacity:.7; font-size:.85rem;}
.stTabs [data-baseweb="tab"] {font-size: 1.05rem; padding: .6rem 1.2rem;}
div.stButton > button {border-radius: 12px; border: 1px solid rgba(255,255,255,.25);}
div.stButton > button[kind="primary"] {background: linear-gradient(90deg,#7c5cff,#00c6ff); border: none; font-weight:700;}
</style>
""",
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Model loading
# ----------------------------------------------------------------------------
def find(name: str) -> Path:
    for base in (Path(__file__).parent, Path(__file__).parent / "models", Path.cwd()):
        p = base / name
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not find {name}. Put it next to app.py or in ./models")


@st.cache_resource(show_spinner="Loading models…")
def load_models():
    return {
        "kproto": joblib.load(find("kproto_model.joblib")),
        "full0": joblib.load(find("cluster0_best_model.joblib")),
        "full1": joblib.load(find("cluster1_best_model.joblib")),
        "clf2": joblib.load(find("cluster_classifier_2f.joblib")),
        "reg0_2f": joblib.load(find("cluster0_svr_2feat.joblib")),
        "reg1_2f": joblib.load(find("cluster1_xgboost_2feat.joblib")),
    }


try:
    M = load_models()
except Exception as e:  # noqa
    st.error(f"❌ Could not load the models: {e}")
    st.stop()

# ----------------------------------------------------------------------------
# Prediction helpers
# ----------------------------------------------------------------------------
def kproto_cluster(row: dict) -> int:
    """Replicates the K-Prototypes preprocessing: log/log1p -> StandardScaler -> categorical appended."""
    d = M["kproto"]
    x = pd.DataFrame([row])[d["num_cl"]].astype(float)
    for c in d["log_cols"]:
        x[c] = np.log(x[c])
    for c in d["log1p_cols"]:
        x[c] = np.log1p(x[c])
    num = d["scaler"].transform(x.values)
    cats = np.array([[row["planet_type"], row["detection_method"]]], dtype=object)
    X = np.hstack([num.astype(object), cats])
    return int(d["model"].predict(X, categorical=d["cat_idx"])[0])


def full_predict(row: dict):
    cl = kproto_cluster(row)
    df = pd.DataFrame([row])
    reg = M["full0"] if cl == 0 else M["full1"]
    return cl, float(reg.predict(df)[0]), None


def light_predict(orbit: float, det: str):
    df = pd.DataFrame([{"orbital_radius": orbit, "detection_method": det}])
    proba = M["clf2"].predict_proba(df)[0]
    cl = int(np.argmax(proba))
    reg = M["reg0_2f"] if cl == 0 else M["reg1_2f"]
    return cl, float(reg.predict(df)[0]), proba


# ----------------------------------------------------------------------------
# UI building blocks
# ----------------------------------------------------------------------------
def orbit_html(orbit_au: float, color: str, ecc: float = 0.0) -> str:
    """Self-contained animated orbit (JS requestAnimationFrame, transparent background)."""
    r = float(np.clip(25 + 45 * (np.log10(max(orbit_au, 0.005)) + 2.3) / 4.0, 22, 72))
    ry = r * float(np.sqrt(max(1 - min(ecc, 0.9) ** 2, 0.1)))
    speed = float(np.clip(0.9 / np.sqrt(max(orbit_au, 0.01)) ** 0.5, 0.5, 2.5))
    return f"""
<html><body style="margin:0;background:transparent;overflow:hidden">
<svg viewBox="-100 -85 200 170" width="100%" height="230" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <radialGradient id="sun"><stop offset="0" stop-color="#fff6a8"/><stop offset="1" stop-color="#ffb300"/></radialGradient>
    <radialGradient id="pl"><stop offset="0" stop-color="#fff" stop-opacity=".85"/><stop offset="1" stop-color="{color}"/></radialGradient>
  </defs>
  <circle r="15" fill="#ffb300" opacity=".18"/><circle r="9" fill="url(#sun)"/>
  <ellipse rx="{r:.1f}" ry="{ry:.1f}" fill="none" stroke="rgba(255,255,255,.35)" stroke-dasharray="3 3"/>
  <circle id="p" r="6" cx="{r:.1f}" cy="0" fill="url(#pl)"/>
</svg>
<script>
  const p=document.getElementById('p'), R={r:.1f}, RY={ry:.1f}, S={speed:.3f};
  let t=0, last=performance.now();
  function tick(now){{
    t += (now-last)/1000 * S; last = now;
    p.setAttribute('cx', R*Math.cos(t)); p.setAttribute('cy', RY*Math.sin(t));
    requestAnimationFrame(tick);
  }}
  requestAnimationFrame(tick);
</script></body></html>"""


def result_panel(cl: int, value: float, orbit: float, ecc: float, proba=None):
    info = CLUSTER_INFO[cl]
    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.markdown(
            f"""<div class="card">
<span class="badge" style="background:{info['color']}">{info['emoji']} {info['name']}</span>
<p class="small" style="margin-top:.6rem">{info['desc']}</p>
<div class="small">Predicted value (antilog, e<sup>target</sup>)</div>
<div class="big">{np.exp(value):.6g}</div>
</div>""",
            unsafe_allow_html=True,
        )
        if proba is not None:
            st.markdown("**Cluster confidence**")
            st.progress(float(proba[0]), text=f"Cluster 0 · {proba[0]*100:.1f}%")
            st.progress(float(proba[1]), text=f"Cluster 1 · {proba[1]*100:.1f}%")
    with c2:
        html = orbit_html(orbit, info["color"], ecc)
        if hasattr(st, "iframe"):          # newer Streamlit
            st.iframe(html, height=240)
        else:                              # older Streamlit
            components.html(html, height=240)
        st.markdown(f'<div class="small" style="text-align:center">Orbit at {orbit:g} AU (log-scaled view)</div>',
                    unsafe_allow_html=True)


def apply_preset(name: str):
    p = PRESETS[name]
    st.session_state.update({
        "f_distance": p["distance"], "f_mag": p["mag"], "f_orbit": p["orbit"], "f_ecc": p["ecc"],
        "f_mass": p["mass"], "f_mu": p["mu"], "f_rad": p["rad"], "f_ru": p["ru"],
        "f_ptype": p["ptype"], "f_det": p["det"],
    })


# defaults
for k, v in dict(f_distance=300.0, f_mag=11.0, f_orbit=0.05, f_ecc=0.02, f_mass=1.0, f_mu="Jupiter masses (M♃)",
                 f_rad=1.2, f_ru="Jupiter radii (R♃)", f_ptype="Gas Giant", f_det="Transit",
                 l_orbit=0.05, l_det="Transit").items():
    st.session_state.setdefault(k, v)

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.markdown(
    '<div class="hero"><h1>🪐 Planet Prediction Lab</h1>'
    "<p>Describe an exoplanet and let the models find its family and predict its properties.</p></div>",
    unsafe_allow_html=True,
)

tab_full, tab_light = st.tabs(["🔭 Full model (8 features)", "⚡ Quick model (2 features)"])

# ----------------------------------------------------------------------------
# TAB 1 – Full model
# ----------------------------------------------------------------------------
with tab_full:
    st.markdown("##### 🚀 Quick start – load a preset planet")
    cols = st.columns(len(PRESETS))
    for col, name in zip(cols, PRESETS):
        col.button(name, key=f"pre_{name}", use_container_width=True, on_click=apply_preset, args=(name,))

    left, right = st.columns(2)
    with left:
        st.markdown("#### 🌍 Planet")
        st.selectbox("Planet type", PLANET_TYPES, key="f_ptype")
        st.selectbox("Detection method", DETECTION_FULL, key="f_det")
        m1, m2 = st.columns([1.3, 1])
        m1.number_input("Mass", min_value=1e-9, format="%.6g", key="f_mass", step=0.1)
        m2.selectbox("Mass unit", list(MASS_UNITS), key="f_mu")
        r1, r2 = st.columns([1.3, 1])
        r1.number_input("Radius", min_value=1e-9, format="%.6g", key="f_rad", step=0.1)
        r2.selectbox("Radius unit", list(RADIUS_UNITS), key="f_ru")
    with right:
        st.markdown("#### ⭐ Orbit & star")
        st.number_input("Orbital radius (AU)", min_value=1e-4, format="%.4f", key="f_orbit", step=0.01)
        st.number_input("Eccentricity (0 – 0.99)", min_value=0.0, max_value=0.99, format="%.4f", key="f_ecc", step=0.01)
        st.number_input("Distance from Earth (dataset units, likely light-years)", min_value=0.1,
                        key="f_distance", step=10.0)
        st.slider("Stellar magnitude", -2.0, 30.0, key="f_mag", step=0.1)

    if st.button("✨ Predict with full model", type="primary", use_container_width=True, key="go_full"):
        row = dict(
            distance=st.session_state.f_distance,
            stellar_magnitude=st.session_state.f_mag,
            orbital_radius=st.session_state.f_orbit,
            eccentricity=st.session_state.f_ecc,
            actual_mass_kg=st.session_state.f_mass * MASS_UNITS[st.session_state.f_mu],
            actual_radius_AU=st.session_state.f_rad * RADIUS_UNITS[st.session_state.f_ru],
            planet_type=st.session_state.f_ptype,
            detection_method=st.session_state.f_det,
        )
        cl, val, _ = full_predict(row)
        st.session_state["res_full"] = (cl, val, row)

    if "res_full" in st.session_state:
        cl, val, row = st.session_state["res_full"]
        st.markdown("### 🎯 Result")
        result_panel(cl, val, row["orbital_radius"], row["eccentricity"])
        with st.expander("🔎 Inputs sent to the model"):
            st.dataframe(pd.DataFrame([row]).T.rename(columns={0: "value"}).astype(str), use_container_width=True)

# ----------------------------------------------------------------------------
# TAB 2 – 2-feature model
# ----------------------------------------------------------------------------
with tab_light:
    st.markdown("#### ⚡ Just two inputs")
    a, b = st.columns(2)
    a.number_input("Orbital radius (AU)", min_value=1e-4, format="%.4f", key="l_orbit", step=0.01)
    b.selectbox("Detection method", DETECTION_FULL, key="l_det")

    if st.button("✨ Predict with quick model", type="primary", use_container_width=True, key="go_light"):
        cl, val, proba = light_predict(st.session_state.l_orbit, st.session_state.l_det)
        warn = None
        if cl == 1 and st.session_state.l_det not in DETECTION_C1_2F:
            warn = ("This detection method was not in the training data of the Cluster 1 regressor, "
                    "so it is treated as 'unknown' – the prediction relies on orbital radius only.")
        st.session_state["res_light"] = (cl, val, proba, st.session_state.l_orbit, warn)

    if "res_light" in st.session_state:
        cl, val, proba, orbit, warn = st.session_state["res_light"]
        st.markdown("### 🎯 Result")
        result_panel(cl, val, orbit, 0.0, proba)
        if warn:
            st.warning(warn)

st.markdown('<p class="small" style="text-align:center;margin-top:2rem">Built with Streamlit · scikit-learn · kmodes</p>',
            unsafe_allow_html=True)