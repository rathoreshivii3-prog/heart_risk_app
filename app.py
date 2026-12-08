"""Heart disease risk app (educational demo, not a medical device).

Mirrors heart_project.py: pools the 4 UCI hospitals, keeps the features that are
available everywhere, trains a leakage-free XGBoost pipeline (impute -> scale -> SMOTE -> XGB),
calibrates it, and picks a high-sensitivity (>= 90%) alert threshold.

Run:  streamlit run app.py
"""
import os
import urllib.request
import warnings

import numpy as np
import pandas as pd
import streamlit as st
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
SEED = 42
DATA_DIR = os.environ.get("HEART_DATA_DIR", "data")
BASE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/"
COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
        "exang", "oldpeak", "slope", "ca", "thal", "num"]
FILES = {"cleveland": "processed.cleveland.data", "hungarian": "processed.hungarian.data",
         "switzerland": "processed.switzerland.data", "va": "processed.va.data"}

st.set_page_config(page_title="CardioScreen | Cardiac Risk Screening", page_icon="🫀", layout="wide")


@st.cache_data(show_spinner="Loading data...")
def load_data():
    os.makedirs(DATA_DIR, exist_ok=True)
    frames = []
    for hosp, fn in FILES.items():
        path = os.path.join(DATA_DIR, fn)
        if (not os.path.exists(path)) or os.path.getsize(path) < 1000:
            req = urllib.request.Request(BASE_URL + fn, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r, open(path, "wb") as f:
                f.write(r.read())
        d = pd.read_csv(path, header=None, names=COLS, na_values="?")
        d["hospital"] = hosp
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    features = COLS[:-1]
    df["target"] = (df["num"] > 0).astype(int)
    df = df.drop(columns="num")
    for c in ["chol", "trestbps"]:
        df.loc[df[c] == 0, c] = np.nan
    df = df.drop_duplicates().reset_index(drop=True)
    miss = df.groupby("hospital")[features].apply(lambda g: g.isna().mean())
    common = [f for f in features if (miss[f] <= 0.5).all()]
    return df, common


def make_pipe():
    xgb = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.9,
                        colsample_bytree=0.9, eval_metric="logloss", random_state=SEED, n_jobs=1)
    return ImbPipeline([("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                        ("smote", SMOTE(random_state=SEED)),
                        ("clf", xgb)])


@st.cache_resource(show_spinner="Training model (first run only, about a minute)...")
def train(features):
    df, _ = load_data()
    X, y = df[list(features)], df["target"]
    cal = CalibratedClassifierCV(make_pipe(), method="sigmoid", cv=5).fit(X, y)
    # out-of-fold calibrated probabilities -> threshold giving >= 90% sensitivity
    oof = cross_val_predict(CalibratedClassifierCV(make_pipe(), method="sigmoid", cv=5), X, y,
                            cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                            method="predict_proba")[:, 1]
    fpr, tpr, thr = roc_curve(y, oof)
    t90 = float(thr[np.argmax(tpr >= 0.90)])
    plain = make_pipe().fit(X, y)  # un-calibrated copy, used only for explanations
    return cal, plain, t90


# ---------------- UI ----------------
import html
import math

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=Source+Serif+4:wght@500;600;700&display=swap');
html, body, [class*="css"], .stApp { font-family: 'IBM Plex Sans', system-ui, sans-serif; }
.stApp { background: radial-gradient(900px 420px at 85% -8%, rgba(34,211,197,.13), transparent 70%),
         radial-gradient(700px 380px at -5% 0%, rgba(56,189,248,.09), transparent 70%), #0A0F1C; color:#E8EEF9; }
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { display: none !important; }
header[data-testid="stHeader"] { background: transparent; height: 0; }
.block-container { max-width: 1180px; padding-top: 1.4rem; padding-bottom: 3rem; }
h1, h2, h3, .serif { font-family: 'Source Serif 4', Georgia, serif !important; color: #F1F5FC; letter-spacing: -0.01em; }

.topbar { display:flex; align-items:center; justify-content:space-between; gap:16px; flex-wrap:wrap;
  background:linear-gradient(120deg,#12203D 0%,#0E2D3F 100%); color:#fff; border:1px solid #27405A;
  border-radius:16px; padding:18px 26px; margin-bottom:22px; box-shadow:0 8px 30px rgba(0,0,0,.35); }
.brand { display:flex; align-items:center; gap:14px; }
.brand svg { flex:none; }
.brand-name { font-family:'Source Serif 4',serif; font-size:1.55rem; font-weight:600; line-height:1.1; color:#F6FAFF; }
.brand-sub { font-size:.86rem; color:#8FB6CC; margin-top:3px; }
.pill { font-size:.8rem; color:#BFEFF0; background:rgba(34,211,197,.08); border:1px solid #2C6272; border-radius:999px; padding:6px 14px; }

.section-title { font-family:'Source Serif 4',serif; font-size:1.18rem; font-weight:600; color:#F1F5FC; margin:2px 0 2px; }
.section-note { font-size:.86rem; color:#93A3C0; margin:0 0 10px; }

[data-testid="stVerticalBlockBorderWrapper"] { background:linear-gradient(180deg,#141E33 0%,#111A2C 100%); border:1px solid #243049 !important; border-radius:14px !important; box-shadow:0 4px 18px rgba(0,0,0,.28); }
[data-testid="stForm"] { border:none; padding:0; }
label p, .stSelectbox label p, .stSlider label p { font-size:.88rem !important; font-weight:500 !important; color:#C9D5EA !important; }
div[data-baseweb="select"] > div { border-radius:10px; border-color:#2B3A58; background:#0E1626; color:#E8EEF9; }
button[kind="primaryFormSubmit"], button[kind="primary"] { background:linear-gradient(135deg,#22D3C5,#38BDF8); border:none; border-radius:12px; padding:.7rem 1rem; box-shadow:0 6px 20px rgba(34,211,197,.25); }
button[kind="primaryFormSubmit"] p, button[kind="primary"] p { color:#04141C !important; font-weight:600; font-size:1rem; }
button[kind="primaryFormSubmit"]:hover, button[kind="primary"]:hover { filter:brightness(1.08); }

.card { background:linear-gradient(180deg,#141E33 0%,#111A2C 100%); border:1px solid #243049; border-radius:14px; padding:20px 22px; margin-bottom:16px; box-shadow:0 4px 18px rgba(0,0,0,.28); }
.card h3 { margin:0 0 4px; font-size:1.18rem; }
.muted { color:#93A3C0; font-size:.88rem; }

.outcome { display:flex; align-items:center; gap:10px; border-radius:12px; padding:14px 16px; margin-top:6px; font-size:.95rem; line-height:1.45; }
.outcome.ok { background:rgba(52,211,153,.10); color:#B6F3D8; border:1px solid rgba(52,211,153,.38); }
.outcome.alert { background:rgba(251,113,133,.10); color:#FFD0D8; border:1px solid rgba(251,113,133,.40); }
.outcome b { font-weight:600; color:#fff; }
.dot { width:11px; height:11px; border-radius:50%; flex:none; }
.ok .dot { background:#34D399; box-shadow:0 0 10px #34D399; } .alert .dot { background:#FB7185; box-shadow:0 0 10px #FB7185; }

.tiles { display:grid; grid-template-columns:repeat(3,1fr); gap:12px; margin:4px 0 6px; }
.tile { background:#0E1626; border:1px solid #1F2C45; border-radius:12px; padding:12px 14px; }
.tile .k { font-size:.8rem; color:#93A3C0; }
.tile .v { font-family:'Source Serif 4',serif; font-size:1.45rem; font-weight:600; color:#F1F5FC; margin-top:2px; }

.factor { display:grid; grid-template-columns: 1.15fr 1.5fr; gap:12px; align-items:center; padding:7px 0; border-bottom:1px solid #1D2A44; }
.factor:last-child { border-bottom:none; }
.f-name { font-size:.9rem; color:#E8EEF9; font-weight:500; }
.f-val { font-size:.8rem; color:#93A3C0; }
.track { position:relative; height:12px; background:#1A2640; border-radius:6px; }
.track:after { content:""; position:absolute; left:50%; top:-3px; bottom:-3px; width:1.5px; background:#5C6E8F; }
.bar { position:absolute; top:0; height:12px; border-radius:6px; }
.bar.up { background:linear-gradient(90deg,#FB7185,#F43F5E); left:50%; } .bar.down { background:linear-gradient(270deg,#38BDF8,#22D3C5); right:50%; }
.legend { display:flex; gap:18px; font-size:.8rem; color:#93A3C0; margin-top:10px; }
.legend i { display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:6px; vertical-align:-1px; }

.placeholder { text-align:center; padding:46px 20px; color:#93A3C0; }
.placeholder svg { opacity:.8; margin-bottom:10px; }
.footer { margin-top:26px; padding:16px 4px 0; border-top:1px solid #243049; font-size:.8rem; color:#7B8CA9; line-height:1.55; }
.footer b { color:#B8C6DE; }
[data-testid="stExpander"] { background:#111A2C; border:1px solid #243049; border-radius:12px; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

st.markdown("""
<div class="topbar">
  <div class="brand">
    <svg width="40" height="40" viewBox="0 0 40 40" fill="none"><rect width="40" height="40" rx="11" fill="#22D3C5"/>
    <path d="M20 31s-9-5.6-9-12.2A5.3 5.3 0 0 1 20 15.5a5.3 5.3 0 0 1 9 3.3C29 25.4 20 31 20 31Z" fill="#fff"/>
    <path d="M8 21h6l2-4 3 8 2.5-6 1.5 2H32" stroke="#0B5A57" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>
    <div><div class="brand-name">CardioScreen</div>
    <div class="brand-sub">Cardiac risk screening support &middot; research prototype</div></div>
  </div>
  <div class="pill">Calibrated gradient-boosted model &middot; 90% sensitivity alert level</div>
</div>
""", unsafe_allow_html=True)

try:
    df, COMMON = load_data()
except Exception as e:
    st.error(f"Could not load the data: {e}\n\nPut the 4 processed.*.data files in the "
             f"'{DATA_DIR}' folder and reload.")
    st.stop()

model, plain_pipe, T90 = train(tuple(COMMON))

LABELS = {
    "age": "Age (years)", "sex": "Sex", "cp": "Chest pain type", "trestbps": "Resting blood pressure (mm Hg)",
    "chol": "Cholesterol (mg/dl)", "fbs": "Fasting blood sugar > 120 mg/dl", "restecg": "Resting ECG result",
    "thalach": "Maximum heart rate achieved (bpm)", "exang": "Exercise-induced angina",
    "oldpeak": "ST depression (exercise vs rest)", "slope": "ST slope", "ca": "Major vessels (0-3)", "thal": "Thalassemia",
}
SHORT = {
    "age": "Age", "sex": "Sex", "cp": "Chest pain type", "trestbps": "Resting blood pressure",
    "chol": "Cholesterol", "fbs": "Fasting blood sugar", "restecg": "Resting ECG",
    "thalach": "Max heart rate", "exang": "Exercise angina", "oldpeak": "ST depression",
    "slope": "ST slope", "ca": "Major vessels", "thal": "Thalassemia",
}
UNITS = {"age": " yrs", "trestbps": " mm Hg", "chol": " mg/dl", "thalach": " bpm", "oldpeak": " mm"}
CHOICES = {
    "sex": {"Female": 0, "Male": 1},
    "cp": {"Typical angina": 1, "Atypical angina": 2, "Non-anginal pain": 3, "Asymptomatic": 4},
    "fbs": {"No": 0, "Yes": 1},
    "restecg": {"Normal": 0, "ST-T abnormality": 1, "LV hypertrophy": 2},
    "exang": {"No": 0, "Yes": 1},
    "slope": {"Upsloping": 1, "Flat": 2, "Downsloping": 3},
    "thal": {"Normal": 3, "Fixed defect": 6, "Reversible defect": 7},
    "ca": {"0": 0, "1": 1, "2": 2, "3": 3},
}
NUMERIC = {  # min, max, default, step
    "age": (20, 90, 54, 1), "trestbps": (80, 220, 130, 1), "chol": (100, 600, 240, 1),
    "thalach": (60, 210, 150, 1), "oldpeak": (0.0, 6.5, 1.0, 0.1),
}
GROUPS = [
    ("Patient", "Basic details", ["age", "sex"]),
    ("Symptoms", "Reported during history taking", ["cp", "exang"]),
]


def display_value(f, v):
    if f in CHOICES:
        for k, code in CHOICES[f].items():
            if code == v:
                return k
    if f == "oldpeak":
        return f"{v:.1f}{UNITS.get(f, '')}"
    return f"{v}{UNITS.get(f, '')}"


def widget(f):
    if f in CHOICES:
        return CHOICES[f][st.selectbox(LABELS[f], list(CHOICES[f]), key=f)]
    lo, hi, de, step = NUMERIC[f]
    return st.slider(LABELS[f], lo, hi, de, step, key=f)


def gauge_svg(p, t):
    cx, cy, r = 160, 160, 118

    def pt(q, rad=r):
        a = math.pi * (1 - q)
        return cx + rad * math.cos(a), cy - rad * math.sin(a)

    def arc(q0, q1, color):
        x0, y0 = pt(q0); x1, y1 = pt(q1)
        return (f'<path d="M{x0:.1f} {y0:.1f} A{r} {r} 0 0 1 {x1:.1f} {y1:.1f}" fill="none" '
                f'stroke="{color}" stroke-width="20" stroke-linecap="butt"/>')

    t = min(max(t, 0.02), 0.98)
    nx, ny = pt(p, 92)
    tx0, ty0 = pt(t, r - 20); tx1, ty1 = pt(t, r + 20)
    lx, ly = pt(t, r + 34)
    col = "#FB7185" if p >= t else "#34D399"
    return (
        '<svg viewBox="0 0 320 200" width="100%" style="max-width:380px;display:block;margin:0 auto">'
        + arc(0, t, "#1C6B5C") + arc(t, 1, "#7F2C41")
        + f'<line x1="{tx0:.1f}" y1="{ty0:.1f}" x2="{tx1:.1f}" y2="{ty1:.1f}" stroke="#E8EEF9" stroke-width="2.5"/>'
        + f'<text x="{lx:.1f}" y="{ly:.1f}" font-size="11" fill="#93A3C0" text-anchor="middle">alert {t:.0%}</text>'
        + f'<line x1="{cx}" y1="{cy}" x2="{nx:.1f}" y2="{ny:.1f}" stroke="{col}" stroke-width="4" stroke-linecap="round"/>'
        + f'<circle cx="{cx}" cy="{cy}" r="9" fill="{col}"/><circle cx="{cx}" cy="{cy}" r="3.5" fill="#fff"/>'
        + f'<text x="{cx}" y="{cy + 38}" font-family="Source Serif 4, serif" font-size="34" font-weight="600" '
        + f'fill="#F1F5FC" text-anchor="middle">{p:.0%}</text>'
        + '<text x="42" y="182" font-size="11" fill="#6F82A3" text-anchor="middle">0%</text>'
        + '<text x="278" y="182" font-size="11" fill="#6F82A3" text-anchor="middle">100%</text>'
        + '</svg>')


def factors_html(contrib, vals):
    m = max(float(contrib.abs().max()), 1e-9)
    rows = []
    for f, v in contrib.reindex(contrib.abs().sort_values(ascending=False).index).items():
        w = min(abs(v) / m, 1.0) * 50
        cls = "up" if v > 0 else "down"
        rows.append(
            f'<div class="factor"><div><div class="f-name">{html.escape(SHORT.get(f, f))}</div>'
            f'<div class="f-val">{html.escape(display_value(f, vals[f]))}</div></div>'
            f'<div class="track"><div class="bar {cls}" style="width:{w:.1f}%"></div></div></div>')
    return "".join(rows)


left, right = st.columns([1.05, 1], gap="large")

with left:
    st.markdown('<div class="section-title">Patient assessment</div>'
                '<div class="section-note">Enter the findings below, then run the assessment.</div>',
                unsafe_allow_html=True)
    vals = {}
    with st.form("assessment", border=False):
        grouped = {f for _, _, fs in GROUPS for f in fs}
        sections = [(t, n, [f for f in fs if f in COMMON]) for t, n, fs in GROUPS]
        sections.append(("Clinical measurements", "Resting and exercise test results",
                         [f for f in COMMON if f not in grouped]))
        for title, note, feats in sections:
            if not feats:
                continue
            with st.container(border=True):
                st.markdown(f'<div class="section-title" style="font-size:1.02rem">{title}</div>'
                            f'<div class="section-note">{note}</div>', unsafe_allow_html=True)
                cols = st.columns(2)
                for i, f in enumerate(feats):
                    with cols[i % 2]:
                        vals[f] = widget(f)
        run = st.form_submit_button("Run assessment", type="primary", use_container_width=True)

if run:
    x = pd.DataFrame([vals])[COMMON]
    p = float(model.predict_proba(x)[0, 1])
    contrib = None
    try:
        import shap
        xt = plain_pipe.named_steps["scaler"].transform(plain_pipe.named_steps["imputer"].transform(x))
        sv = shap.TreeExplainer(plain_pipe.named_steps["clf"]).shap_values(xt)[0]
        contrib = pd.Series(sv, index=COMMON)
    except Exception:
        contrib = None
    st.session_state["res"] = {"p": p, "vals": dict(vals), "contrib": contrib}

with right:
    res = st.session_state.get("res")
    if res is None:
        st.markdown(
            '<div class="card placeholder"><svg width="54" height="54" viewBox="0 0 24 24" fill="none" '
            'stroke="#22D3C5" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
            '<path d="M3 12h4l2-5 4 10 2-5h6"/></svg>'
            '<h3>No assessment yet</h3>'
            '<div class="muted">Complete the patient details and choose Run assessment.<br>'
            'The risk estimate and the factors behind it will appear here.</div></div>',
            unsafe_allow_html=True)
    else:
        p, flag = res["p"], res["p"] >= T90
        msg = ("<b>Above the screening alert level.</b> In practice this profile would warrant a "
               "proper clinical evaluation. It is not a diagnosis."
               if flag else
               "<b>Below the screening alert level.</b> This does not rule out heart disease.")
        st.markdown(
            f'<div class="card"><h3>Risk estimate</h3>'
            f'<div class="muted">Calibrated probability from the screening model</div>'
            f'{gauge_svg(p, T90)}'
            f'<div class="tiles">'
            f'<div class="tile"><div class="k">Estimated probability</div><div class="v">{p:.0%}</div></div>'
            f'<div class="tile"><div class="k">Alert threshold</div><div class="v">{T90:.0%}</div></div>'
            f'<div class="tile"><div class="k">Screening result</div>'
            f'<div class="v" style="color:{"#FB7185" if flag else "#34D399"}">{"Alert" if flag else "Below alert"}</div></div>'
            f'</div>'
            f'<div class="outcome {"alert" if flag else "ok"}"><span class="dot"></span><span>{msg}</span></div>'
            f'</div>', unsafe_allow_html=True)
        if res["contrib"] is not None:
            st.markdown(
                f'<div class="card"><h3>What drove this estimate</h3>'
                f'<div class="muted">Contribution of each input to this patient\'s result</div>'
                f'<div style="margin-top:8px">{factors_html(res["contrib"], res["vals"])}</div>'
                f'<div class="legend"><span><i style="background:#FB7185"></i>Raises estimated risk</span>'
                f'<span><i style="background:#38BDF8"></i>Lowers estimated risk</span></div></div>',
                unsafe_allow_html=True)
        else:
            st.caption("The factor breakdown is unavailable for this run.")

    with st.expander("About this model"):
        st.write(f"Trained on **{len(df)} patients** from the Cleveland, Hungarian, Switzerland and VA "
                 f"cohorts, using only the measurements available at every site: "
                 f"**{', '.join(SHORT.get(f, f) for f in COMMON)}**. "
                 "Pipeline: median imputation, standardisation, SMOTE, XGBoost, sigmoid calibration. "
                 f"The alert level of {T90:.0%} is the cut-off that detected about 90% of disease cases "
                 "in cross-validation, at the cost of more false alarms.")

st.markdown(
    '<div class="footer"><b>Research prototype, not a medical device.</b> Built on the UCI Heart Disease '
    'dataset, a small and dated sample. Estimates must not be used for diagnosis or treatment decisions. '
    'Always consult a qualified clinician.</div>', unsafe_allow_html=True)
