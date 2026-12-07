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

st.set_page_config(page_title="Heart Disease Risk Demo", page_icon="❤️", layout="centered")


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
st.title("❤️ Heart Disease Risk Demo")
st.caption("Educational project built on the UCI Heart Disease dataset (4 hospitals pooled). "
           "**Not medical advice and not a diagnostic tool.**")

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
    "thalach": "Maximum heart rate achieved", "exang": "Exercise-induced angina",
    "oldpeak": "ST depression (exercise vs rest)", "slope": "ST slope", "ca": "Major vessels (0-3)", "thal": "Thalassemia",
}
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

st.subheader("Patient details")
vals = {}
cols = st.columns(2)
for i, f in enumerate(COMMON):
    with cols[i % 2]:
        if f in CHOICES:
            vals[f] = CHOICES[f][st.selectbox(LABELS[f], list(CHOICES[f]), key=f)]
        else:
            lo, hi, de, step = NUMERIC[f]
            vals[f] = st.slider(LABELS[f], lo, hi, de, step, key=f)

if st.button("Estimate risk", type="primary", use_container_width=True):
    x = pd.DataFrame([vals])[COMMON]
    p = float(model.predict_proba(x)[0, 1])
    st.subheader("Result")
    c1, c2 = st.columns(2)
    c1.metric("Estimated probability of heart disease", f"{p:.0%}")
    flag = p >= T90
    c2.metric("High-sensitivity screen", "ALERT" if flag else "Below alert level",
              help=f"Alert threshold {T90:.2f} catches about 90% of disease cases in cross-validation, "
                   "at the cost of more false alarms.")
    st.progress(min(max(p, 0.0), 1.0))
    if flag:
        st.warning("This profile is above the screening alert level. In real life this would "
                   "mean 'worth a proper medical check', not a diagnosis.")
    else:
        st.success("This profile is below the screening alert level. This does not rule out heart disease.")

    # which inputs pushed the estimate up or down (SHAP on the un-calibrated copy)
    try:
        import shap
        import matplotlib.pyplot as plt
        xt = plain_pipe.named_steps["scaler"].transform(plain_pipe.named_steps["imputer"].transform(x))
        sv = shap.TreeExplainer(plain_pipe.named_steps["clf"]).shap_values(xt)[0]
        contrib = pd.Series(sv, index=COMMON).sort_values()
        fig, ax = plt.subplots(figsize=(6, 3.2))
        ax.barh(contrib.index, contrib.values,
                color=["#3b82f6" if v < 0 else "#ef4444" for v in contrib.values])
        ax.axvline(0, color="k", lw=0.8)
        ax.set_xlabel("Effect on risk (red = raises, blue = lowers)")
        plt.tight_layout()
        st.pyplot(fig)
    except Exception as e:  # explanations are optional
        st.caption(f"(Explanation chart unavailable: {e})")

with st.expander("About this model"):
    st.write(f"Trained on **{len(df)} patients** from Cleveland, Hungarian, Switzerland and VA data "
             f"using only the features available at every hospital: **{', '.join(COMMON)}**. "
             "Pipeline: median imputation, standardisation, SMOTE, XGBoost, sigmoid calibration. "
             "Small, older dataset: results do not generalise to real patients.")
