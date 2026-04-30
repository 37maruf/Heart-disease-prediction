import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os
import requests

# ── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #0f1117; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1f2e 0%, #16213e 100%);
        border-right: 1px solid #2d3561;
    }

    /* Title card */
    .title-card {
        background: linear-gradient(135deg, #1a1f2e 0%, #16213e 50%, #0f3460 100%);
        border: 1px solid #e94560;
        border-radius: 16px;
        padding: 2rem 2.5rem;
        margin-bottom: 2rem;
        text-align: center;
    }
    .title-card h1 {
        font-size: 2.4rem;
        font-weight: 800;
        color: #ffffff;
        margin: 0 0 0.5rem 0;
        letter-spacing: -0.5px;
    }
    .title-card p {
        color: #a0aec0;
        font-size: 1rem;
        margin: 0;
        line-height: 1.6;
    }
    .title-card .accent { color: #e94560; }

    /* Result boxes */
    .result-low {
        background: linear-gradient(135deg, #0d2137, #0d3b2f);
        border: 2px solid #38a169;
        border-radius: 12px;
        padding: 1.8rem;
        text-align: center;
    }
    .result-high {
        background: linear-gradient(135deg, #2d1b1b, #3b1a1a);
        border: 2px solid #e94560;
        border-radius: 12px;
        padding: 1.8rem;
        text-align: center;
    }
    .result-title { font-size: 1.6rem; font-weight: 700; margin-bottom: 0.4rem; }
    .result-sub   { font-size: 0.9rem; color: #a0aec0; }

    /* Info cards */
    .info-card {
        background: #1a1f2e;
        border: 1px solid #2d3561;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
        font-size: 0.85rem;
        color: #a0aec0;
        line-height: 1.5;
    }

    /* Section headers inside sidebar */
    .sidebar-section {
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        color: #e94560;
        margin: 1.2rem 0 0.4rem 0;
    }

    /* Hide Streamlit branding */
    #MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Google Drive Download Helper ──────────────────────────────────────────────
def download_from_gdrive(file_id: str, dest_path: str) -> None:
    """Download a file from Google Drive using its file ID."""
    URL = "https://drive.google.com/uc"
    session = requests.Session()

    # First request — may get a virus-scan warning for large files
    response = session.get(URL, params={"id": file_id, "export": "download"}, stream=True)

    # Check for the confirmation token (large-file warning page)
    token = None
    for key, value in response.cookies.items():
        if key.startswith("download_warning"):
            token = value
            break

    if token:
        response = session.get(
            URL,
            params={"id": file_id, "export": "download", "confirm": token},
            stream=True,
        )

    # Write to disk
    with open(dest_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=32768):
            if chunk:
                f.write(chunk)


# ── Model Loading ─────────────────────────────────────────────────────────────
# Google Drive File IDs
GDRIVE_MODEL_ID  = "165yLwuAcdOqLVSIz342u2YUq7VgUQQ_7"
GDRIVE_SCALER_ID = "1Le3Zrl-GsmySQ_O0GmPfz7eVIJ75Nmo_"

MODEL_PATH  = "heart_model.pkl"
SCALER_PATH = "scaler.pkl"


@st.cache_resource(show_spinner="Loading prediction model…")
def load_artifacts():
    """Download models from Google Drive (if needed) and load them."""
    errors = []

    # ── Download model ────────────────────────────────────────────────────────
    if not os.path.exists(MODEL_PATH):
        try:
            with st.spinner("⬇️ Downloading heart_model.pkl from Google Drive…"):
                download_from_gdrive(GDRIVE_MODEL_ID, MODEL_PATH)
        except Exception as exc:
            errors.append(f"❌ **Failed to download model:** {exc}")

    # ── Download scaler ───────────────────────────────────────────────────────
    if not os.path.exists(SCALER_PATH):
        try:
            with st.spinner("⬇️ Downloading scaler.pkl from Google Drive…"):
                download_from_gdrive(GDRIVE_SCALER_ID, SCALER_PATH)
        except Exception as exc:
            errors.append(f"❌ **Failed to download scaler:** {exc}")

    if errors:
        return None, None, errors

    # ── Load from disk ────────────────────────────────────────────────────────
    try:
        model  = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        return model, scaler, []
    except Exception as exc:
        return None, None, [f"❌ **Failed to load artifacts:** {exc}"]


model, scaler, load_errors = load_artifacts()


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="title-card">
    <h1>🫀 Heart Disease <span class="accent">Predictor</span></h1>
    <p>
        An AI-powered clinical decision support tool using a <strong>Voting Classifier</strong>
        ensemble (Random Forest · Extra Trees · HistGradientBoosting · GradientBoosting · XGBoost).<br>
        Fill in the patient's parameters in the sidebar and press <strong>Predict</strong>.
    </p>
</div>
""", unsafe_allow_html=True)

# Show loading errors prominently
if load_errors:
    for err in load_errors:
        st.error(err)
    st.info(
        "Make sure both Google Drive files are shared as **Anyone with the link**, "
        "then restart the app."
    )
    st.stop()


# ── Sidebar – Patient Input Form ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🩺 Patient Parameters")
    st.markdown("---")

    # ── Demographics ──────────────────────────────────────────────────────────
    st.markdown('<p class="sidebar-section">Demographics</p>', unsafe_allow_html=True)

    age = st.slider("Age (years)", min_value=20, max_value=80, value=50, step=1)

    sex_label = st.radio("Sex", options=["Male", "Female"], horizontal=True)
    sex = 1 if sex_label == "Male" else 0

    # ── Cardiac Parameters ────────────────────────────────────────────────────
    st.markdown('<p class="sidebar-section">Cardiac Parameters</p>', unsafe_allow_html=True)

    cp_map = {
        "1 – Typical Angina":    1,
        "2 – Atypical Angina":   2,
        "3 – Non-anginal Pain":  3,
        "4 – Asymptomatic":      4,
    }
    cp_label = st.selectbox("Chest Pain Type", list(cp_map.keys()))
    cp = cp_map[cp_label]

    trestbps = st.slider(
        "Resting Blood Pressure (mmHg)", min_value=80, max_value=200, value=120, step=1
    )

    chol = st.slider(
        "Cholesterol (mg/dl)", min_value=100, max_value=600, value=200, step=1
    )

    fbs_label = st.radio(
        "Fasting Blood Sugar > 120 mg/dl?", options=["Yes", "No"], horizontal=True
    )
    fbs = 1 if fbs_label == "Yes" else 0

    # ── ECG & Exercise ────────────────────────────────────────────────────────
    st.markdown('<p class="sidebar-section">ECG & Exercise</p>', unsafe_allow_html=True)

    ecg_map = {
        "0 – Normal":                        0,
        "1 – ST-T Wave Abnormality":         1,
        "2 – Left Ventricular Hypertrophy":  2,
    }
    ecg_label = st.selectbox("Resting ECG", list(ecg_map.keys()))
    restecg = ecg_map[ecg_label]

    thalach = st.slider(
        "Max Heart Rate Achieved", min_value=60, max_value=220, value=150, step=1
    )

    exang_label = st.radio(
        "Exercise-Induced Angina?", options=["Yes", "No"], horizontal=True
    )
    exang = 1 if exang_label == "Yes" else 0

    oldpeak = st.slider(
        "Oldpeak (ST Depression)", min_value=0.0, max_value=7.0, value=1.0, step=0.1
    )

    slope_map = {
        "1 – Upsloping":   1,
        "2 – Flat":        2,
        "3 – Downsloping": 3,
        "0 – Other":       0,
    }
    slope_label = st.selectbox("ST Slope", list(slope_map.keys()))
    slope = slope_map[slope_label]

    st.markdown("---")
    predict_btn = st.button("🔍 Predict", use_container_width=True, type="primary")


# ── Main Panel ────────────────────────────────────────────────────────────────
col_info, col_result = st.columns([1, 1.4], gap="large")

with col_info:
    st.markdown("#### 📋 Patient Summary")
    summary = {
        "Age":                    f"{age} yrs",
        "Sex":                    sex_label,
        "Chest Pain Type":        cp_label.split("–")[-1].strip(),
        "Resting BP":             f"{trestbps} mmHg",
        "Cholesterol":            f"{chol} mg/dl",
        "Fasting Blood Sugar":    fbs_label,
        "Resting ECG":            ecg_label.split("–")[-1].strip(),
        "Max Heart Rate":         f"{thalach} bpm",
        "Exercise Angina":        exang_label,
        "Oldpeak":                f"{oldpeak:.1f}",
        "ST Slope":               slope_label.split("–")[-1].strip(),
    }
    for key, val in summary.items():
        st.markdown(
            f'<div class="info-card"><strong>{key}:</strong>&nbsp; {val}</div>',
            unsafe_allow_html=True,
        )

with col_result:
    st.markdown("#### 🧠 Prediction Result")

    if not predict_btn:
        st.info("👈 Fill in the patient parameters and click **Predict** to see the result.")
    else:
        # ── Build input array ─────────────────────────────────────────────────
        feature_names = [
            "age", "sex", "cp", "trestbps", "chol",
            "fbs", "restecg", "thalach", "exang", "oldpeak", "slope",
        ]
        raw_values = [age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope]
        input_df   = pd.DataFrame([raw_values], columns=feature_names)

        # ── Scale & predict ───────────────────────────────────────────────────
        try:
            input_scaled = scaler.transform(input_df)
        except Exception as exc:
            st.error(f"Scaling error: {exc}")
            st.stop()

        try:
            prediction = model.predict(input_scaled)[0]
        except Exception as exc:
            st.error(f"Prediction error: {exc}")
            st.stop()

        # ── Probability ───────────────────────────────────────────────────────
        prob_disease = None
        if hasattr(model, "predict_proba"):
            try:
                proba        = model.predict_proba(input_scaled)[0]
                prob_disease = float(proba[1])
            except Exception:
                pass

        # ── Display result ────────────────────────────────────────────────────
        if prediction == 0:
            st.markdown(
                '<div class="result-low">'
                '<div class="result-title" style="color:#38a169;">✅ Low Risk</div>'
                '<div class="result-sub">No significant indicators of heart disease detected.</div>'
                '</div>',
                unsafe_allow_html=True,
            )
            st.success("Low Risk of Heart Disease")
        else:
            st.markdown(
                '<div class="result-high">'
                '<div class="result-title" style="color:#e94560;">⚠️ High Risk</div>'
                '<div class="result-sub">Indicators suggest a high likelihood of heart disease.</div>'
                '</div>',
                unsafe_allow_html=True,
            )
            st.error("High Risk of Heart Disease")

        # ── Probability display ───────────────────────────────────────────────
        if prob_disease is not None:
            st.markdown("---")
            st.markdown("**Probability of Heart Disease**")
            col_a, col_b = st.columns([3, 1])
            with col_a:
                st.progress(prob_disease)
            with col_b:
                st.markdown(
                    f"<div style='text-align:center;font-size:1.1rem;font-weight:700;"
                    f"color:{'#e94560' if prob_disease > 0.5 else '#38a169'}'>"
                    f"{prob_disease * 100:.1f}%</div>",
                    unsafe_allow_html=True,
                )

            # Confidence metrics
            st.markdown("---")
            m1, m2, m3 = st.columns(3)
            m1.metric("Disease Prob.",   f"{prob_disease * 100:.1f}%")
            m2.metric("Healthy Prob.",   f"{(1 - prob_disease) * 100:.1f}%")
            m3.metric("Prediction",      "High Risk" if prediction == 1 else "Low Risk")

        # ── Disclaimer ────────────────────────────────────────────────────────
        st.markdown("---")
        st.caption(
            "⚠️ **Disclaimer:** This tool is for research and educational purposes only. "
            "It is **not** a substitute for professional medical advice, diagnosis, or treatment. "
            "Always consult a qualified healthcare provider."
        )
