import streamlit as st
import pandas as pd
import joblib

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="ONCOSCAN · Breast Cancer Prediction",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =========================================================
# CACHED MODEL LOADING
# (cache_resource -> loaded once per process, never re-read
# from disk on every rerun -> this is the #1 lag source in
# most streamlit ML apps)
# =========================================================


@st.cache_resource(show_spinner=False)
def load_pipeline():
    model = joblib.load("breast_cancer_random_forest_model.pkl")
    scaler = joblib.load("breast_cancer_scaler.pkl")
    selector = joblib.load("breast_cancer_feature_selector.pkl")
    return model, scaler, selector


model, scaler, selector = load_pipeline()

# =========================================================
# DESIGN SYSTEM
# ---------------------------------------------------------
# Palette   : deep clinical-void navy (#080B12) as canvas,
#             glass panels in translucent slate, a signal
#             cyan (#3DF2E4) for the "live scan" state and
#             a violet counter-accent (#8B7CFF) so the UI
#             reads as an instrument, not a form.
# Type      : "Space Grotesk" for display / data readouts
#             (has a technical, geometric character that
#             suits a diagnostic instrument), "Inter" for
#             body/labels, "JetBrains Mono" for the numeric
#             score readout so it reads like a sensor value.
# Signature : a horizontal "scan line" that sweeps the hero
#             on load, and a radial probability gauge in the
#             result panel instead of a generic metric card.
# =========================================================

GLASS_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@500;700&display=swap');

:root{
    --void:#080b12;
    --panel: rgba(18, 24, 38, 0.55);
    --panel-border: rgba(120, 150, 200, 0.14);
    --cyan:#3df2e4;
    --violet:#8b7cff;
    --text:#e7edf5;
    --muted:#8592a6;
    --danger:#ff5d7a;
    --success:#35e6a0;
}

/* ---------- canvas ---------- */
html, body, [data-testid="stAppViewContainer"]{
    background:
        radial-gradient(circle at 12% -10%, rgba(139,124,255,0.16), transparent 45%),
        radial-gradient(circle at 90% 0%, rgba(61,242,228,0.10), transparent 40%),
        var(--void) !important;
    color: var(--text);
    font-family: 'Inter', sans-serif;
}
[data-testid="stHeader"]{ background: transparent; }
#MainMenu, footer { visibility: hidden; }

.block-container{
    padding-top: 1.4rem;
    padding-bottom: 3rem;
    max-width: 1180px;
}

h1,h2,h3,h4 { font-family: 'Space Grotesk', sans-serif !important; letter-spacing: -0.01em; }

/* ---------- hero ---------- */
.hero{
    position: relative;
    overflow: hidden;
    border-radius: 20px;
    padding: 34px 38px;
    margin-bottom: 28px;
    background: linear-gradient(135deg, rgba(139,124,255,0.14), rgba(61,242,228,0.06));
    border: 1px solid var(--panel-border);
}
.hero::after{
    content:"";
    position:absolute; top:0; left:-40%; width:40%; height:100%;
    background: linear-gradient(90deg, transparent, rgba(61,242,228,0.16), transparent);
    animation: sweep 5s ease-in-out infinite;
}
@keyframes sweep{
    0%   { left:-40%; }
    50%  { left:110%; }
    100% { left:110%; }
}
.hero-eyebrow{
    display:inline-flex; align-items:center; gap:8px;
    font-family:'JetBrains Mono', monospace; font-size:12px;
    color: var(--cyan); letter-spacing: 0.12em; text-transform: uppercase;
    margin-bottom: 10px;
}
.hero-dot{ width:7px; height:7px; border-radius:50%; background: var(--cyan);
    box-shadow: 0 0 10px var(--cyan); }
.hero h1{ font-size: 34px; margin: 0 0 8px 0; color:#fff; }
.hero p{ color: var(--muted); font-size: 15px; max-width: 640px; margin:0; }

/* ---------- section headers ---------- */
.sec-head{ display:flex; align-items:baseline; gap:12px; margin: 6px 0 14px 0; }
.sec-num{
    font-family:'JetBrains Mono', monospace; font-size: 13px; color: var(--violet);
    border: 1px solid rgba(139,124,255,0.35); border-radius: 6px;
    padding: 2px 8px;
}
.sec-title{ font-size: 18px; font-weight: 600; color: var(--text); }

/* ---------- glass panels (native bordered containers) ---------- */
div[data-testid="stVerticalBlockBorderWrapper"] > div{
    background: var(--panel) !important;
    backdrop-filter: blur(18px) saturate(140%);
    -webkit-backdrop-filter: blur(18px) saturate(140%);
    border: 1px solid var(--panel-border) !important;
    border-radius: 16px !important;
    padding: 22px 24px !important;
    margin-bottom: 18px;
}

/* ---------- inputs ---------- */
[data-testid="stNumberInput"] input,
[data-testid="stSelectbox"] div[data-baseweb="select"] > div{
    background: rgba(255,255,255,0.03) !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    border-radius: 10px !important;
    color: var(--text) !important;
}
[data-testid="stNumberInput"] input:focus{
    border-color: var(--cyan) !important;
    box-shadow: 0 0 0 1px var(--cyan) !important;
}
label, .stMarkdown p { color: var(--muted) !important; font-size: 13.5px !important; }

/* ---------- submit button ---------- */
.stFormSubmitButton button{
    background: linear-gradient(120deg, var(--cyan), var(--violet)) !important;
    color: #06070c !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 12px 0 !important;
    letter-spacing: 0.02em;
    box-shadow: 0 8px 30px rgba(61,242,228,0.18);
    transition: transform 120ms ease, box-shadow 120ms ease;
}
.stFormSubmitButton button:hover{
    transform: translateY(-1px);
    box-shadow: 0 10px 34px rgba(139,124,255,0.30);
}

/* ---------- result ---------- */
.result-wrap{ display:flex; gap:22px; align-items:stretch; flex-wrap: wrap; }
.verdict-card{
    flex: 1 1 260px;
    border-radius: 18px; padding: 26px;
    border: 1px solid var(--panel-border);
    backdrop-filter: blur(18px);
}
.verdict-card.benign{ background: rgba(53,230,160,0.08); border-color: rgba(53,230,160,0.35); }
.verdict-card.malignant{ background: rgba(255,93,122,0.08); border-color: rgba(255,93,122,0.35); }
.verdict-label{ font-family:'JetBrains Mono', monospace; font-size:12px; letter-spacing:0.12em;
    text-transform: uppercase; color: var(--muted); margin-bottom:6px; }
.verdict-value{ font-family:'Space Grotesk', sans-serif; font-size: 30px; font-weight: 700; }
.verdict-value.benign{ color: var(--success); }
.verdict-value.malignant{ color: var(--danger); }

.gauge-card{
    flex: 1 1 220px;
    border-radius: 18px; padding: 26px;
    border: 1px solid var(--panel-border);
    background: rgba(139,124,255,0.06);
    backdrop-filter: blur(18px);
    display:flex; flex-direction:column; justify-content:center; align-items:center;
}
.gauge-num{ font-family:'JetBrains Mono', monospace; font-size: 40px; font-weight:700; color:#fff; }
.gauge-track{ width:100%; height:8px; border-radius:6px; background: rgba(255,255,255,0.07); margin-top:14px; overflow:hidden; }
.gauge-fill{ height:100%; border-radius:6px; background: linear-gradient(90deg, var(--cyan), var(--violet));
    transition: width 500ms cubic-bezier(.2,.8,.2,1); }
.gauge-caption{ margin-top:10px; font-size:12px; color: var(--muted); letter-spacing:0.06em; text-transform:uppercase; }

.disclaimer{
    margin-top: 18px; font-size: 13px; color: var(--muted);
    border-left: 2px solid var(--violet); padding-left: 12px;
}
</style>
"""

st.markdown(GLASS_CSS, unsafe_allow_html=True)

# =========================================================
# HERO
# =========================================================

st.markdown(
    """
    <div class="hero">
        <div class="hero-eyebrow"><span class="hero-dot"></span>MODEL ONLINE · RANDOM FOREST</div>
        <h1>ONCOSCAN — Breast Cancer Prediction</h1>
        <p>Enter patient, clinical and cytological measurements below. The model scores
        malignancy risk from a single consolidated pass — nothing is sent anywhere.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.warning("Research prototype trained on synthetic data. Not a medical diagnostic tool.")


def section_head(number: str, title: str):
    st.markdown(
        f"""<div class="sec-head"><span class="sec-num">{number}</span>
        <span class="sec-title">{title}</span></div>""",
        unsafe_allow_html=True,
    )


def yes_no(value: str) -> int:
    return 1 if value == "Yes" else 0


# =========================================================
# FORM
# All inputs live inside a single st.form so Streamlit does
# NOT rerun the script on every keystroke / toggle — only
# once, when "Run Prediction" is pressed. This is what makes
# a 30-field clinical form feel instant instead of laggy.
# =========================================================

with st.form("patient_form", border=False):

    with st.container(border=True):
        section_head("01", "Patient Information")
        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.number_input("Age", min_value=1, max_value=120, value=55)
        with col2:
            gender = st.selectbox("Gender", ["Female", "Male"])
        with col3:
            bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=27.5)

    with st.container(border=True):
        section_head("02", "Vital & Laboratory Information")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            systolic_bp = st.number_input("Systolic BP (mmHg)", value=130)
        with col2:
            diastolic_bp = st.number_input("Diastolic BP (mmHg)", value=82)
        with col3:
            cholesterol = st.number_input("Cholesterol (mg/dL)", value=210)
        with col4:
            glucose = st.number_input("Glucose (mg/dL)", value=100)

    with st.container(border=True):
        section_head("03", "Medical History")
        col1, col2, col3 = st.columns(3)
        with col1:
            family_history = st.selectbox("Family History of Breast Cancer", ["No", "Yes"])
        with col2:
            smoking = st.selectbox("Smoking", ["No", "Yes"])
        with col3:
            alcohol_use = st.selectbox("Alcohol Use", ["No", "Yes"])

        col1, col2, col3 = st.columns(3)
        with col1:
            menopause = st.selectbox("Menopause", ["No", "Yes"])
        with col2:
            hormonal_therapy = st.selectbox("Hormonal Therapy", ["No", "Yes"])
        with col3:
            previous_benign = st.selectbox("Previous Benign Breast Disease", ["No", "Yes"])

    with st.container(border=True):
        section_head("04", "Breast Clinical Features")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            breast_lump = st.selectbox("Breast Lump", ["No", "Yes"])
        with col2:
            breast_pain = st.selectbox("Breast Pain", ["No", "Yes"])
        with col3:
            nipple_discharge = st.selectbox("Nipple Discharge", ["No", "Yes"])
        with col4:
            skin_changes = st.selectbox("Skin Changes", ["No", "Yes"])

    with st.container(border=True):
        section_head("05", "Tumor & Imaging Features")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            axillary_nodes = st.number_input("Axillary Lymph Nodes", min_value=0.0, value=2.0)
        with col2:
            tumor_size = st.number_input("Tumor Size (mm)", min_value=0.0, value=24.0)
        with col3:
            birads = st.number_input("BI-RADS Score", min_value=1, max_value=5, value=4)
        with col4:
            ultrasound = st.number_input("Ultrasound Irregularity", min_value=0.0, max_value=1.0, value=0.75)

        mammographic_density = st.number_input(
            "Mammographic Density Score", min_value=0.0, max_value=1.0, value=0.50
        )

    with st.container(border=True):
        section_head("06", "Tumor Cell / Nucleus Features")
        col1, col2, col3, col4, col5 = st.columns(5)
        with col1:
            radius = st.number_input("Nucleus Radius", value=17.0)
        with col2:
            perimeter = st.number_input("Nucleus Perimeter", value=110.0)
        with col3:
            area = st.number_input("Nucleus Area", value=700.0)
        with col4:
            texture = st.number_input("Nucleus Texture", value=23.0)
        with col5:
            smoothness = st.number_input("Nucleus Smoothness", value=0.105)

        col1, col2, col3, col4, col5 = st.columns(5)
        with col1:
            compactness = st.number_input("Nucleus Compactness", value=0.18)
        with col2:
            concavity = st.number_input("Nucleus Concavity", value=0.15)
        with col3:
            concave_points = st.number_input("Nucleus Concave Points", value=0.08)
        with col4:
            symmetry = st.number_input("Nucleus Symmetry", value=0.20)
        with col5:
            fractal_dimension = st.number_input("Nucleus Fractal Dimension", value=0.064)

    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    predict_button = st.form_submit_button("🔍  RUN PREDICTION", use_container_width=True)

# =========================================================
# PREDICTION
# =========================================================

if predict_button:

    patient = pd.DataFrame(
        {
            "Age_years": [age],
            "Gender": [0 if gender == "Female" else 1],
            "Systolic_BP_mmHg": [systolic_bp],
            "Diastolic_BP_mmHg": [diastolic_bp],
            "Cholesterol_mg_dL": [cholesterol],
            "Glucose_mg_dL": [glucose],
            "BMI_kg_m2": [bmi],
            "Family_History_Breast_Cancer": [yes_no(family_history)],
            "Smoking": [yes_no(smoking)],
            "Alcohol_Use": [yes_no(alcohol_use)],
            "Menopause": [yes_no(menopause)],
            "Hormonal_Therapy": [yes_no(hormonal_therapy)],
            "Previous_Benign_Breast_Disease": [yes_no(previous_benign)],
            "Breast_Lump": [yes_no(breast_lump)],
            "Breast_Pain": [yes_no(breast_pain)],
            "Nipple_Discharge": [yes_no(nipple_discharge)],
            "Skin_Changes": [yes_no(skin_changes)],
            "Axillary_Lymph_Nodes": [axillary_nodes],
            "Tumor_Size_mm": [tumor_size],
            "BI_RADS": [birads],
            "Ultrasound_Irregularity_Score": [ultrasound],
            "Mammographic_Density_Score": [mammographic_density],
            "Nucleus_Radius": [radius],
            "Nucleus_Perimeter": [perimeter],
            "Nucleus_Area": [area],
            "Nucleus_Texture": [texture],
            "Nucleus_Smoothness": [smoothness],
            "Nucleus_Compactness": [compactness],
            "Nucleus_Concavity": [concavity],
            "Nucleus_Concave_Points": [concave_points],
            "Nucleus_Symmetry": [symmetry],
            "Nucleus_Fractal_Dimension": [fractal_dimension],
        }
    )

    patient_scaled = scaler.transform(patient)
    patient_selected = selector.transform(patient_scaled)

    prediction = model.predict(patient_selected)
    probability = model.predict_proba(patient_selected)[0][1]

    is_malignant = prediction[0] == 1
    verdict_class = "malignant" if is_malignant else "benign"
    verdict_text = "MALIGNANT" if is_malignant else "BENIGN"
    pct = probability * 100

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    section_head("07", "Prediction Result")

    st.markdown(
        f"""
        <div class="result-wrap">
            <div class="verdict-card {verdict_class}">
                <div class="verdict-label">Model Verdict</div>
                <div class="verdict-value {verdict_class}">{verdict_text}</div>
            </div>
            <div class="gauge-card">
                <div class="gauge-num">{pct:.1f}%</div>
                <div class="gauge-track"><div class="gauge-fill" style="width:{pct:.1f}%;"></div></div>
                <div class="gauge-caption">Malignancy score</div>
            </div>
        </div>
        <div class="disclaimer">
            This result is generated by a trained machine-learning model on synthetic data
            and should not be interpreted as a clinical diagnosis.
        </div>
        """,
        unsafe_allow_html=True,
    )