"""
AI Heart Disease Prediction System
-----------------------------------
A multi-page Streamlit dashboard that predicts heart disease risk using a
trained scikit-learn ensemble model, and helps the user locate nearby
hospitals on an interactive map.

Pages: Home | Prediction | Hospital Map | About

Run with:
    streamlit run app.py
"""

import os
import math
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Optional / third-party imports handled defensively so the app never crashes
# on import errors -- instead we show a friendly message in the UI.
# ----------------------------------------------------------------------------
JOBLIB_OK = True
try:
    import joblib
except Exception:
    JOBLIB_OK = False

XGBOOST_OK = True
try:
    import xgboost  # noqa: F401  (needed so joblib can unpickle the XGB estimator)
except Exception:
    XGBOOST_OK = False

SKLEARN_OK = True
try:
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
except Exception:
    SKLEARN_OK = False

FOLIUM_OK = True
try:
    import folium
    from streamlit_folium import st_folium
except Exception:
    FOLIUM_OK = False

REQUESTS_OK = True
try:
    import requests
except Exception:
    REQUESTS_OK = False


# ==============================================================================
# PAGE CONFIG
# ==============================================================================
st.set_page_config(
    page_title="AI Heart Disease Prediction System",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(APP_DIR, "heart_model.pkl")
DATA_PATH = os.path.join(APP_DIR, "Heart.csv")

DEVELOPER_NAME = "Developed by: Your Name Here"  # <-- replace with your actual name

# Columns expected by the trained model, in the exact order used at training
# time (Age, Sex, RestBP, Chol, Fbs, RestECG, MaxHR, ExAng, Oldpeak, Slope, Ca,
# then one-hot dummies for ChestPain / Thal with the first category dropped).
MODEL_COLUMNS = [
    "Age", "Sex", "RestBP", "Chol", "Fbs", "RestECG", "MaxHR", "ExAng",
    "Oldpeak", "Slope", "Ca",
    "ChestPain_nonanginal", "ChestPain_nontypical", "ChestPain_typical",
    "Thal_normal", "Thal_reversable",
]

CHEST_PAIN_OPTIONS = {
    "Typical Angina": "typical",
    "Atypical Angina": "nontypical",
    "Non-anginal Pain": "nonanginal",
    "Asymptomatic": "asymptomatic",
}

THAL_OPTIONS = {
    "Normal": "normal",
    "Fixed Defect": "fixed",
    "Reversible Defect": "reversable",
}

RESTECG_OPTIONS = {
    "Normal": 0,
    "ST-T Wave Abnormality": 1,
    "Left Ventricular Hypertrophy": 2,
}

SLOPE_OPTIONS = {
    "Upsloping": 1,
    "Flat": 2,
    "Downsloping": 3,
}

# Famous / major hospitals shown on the Hospital Map page as reference points,
# in addition to whatever live results come back for the searched location.
FAMOUS_HOSPITALS = [
    {"name": "All India Institute of Medical Sciences (AIIMS), Delhi", "city": "New Delhi, India", "lat": 28.5672, "lon": 77.2100},
    {"name": "Post Graduate Institute of Medical Education & Research (PGIMER)", "city": "Chandigarh, India", "lat": 30.7649, "lon": 76.7764},
    {"name": "Christian Medical College (CMC), Vellore", "city": "Vellore, India", "lat": 12.9244, "lon": 79.1354},
    {"name": "Fortis Escorts Heart Institute", "city": "New Delhi, India", "lat": 28.5623, "lon": 77.2853},
    {"name": "Cleveland Clinic", "city": "Cleveland, Ohio, USA", "lat": 41.5027, "lon": -81.6209},
    {"name": "Mayo Clinic", "city": "Rochester, Minnesota, USA", "lat": 44.0225, "lon": -92.4669},
    {"name": "Johns Hopkins Hospital", "city": "Baltimore, Maryland, USA", "lat": 39.2971, "lon": -76.5929},
]


# ==============================================================================
# SESSION STATE DEFAULTS
# ==============================================================================
defaults = {
    "theme": "Dark",
    "page": "Home",
    "patient_name": "",
    "patient_id": "",
    "prediction_made": False,
    "prediction_label": None,
    "prediction_proba": None,
    "hospital_results": None,
    "hospital_is_demo": False,
    "hospital_center": None,
    # patient inputs (kept in session_state so the sidebar summary can react)
    "age": 52, "sex": "Male", "chest_pain": "Typical Angina", "restbp": 130,
    "chol": 240, "fbs": "No", "restecg": "Normal", "maxhr": 150,
    "exang": "No", "oldpeak": 1.0, "slope": "Flat", "ca": 0, "thal": "Normal",
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ==============================================================================
# THEME / CSS
# ==============================================================================
def inject_css(theme: str):
    if theme == "Dark":
        bg = "#0b1220"
        bg_secondary = "#111a2e"
        card_bg = "#151f38"
        text = "#e6ebf5"
        subtext = "#9aa8c2"
        accent = "#ff5c7a"
        accent2 = "#3fd0c9"
        border = "#233150"
    else:
        bg = "#f5f7fb"
        bg_secondary = "#ffffff"
        card_bg = "#ffffff"
        text = "#141a2b"
        subtext = "#5a6578"
        accent = "#e63950"
        accent2 = "#0f9b96"
        border = "#e3e8f2"

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {bg};
            color: {text};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {bg_secondary};
            border-right: 1px solid {border};
        }}
        h1, h2, h3, h4, h5, p, span, label, li {{
            color: {text} !important;
        }}
        .app-subtitle {{
            color: {subtext} !important;
            font-size: 1.05rem;
            margin-top: -0.6rem;
        }}
        .card {{
            background-color: {card_bg};
            border: 1px solid {border};
            border-radius: 16px;
            padding: 1.4rem 1.6rem;
            margin-bottom: 1.2rem;
        }}
        .section-title {{
            font-size: 1.35rem;
            font-weight: 700;
            margin-bottom: 0.2rem;
        }}
        .section-sub {{
            color: {subtext} !important;
            font-size: 0.92rem;
            margin-bottom: 1rem;
        }}
        .stButton>button {{
            border-radius: 12px;
            padding: 0.6rem 1.4rem;
            font-weight: 600;
            border: none;
            background: linear-gradient(135deg, {accent}, {accent2});
            color: white;
        }}
        .stButton>button:hover {{
            opacity: 0.9;
            color: white;
        }}
        div[data-baseweb="select"] > div, .stNumberInput input, .stTextInput input {{
            border-radius: 10px !important;
        }}
        /* Dropdown menu (the popover list of options) */
        div[data-baseweb="popover"] ul[role="listbox"] {{
            background-color: {card_bg} !important;
            border: 1px solid {border} !important;
        }}
        div[data-baseweb="popover"] li[role="option"] {{
            background-color: {card_bg} !important;
            color: {text} !important;
        }}
        div[data-baseweb="popover"] li[role="option"] * {{
            color: {text} !important;
        }}
        div[data-baseweb="popover"] li[role="option"]:hover,
        div[data-baseweb="popover"] li[aria-selected="true"] {{
            background-color: {bg} !important;
            color: {accent} !important;
        }}
        .pill {{
            display: inline-block;
            padding: 0.25rem 0.8rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            background-color: {bg_secondary};
            border: 1px solid {border};
            margin-right: 0.4rem;
        }}
        .hero {{
            background: linear-gradient(135deg, {card_bg}, {bg_secondary});
            border: 1px solid {border};
            border-radius: 20px;
            padding: 2.4rem 2rem;
            text-align: center;
            margin-bottom: 1.4rem;
        }}
        .feature-card {{
            background-color: {card_bg};
            border: 1px solid {border};
            border-radius: 16px;
            padding: 1.2rem;
            height: 100%;
        }}
        .dev-footer {{
            text-align: center;
            opacity: 0.75;
            font-size: 0.9rem;
            padding: 1.2rem 0 0.4rem 0;
            border-top: 1px solid {border};
            margin-top: 1.6rem;
        }}
        hr {{ border-color: {border}; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def developer_footer():
    st.markdown(
        f"<div class='dev-footer'>❤️ AI Heart Disease Prediction System &nbsp;·&nbsp; "
        f"<b>{DEVELOPER_NAME}</b> &nbsp;·&nbsp; Built with Streamlit</div>",
        unsafe_allow_html=True,
    )


# ==============================================================================
# MODEL / DATA LOADING (cached)
# ==============================================================================
@st.cache_resource(show_spinner=False)
def load_model():
    if not JOBLIB_OK:
        raise RuntimeError("The 'joblib' package is not installed.")
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at: {MODEL_PATH}")
    if not XGBOOST_OK:
        raise RuntimeError(
            "The 'xgboost' package is required to load this model but is not installed."
        )
    return joblib.load(MODEL_PATH)


@st.cache_resource(show_spinner=False)
def build_scaler():
    """
    Rebuilds the StandardScaler used at training time by replaying the exact
    preprocessing pipeline from the training notebook on Heart.csv. This is
    necessary because the fitted scaler itself was not exported alongside
    the model.
    """
    if not SKLEARN_OK:
        raise RuntimeError("scikit-learn is not installed.")
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Training data not found at: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=["Unnamed: 0"], errors="ignore")
    df.columns = df.columns.str.replace(" ", "_")
    df.replace("NA", np.nan, inplace=True)
    df["Ca"] = df["Ca"].fillna(df["Ca"].mean())

    X = df.drop(columns=["AHD"])
    X = pd.get_dummies(X, drop_first=True)
    # Ensure every expected model column exists, in the right order
    for col in MODEL_COLUMNS:
        if col not in X.columns:
            X[col] = 0
    X = X[MODEL_COLUMNS]

    X_train, _X_test, _y_train, _y_test = train_test_split(
        X, df["AHD"], test_size=0.2, random_state=42
    )
    scaler = StandardScaler()
    scaler.fit(X_train)
    return scaler


def build_feature_row(inputs: dict) -> pd.DataFrame:
    row = {
        "Age": inputs["age"],
        "Sex": 1 if inputs["sex"] == "Male" else 0,
        "RestBP": inputs["restbp"],
        "Chol": inputs["chol"],
        "Fbs": 1 if inputs["fbs"] == "Yes" else 0,
        "RestECG": RESTECG_OPTIONS[inputs["restecg"]],
        "MaxHR": inputs["maxhr"],
        "ExAng": 1 if inputs["exang"] == "Yes" else 0,
        "Oldpeak": inputs["oldpeak"],
        "Slope": SLOPE_OPTIONS[inputs["slope"]],
        "Ca": inputs["ca"],
        "ChestPain_nonanginal": 0,
        "ChestPain_nontypical": 0,
        "ChestPain_typical": 0,
        "Thal_normal": 0,
        "Thal_reversable": 0,
    }
    cp_raw = CHEST_PAIN_OPTIONS[inputs["chest_pain"]]
    if cp_raw == "nonanginal":
        row["ChestPain_nonanginal"] = 1
    elif cp_raw == "nontypical":
        row["ChestPain_nontypical"] = 1
    elif cp_raw == "typical":
        row["ChestPain_typical"] = 1
    # (asymptomatic -> all ChestPain dummies stay 0, the dropped baseline)

    thal_raw = THAL_OPTIONS[inputs["thal"]]
    if thal_raw == "normal":
        row["Thal_normal"] = 1
    elif thal_raw == "reversable":
        row["Thal_reversable"] = 1
    # (fixed -> all Thal dummies stay 0, the dropped baseline)

    return pd.DataFrame([row])[MODEL_COLUMNS]


# ==============================================================================
# HOSPITAL LOOKUP HELPERS
# ==============================================================================
def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


@st.cache_data(show_spinner=False, ttl=3600)
def geocode_location(place: str):
    """Geocode a free-text place name to (lat, lon, display_name) using Nominatim."""
    if not REQUESTS_OK:
        return None
    try:
        resp = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": place, "format": "json", "limit": 1},
            headers={"User-Agent": "ai-heart-disease-app/1.0"},
            timeout=8,
        )
        resp.raise_for_status()
        results = resp.json()
        if not results:
            return None
        r = results[0]
        return float(r["lat"]), float(r["lon"]), r.get("display_name", place)
    except Exception:
        return None


@st.cache_data(show_spinner=False, ttl=1800)
def fetch_nearby_hospitals(lat: float, lon: float, radius_m: int = 8000):
    """Query the Overpass API for real hospitals near a lat/lon. Returns a list of dicts."""
    if not REQUESTS_OK:
        return []
    query = f"""
    [out:json][timeout:20];
    (
      node["amenity"="hospital"](around:{radius_m},{lat},{lon});
      way["amenity"="hospital"](around:{radius_m},{lat},{lon});
    );
    out center 20;
    """
    try:
        resp = requests.post(
            "https://overpass-api.de/api/interpreter",
            data={"data": query},
            timeout=15,
        )
        resp.raise_for_status()
        elements = resp.json().get("elements", [])
    except Exception:
        return []

    hospitals = []
    for el in elements:
        tags = el.get("tags", {})
        name = tags.get("name")
        if not name:
            continue
        if "lat" in el and "lon" in el:
            h_lat, h_lon = el["lat"], el["lon"]
        elif "center" in el:
            h_lat, h_lon = el["center"]["lat"], el["center"]["lon"]
        else:
            continue

        addr_parts = [
            tags.get("addr:housenumber", ""),
            tags.get("addr:street", ""),
            tags.get("addr:city", ""),
        ]
        address = " ".join(p for p in addr_parts if p).strip()
        if not address:
            address = tags.get("addr:full", "Address not available")

        hospitals.append({
            "name": name,
            "address": address,
            "lat": h_lat,
            "lon": h_lon,
            "distance_km": round(haversine_km(lat, lon, h_lat, h_lon), 2),
            "phone": tags.get("phone", tags.get("contact:phone", "")),
            "famous": False,
        })

    hospitals.sort(key=lambda h: h["distance_km"])
    return hospitals[:15]


def demo_hospitals(lat: float, lon: float):
    """Clearly-labelled placeholder markers used only when live data is unavailable."""
    offsets = [(0.01, 0.01), (-0.015, 0.008), (0.005, -0.018), (-0.008, -0.012)]
    demo = []
    for i, (dlat, dlon) in enumerate(offsets, start=1):
        h_lat, h_lon = lat + dlat, lon + dlon
        demo.append({
            "name": f"Demo Hospital {i} (sample marker)",
            "address": "Address unavailable in demo mode",
            "lat": h_lat,
            "lon": h_lon,
            "distance_km": round(haversine_km(lat, lon, h_lat, h_lon), 2),
            "phone": "",
            "famous": False,
        })
    demo.sort(key=lambda h: h["distance_km"])
    return demo


def nearby_famous_hospitals(lat: float, lon: float, radius_km: float = 4000):
    """Return the curated famous-hospitals list annotated with distance from a point."""
    out = []
    for h in FAMOUS_HOSPITALS:
        d = haversine_km(lat, lon, h["lat"], h["lon"])
        if d <= radius_km:
            out.append({
                "name": h["name"],
                "address": h["city"],
                "lat": h["lat"],
                "lon": h["lon"],
                "distance_km": round(d, 1),
                "phone": "",
                "famous": True,
            })
    out.sort(key=lambda h: h["distance_km"])
    return out


# ==============================================================================
# SIDEBAR (shared across all pages)
# ==============================================================================
with st.sidebar:
    st.markdown("## ❤️ Navigation")
    page = st.radio(
        "Go to",
        ["🏠 Home", "🩺 Prediction", "🗺️ Hospital Map", "ℹ️ About"],
        index=["🏠 Home", "🩺 Prediction", "🗺️ Hospital Map", "ℹ️ About"].index(
            {"Home": "🏠 Home", "Prediction": "🩺 Prediction",
             "Hospital Map": "🗺️ Hospital Map", "About": "ℹ️ About"}[st.session_state.page]
        ),
        label_visibility="collapsed",
    )
    st.session_state.page = {
        "🏠 Home": "Home", "🩺 Prediction": "Prediction",
        "🗺️ Hospital Map": "Hospital Map", "ℹ️ About": "About",
    }[page]

    st.markdown("---")
    st.markdown("#### 🌓 Theme")
    theme_choice = st.radio(
        "Appearance", ["Dark", "Light"],
        index=0 if st.session_state.theme == "Dark" else 1,
        horizontal=True, label_visibility="collapsed",
    )
    st.session_state.theme = theme_choice

    st.markdown("---")
    st.markdown("#### 🧑‍⚕️ Patient Information")
    st.session_state.patient_name = st.text_input("Patient Name (optional)", value=st.session_state.patient_name)
    st.session_state.patient_id = st.text_input("Patient ID (optional)", value=st.session_state.patient_id)
    st.caption(f"Assessment date: {datetime.now().strftime('%d %b %Y')}")

    with st.expander("Current input summary", expanded=False):
        st.write(f"**Age:** {st.session_state.age}")
        st.write(f"**Sex:** {st.session_state.sex}")
        st.write(f"**Chest Pain Type:** {st.session_state.chest_pain}")
        st.write(f"**Resting BP:** {st.session_state.restbp} mm Hg")
        st.write(f"**Cholesterol:** {st.session_state.chol} mg/dl")
        st.write(f"**Max Heart Rate:** {st.session_state.maxhr} bpm")

    st.markdown("---")
    st.markdown("#### 🕹️ Prediction Controls")
    if st.button("🔄 Reset to Defaults", use_container_width=True):
        for k, v in defaults.items():
            if k not in ("page", "theme"):
                st.session_state[k] = v
        st.rerun()

    st.markdown("---")
    st.caption(DEVELOPER_NAME)

inject_css(st.session_state.theme)


# ==============================================================================
# LOAD MODEL + SCALER (needed by Home summary + Prediction page)
# ==============================================================================
model = None
scaler = None
model_error = None
try:
    model = load_model()
    scaler = build_scaler()
except Exception as e:
    model_error = str(e)


# ==============================================================================
# PAGE: HOME
# ==============================================================================
def render_home():
    st.markdown('<div class="pill">❤️ Medical AI Dashboard</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="hero">
            <h1 style="margin-bottom:0.3rem;">AI Heart Disease Prediction System</h1>
            <p class="app-subtitle">
                An AI-powered clinical decision support tool that estimates a
                patient's heart disease risk from key health indicators using
                an ensemble machine learning model — with a built-in hospital
                locator for immediate next steps.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if model_error:
        st.error(
            "⚠️ **The prediction model could not be loaded.**\n\n"
            f"Details: `{model_error}`\n\n"
            "Please make sure `heart_model.pkl` and `Heart.csv` are in the same "
            "folder as `app.py`, and that all required packages "
            "(`scikit-learn`, `xgboost`, `joblib`) are installed."
        )
    else:
        st.success("✅ Model loaded and ready for predictions.")

    f1, f2, f3 = st.columns(3)
    with f1:
        st.markdown(
            """
            <div class="feature-card">
            <h4>🩺 Patient Assessment</h4>
            <p class="section-sub">Enter 13 standard clinical measurements —
            age, blood pressure, cholesterol, ECG results, and more.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with f2:
        st.markdown(
            """
            <div class="feature-card">
            <h4>🔬 Instant Risk Prediction</h4>
            <p class="section-sub">An ensemble ML model returns a Low/High
            risk verdict with a confidence percentage in one click.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with f3:
        st.markdown(
            """
            <div class="feature-card">
            <h4>🗺️ Nearby Hospitals</h4>
            <p class="section-sub">Search any city to see nearby hospitals —
            including well-known cardiac centers — on an interactive map.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🚀 Get Started</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Use the navigation menu in the sidebar to move '
        'between pages, or jump straight in below.</div>',
        unsafe_allow_html=True,
    )
    gcol1, gcol2 = st.columns(2)
    with gcol1:
        if st.button("🩺 Go to Prediction", use_container_width=True):
            st.session_state.page = "Prediction"
            st.rerun()
    with gcol2:
        if st.button("🗺️ Go to Hospital Map", use_container_width=True):
            st.session_state.page = "Hospital Map"
            st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)


# ==============================================================================
# PAGE: PREDICTION
# ==============================================================================
def render_prediction():
    st.markdown("# 🩺 Heart Disease Prediction")
    st.markdown(
        '<p class="app-subtitle">Enter the patient\'s clinical details and run the model.</p>',
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)

    if model_error:
        st.error(
            "⚠️ **The prediction model could not be loaded.**\n\n"
            f"Details: `{model_error}`\n\n"
            "Please make sure `heart_model.pkl` and `Heart.csv` are in the same "
            "folder as `app.py`, and that all required packages "
            "(`scikit-learn`, `xgboost`, `joblib`) are installed."
        )

    # ---- Patient Details ----
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🩺 Patient Details</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Enter the patient\'s clinical measurements below.</div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.session_state.age = st.number_input("Age (years)", min_value=18, max_value=100, value=int(st.session_state.age), step=1)
        st.session_state.sex = st.selectbox("Sex", ["Male", "Female"], index=["Male", "Female"].index(st.session_state.sex))
        st.session_state.chest_pain = st.selectbox(
            "Chest Pain Type", list(CHEST_PAIN_OPTIONS.keys()),
            index=list(CHEST_PAIN_OPTIONS.keys()).index(st.session_state.chest_pain),
        )
        st.session_state.restbp = st.number_input("Resting Blood Pressure (mm Hg)", min_value=80, max_value=220, value=int(st.session_state.restbp), step=1)

    with c2:
        st.session_state.chol = st.number_input("Serum Cholesterol (mg/dl)", min_value=100, max_value=600, value=int(st.session_state.chol), step=1)
        st.session_state.fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl?", ["No", "Yes"], index=["No", "Yes"].index(st.session_state.fbs))
        st.session_state.restecg = st.selectbox(
            "Resting ECG Result", list(RESTECG_OPTIONS.keys()),
            index=list(RESTECG_OPTIONS.keys()).index(st.session_state.restecg),
        )
        st.session_state.maxhr = st.number_input("Max Heart Rate Achieved", min_value=60, max_value=220, value=int(st.session_state.maxhr), step=1)

    with c3:
        st.session_state.exang = st.selectbox("Exercise-Induced Angina?", ["No", "Yes"], index=["No", "Yes"].index(st.session_state.exang))
        st.session_state.oldpeak = st.number_input("ST Depression (Oldpeak)", min_value=0.0, max_value=8.0, value=float(st.session_state.oldpeak), step=0.1)
        st.session_state.slope = st.selectbox(
            "Slope of Peak Exercise ST Segment", list(SLOPE_OPTIONS.keys()),
            index=list(SLOPE_OPTIONS.keys()).index(st.session_state.slope),
        )
        st.session_state.ca = st.selectbox("Major Vessels Colored by Fluoroscopy (Ca)", [0, 1, 2, 3], index=[0, 1, 2, 3].index(st.session_state.ca))

    st.session_state.thal = st.selectbox(
        "Thalassemia Test Result", list(THAL_OPTIONS.keys()),
        index=list(THAL_OPTIONS.keys()).index(st.session_state.thal),
    )
    st.markdown("</div>", unsafe_allow_html=True)

    # ---- Prediction ----
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🔬 Prediction</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Run the model on the patient details above.</div>', unsafe_allow_html=True)

    predict_col, _ = st.columns([1, 3])
    with predict_col:
        predict_clicked = st.button("🔍 Predict Heart Disease", use_container_width=True, disabled=(model is None or scaler is None))

    if predict_clicked and model is not None and scaler is not None:
        try:
            inputs = {k: st.session_state[k] for k in [
                "age", "sex", "chest_pain", "restbp", "chol", "fbs", "restecg",
                "maxhr", "exang", "oldpeak", "slope", "ca", "thal",
            ]}
            row_df = build_feature_row(inputs)
            row_scaled = scaler.transform(row_df)

            pred = model.predict(row_scaled)[0]
            proba = None
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(row_scaled)[0]

            st.session_state.prediction_made = True
            st.session_state.prediction_label = int(pred)
            st.session_state.prediction_proba = proba.tolist() if proba is not None else None
        except Exception as e:
            st.session_state.prediction_made = False
            st.error(f"⚠️ Something went wrong while generating the prediction: `{e}`")

    if st.session_state.prediction_made:
        label = st.session_state.prediction_label
        proba = st.session_state.prediction_proba

        if label == 1:
            risk_pct = proba[1] * 100 if proba else None
            st.error(
                "### 🚨 High Risk — Signs of Heart Disease Detected"
                + (f"\n\n**Confidence: {risk_pct:.1f}%**" if risk_pct is not None else "")
            )
        else:
            safe_pct = proba[0] * 100 if proba else None
            st.success(
                "### ✅ Low Risk — No Significant Heart Disease Indicators"
                + (f"\n\n**Confidence: {safe_pct:.1f}%**" if safe_pct is not None else "")
            )

        if proba is not None:
            pcol1, pcol2 = st.columns(2)
            with pcol1:
                st.metric("Probability of No Disease", f"{proba[0]*100:.1f}%")
                st.progress(proba[0])
            with pcol2:
                st.metric("Probability of Disease", f"{proba[1]*100:.1f}%")
                st.progress(proba[1])

        st.warning(
            "⚠️ This prediction is generated by a machine learning model for "
            "educational purposes and is **not** a medical diagnosis. Always "
            "consult a qualified healthcare professional."
        )

        if label == 1:
            if st.button("🗺️ Find Nearby Hospitals Now", use_container_width=False):
                st.session_state.page = "Hospital Map"
                st.rerun()
    elif not predict_clicked:
        st.info("Fill in the patient details above and click **Predict Heart Disease** to see a result.")

    st.markdown("</div>", unsafe_allow_html=True)


# ==============================================================================
# PAGE: HOSPITAL MAP
# ==============================================================================
def render_hospital_map():
    st.markdown("# 🗺️ Hospital Map")
    st.markdown(
        '<p class="app-subtitle">Search a city or area to find hospitals nearby, '
        'including well-known cardiac and multi-specialty centers.</p>',
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🏥 Nearby Hospitals</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Enter a location and search — famous hospitals within range are highlighted separately from other nearby results.</div>', unsafe_allow_html=True)

    if not FOLIUM_OK:
        st.warning(
            "⚠️ The hospital map requires the `folium` and `streamlit-folium` "
            "packages. Install them with:\n\n`pip install folium streamlit-folium`"
        )
        st.markdown("</div>", unsafe_allow_html=True)
        return

    loc_col, btn_col = st.columns([3, 1])
    with loc_col:
        location_query = st.text_input(
            "City / Area", value="Jalandhar, Punjab, India",
            placeholder="e.g. Jalandhar, Punjab",
        )
    with btn_col:
        st.markdown("<br>", unsafe_allow_html=True)
        find_clicked = st.button("📍 Find Nearby Hospitals", use_container_width=True)

    if find_clicked:
        with st.spinner("Locating hospitals nearby..."):
            geo = geocode_location(location_query) if location_query else None
            if geo is None:
                st.error(
                    "⚠️ Could not find that location. Showing a demo map "
                    "centered on a default location instead."
                )
                center_lat, center_lon = 31.3260, 75.5762  # Jalandhar, Punjab
            else:
                center_lat, center_lon, _display_name = geo

            live_hospitals = fetch_nearby_hospitals(center_lat, center_lon) if REQUESTS_OK else []
            famous = nearby_famous_hospitals(center_lat, center_lon)
            is_demo = False

            if live_hospitals:
                hospitals = famous + live_hospitals
            elif famous:
                hospitals = famous
            else:
                hospitals = demo_hospitals(center_lat, center_lon)
                is_demo = True

            st.session_state.hospital_results = hospitals
            st.session_state.hospital_is_demo = is_demo
            st.session_state.hospital_center = (center_lat, center_lon)

    if st.session_state.hospital_results is not None:
        center_lat, center_lon = st.session_state.hospital_center
        hospitals = st.session_state.hospital_results

        if st.session_state.hospital_is_demo:
            st.warning(
                "⚠️ **Demo / Sample Mode** — live hospital data could not be "
                "retrieved right now, so illustrative sample markers are shown "
                "instead of real hospitals."
            )
        else:
            n_famous = sum(1 for h in hospitals if h.get("famous"))
            st.success(
                f"✅ Found {len(hospitals)} hospital(s) near your search "
                f"({n_famous} well-known center(s)) — live data via OpenStreetMap."
            )

        fmap = folium.Map(location=[center_lat, center_lon], zoom_start=11, tiles="CartoDB positron")
        folium.Marker(
            [center_lat, center_lon],
            tooltip="Selected Location",
            icon=folium.Icon(color="blue", icon="user", prefix="fa"),
        ).add_to(fmap)

        for h in hospitals:
            maps_url = f"https://www.google.com/maps/search/?api=1&query={h['lat']},{h['lon']}"
            popup_html = f"""
            <b>{h['name']}</b><br>
            {h['address']}<br>
            Distance: {h['distance_km']} km<br>
            <a href="{maps_url}" target="_blank">Open in Maps</a>
            """
            icon = folium.Icon(color="orange", icon="star", prefix="fa") if h.get("famous") \
                else folium.Icon(color="red", icon="plus-sign")
            folium.Marker(
                [h["lat"], h["lon"]],
                tooltip=("⭐ " if h.get("famous") else "") + h["name"],
                popup=folium.Popup(popup_html, max_width=280),
                icon=icon,
            ).add_to(fmap)

        st_folium(fmap, width=None, height=500, use_container_width=True)

        st.markdown(
            "🟠 = Famous / well-known hospital &nbsp;&nbsp; 🔴 = Other nearby hospital "
            "&nbsp;&nbsp; 🔵 = Your searched location"
        )

        with st.expander("📋 Hospital list", expanded=False):
            for h in hospitals:
                maps_url = f"https://www.google.com/maps/search/?api=1&query={h['lat']},{h['lon']}"
                star = "⭐ " if h.get("famous") else ""
                st.markdown(
                    f"**{star}{h['name']}** — {h['distance_km']} km  \n"
                    f"{h['address']}  \n"
                    f"[Open in Maps]({maps_url})"
                )
                st.markdown("---")
    else:
        st.caption("No search performed yet. Enter a location and click **Find Nearby Hospitals**.")

    st.markdown("</div>", unsafe_allow_html=True)


# ==============================================================================
# PAGE: ABOUT
# ==============================================================================
def render_about():
    st.markdown("# ℹ️ About")
    st.markdown(
        '<p class="app-subtitle">Model details, technology stack, and project information.</p>',
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    about_c1, about_c2 = st.columns(2)
    with about_c1:
        st.markdown("#### 🧠 Model Information")
        st.markdown(
            """
            - **Type:** Soft-voting ensemble classifier
            - **Base models:** Logistic Regression, Random Forest,
              Support Vector Machine, XGBoost
            - **Dataset:** Cleveland Heart Disease dataset (303 patients,
              13 clinical features)
            - **Target:** Presence (1) or absence (0) of heart disease
            """
        )
    with about_c2:
        st.markdown("#### 🛠️ Technology Stack")
        st.markdown(
            """
            - Python
            - Pandas & NumPy
            - Scikit-learn
            - Joblib
            - Streamlit
            - Folium
            """
        )

    st.markdown(
        '<p class="section-sub">Built as a demonstration project. Predictions are '
        'informational only and should never replace professional medical evaluation.</p>',
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">👨‍💻 Developer</div>', unsafe_allow_html=True)
    st.markdown(f"**{DEVELOPER_NAME}**")
    st.markdown(
        '<p class="section-sub">College machine learning project — '
        'AI Heart Disease Prediction System.</p>',
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)


# ==============================================================================
# ROUTER
# ==============================================================================
if st.session_state.page == "Home":
    render_home()
elif st.session_state.page == "Prediction":
    render_prediction()
elif st.session_state.page == "Hospital Map":
    render_hospital_map()
elif st.session_state.page == "About":
    render_about()

developer_footer()
