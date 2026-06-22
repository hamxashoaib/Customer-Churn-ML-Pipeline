"""
Customer Churn Predictor Streamlit App

Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📉",
    layout="wide"
)

# ── Load pipeline & metadata ──────────────────────────────────────────────────
@st.cache_resource
def load_pipeline():
    try:
        model = joblib.load('churn_pipeline.pkl')
        with open('model_metadata.json') as f:
            meta = json.load(f)
        return model, meta, None
    except Exception as e:
        return None, None, str(e)

pipeline, meta, error = load_pipeline()

# ── Header ────────────────────────────────────────────────────────────────────
st.title("📉 Customer Churn Predictor")
st.markdown(
    "An end-to-end **scikit-learn Pipeline** (Preprocessing → Random Forest / Logistic Regression) "
    "fine-tuned with **GridSearchCV** and exported via **joblib** — predicting whether a telecom "
    "customer is likely to cancel their service."
)
st.markdown("---")

if error:
    st.error(f"⚠️ Could not load pipeline: `{error}`")
    st.info("Run the notebook first to train and export `churn_pipeline.pkl`.")
    st.stop()

# Show model info
if meta:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model", meta.get('model', 'N/A'))
    c2.metric("ROC-AUC", meta.get('test_roc_auc', 'N/A'))
    c3.metric("Accuracy", f"{float(meta.get('test_accuracy', 0))*100:.1f}%")
    c4.metric("F1-Score", meta.get('test_f1', 'N/A'))
    st.markdown("---")

# ── Input Form ────────────────────────────────────────────────────────────────
st.subheader("🧾 Enter Customer Details")

col_left, col_right = st.columns(2)

with col_left:
    st.markdown("**Account Information**")
    tenure          = st.slider("Tenure (months)", 0, 72, 12)
    contract        = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    payment_method  = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"
    ])
    monthly_charges = st.number_input("Monthly Charges ($)", 18.0, 120.0, 65.0, step=0.5)
    total_charges   = st.number_input("Total Charges ($)", 0.0, 9000.0,
                                       float(tenure * monthly_charges), step=1.0)
    paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])

with col_right:
    st.markdown("**Services**")
    internet_service  = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    online_security   = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
    online_backup     = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
    device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
    tech_support      = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
    streaming_tv      = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
    streaming_movies  = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

st.markdown("**Demographics**")
d1, d2, d3, d4 = st.columns(4)
gender         = d1.selectbox("Gender", ["Male", "Female"])
senior_citizen = d2.selectbox("Senior Citizen", ["0", "1"])
partner        = d3.selectbox("Partner", ["Yes", "No"])
dependents     = d4.selectbox("Dependents", ["Yes", "No"])

st.markdown("**Phone Service**")
p1, p2 = st.columns(2)
phone_service      = p1.selectbox("Phone Service", ["Yes", "No"])
multiple_lines     = p2.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])

# ── Predict ───────────────────────────────────────────────────────────────────
st.markdown("---")
predict_btn = st.button("🔍 Predict Churn", type="primary", use_container_width=False)

if predict_btn:
    input_data = pd.DataFrame([{
        'gender'            : gender,
        'SeniorCitizen'     : senior_citizen,
        'Partner'           : partner,
        'Dependents'        : dependents,
        'tenure'            : tenure,
        'PhoneService'      : phone_service,
        'MultipleLines'     : multiple_lines,
        'InternetService'   : internet_service,
        'OnlineSecurity'    : online_security,
        'OnlineBackup'      : online_backup,
        'DeviceProtection'  : device_protection,
        'TechSupport'       : tech_support,
        'StreamingTV'       : streaming_tv,
        'StreamingMovies'   : streaming_movies,
        'Contract'          : contract,
        'PaperlessBilling'  : paperless_billing,
        'PaymentMethod'     : payment_method,
        'MonthlyCharges'    : monthly_charges,
        'TotalCharges'      : total_charges,
    }])

    with st.spinner("Running prediction..."):
        prediction = pipeline.predict(input_data)[0]
        probability = pipeline.predict_proba(input_data)[0][1]

    st.markdown("---")
    st.subheader("Prediction Result")

    if prediction == 1:
        st.markdown(
            f"""
            <div style="background:#fdecea; border-left:5px solid #E74C3C;
                        padding:20px 24px; border-radius:8px;">
                <h2 style="color:#E74C3C; margin:0;">🔴 High Churn Risk</h2>
                <p style="color:#555; margin:8px 0 0 0;">
                    This customer is <strong>likely to churn</strong>.<br>
                    Churn Probability: <strong>{probability:.1%}</strong>
                </p>
            </div>
            """, unsafe_allow_html=True
        )
        st.markdown("**Recommended Action:** Offer a retention deal, discount, or reach out proactively.")
    else:
        st.markdown(
            f"""
            <div style="background:#eafaf1; border-left:5px solid #27AE60;
                        padding:20px 24px; border-radius:8px;">
                <h2 style="color:#27AE60; margin:0;">🟢 Low Churn Risk</h2>
                <p style="color:#555; margin:8px 0 0 0;">
                    This customer is <strong>likely to stay</strong>.<br>
                    Churn Probability: <strong>{probability:.1%}</strong>
                </p>
            </div>
            """, unsafe_allow_html=True
        )

    st.markdown(f"**Churn Probability: {probability:.1%}**")
    st.progress(float(probability))

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("""
    **Task 2** — AI/ML Internship  
    DevelopersHub Corporation

    **Pipeline:**
    - `ColumnTransformer`
    - `StandardScaler` (numeric)
    - `OneHotEncoder` (categorical)
    - `GridSearchCV` (5-fold CV)
    - `joblib` export

    **Models Compared:**
    - Logistic Regression
    - Random Forest ✅ (best)

    **Dataset:** Telco Customer Churn (IBM)

    ---
    Built by Hamza  
    DevelopersHub Internship 2026
    """)
