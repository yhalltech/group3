import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Mobile Money Fraud Detection System Group 3",
    layout="wide"
)

# ==========================================
# STYLES
# ==========================================

st.markdown("""
<style>
/* Full-page linear gradient */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(160deg, #0f2027, #203a43, #2c5364);
    min-height: 100vh;
}

[data-testid="stHeader"] {
    background: transparent;
}

/* Title */
h1 {
    color: #e0f7fa !important;
    font-size: 1.7rem !important;
    margin-bottom: 0.2rem !important;
}

/* Sub-headings */
h3 {
    color: #b2ebf2 !important;
    font-size: 0.95rem !important;
    margin-top: 0.8rem !important;
    margin-bottom: 0.3rem !important;
    border-bottom: 1px solid rgba(255,255,255,0.15);
    padding-bottom: 3px;
}

/* Paragraph text */
p {
    color: #cfd8dc !important;
}

/* Labels */
label {
    color: #cfd8dc !important;
    font-size: 0.83rem !important;
}

/* Number inputs — white background, black text */
input[type="number"] {
    background: #ffffff !important;
    color: #000000 !important;
    border-radius: 6px !important;
}

/* Selectbox — white background, black text */
.stSelectbox div[data-baseweb="select"] {
    background: #ffffff !important;
    border-radius: 6px !important;
}
.stSelectbox div[data-baseweb="select"] span,
.stSelectbox div[data-baseweb="select"] div {
    color: #000000 !important;
}

/* Dropdown list options */
li[role="option"] {
    color: #000000 !important;
    background: #ffffff !important;
}

/* Button */
.stButton > button {
    background: linear-gradient(90deg, #00b4d8, #0077b6) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 8px !important;
    width: 100%;
    padding: 0.55rem 1rem !important;
    font-size: 0.95rem !important;
    margin-top: 1.2rem;
    transition: opacity 0.2s;
}
.stButton > button:hover { opacity: 0.85; }

/* Metric */
[data-testid="stMetricValue"] {
    color: #80deea !important;
    font-size: 2.2rem !important;
}
[data-testid="stMetricLabel"] {
    color: #b0bec5 !important;
}

/* Divider */
hr { border-color: rgba(255,255,255,0.12) !important; }

/* Caption */
.stCaption { color: #78909c !important; }

/* Success / error / warning box text */
[data-testid="stAlert"] p,
[data-testid="stAlert"] div {
    color: #ffffff !important;
}

/* General body text inside the app */
[data-testid="stMarkdownContainer"] p {
    color: #cfd8dc !important;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD ARTIFACTS
# ==========================================

MODEL_PATH   = "tuned_random_forest.joblib"
SCALER_PATH  = "standard_scaler.joblib"
ENCODER_PATH = "onehot_encoder.joblib"

@st.cache_resource
def load_artifacts():
    model   = joblib.load(MODEL_PATH)
    scaler  = joblib.load(SCALER_PATH)
    encoder = joblib.load(ENCODER_PATH)
    return model, scaler, encoder

model, scaler, encoder = load_artifacts()

# ==========================================
# HEADER
# ==========================================

st.title("Mobile Money Fraud Detection System Group 3")
st.write("Enter transaction details to assess whether a transaction is potentially fraudulent.")
st.divider()

# ==========================================
# TWO-COLUMN LAYOUT
# ==========================================

left, right = st.columns([1.1, 0.9])

# ---- LEFT: inputs ----
with left:
    st.subheader("Transaction Details")

    transaction_type = st.selectbox(
        "Transaction Type",
        ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"],
        index=4
    )

    c1, c2 = st.columns(2)
    with c1:
        step = st.number_input("Transaction Step", min_value=1, value=1, step=1)
    with c2:
        amount = st.number_input("Transaction Amount", min_value=0.0, value=1000.0, step=100.0)

    st.subheader("Origin Account Balances")
    c3, c4 = st.columns(2)
    with c3:
        oldbalanceOrg  = st.number_input("Before Transaction", min_value=0.0, value=5000.0, key="orig_before")
    with c4:
        newbalanceOrig = st.number_input("After Transaction",  min_value=0.0, value=4000.0, key="orig_after")

    st.subheader("Destination Account Balances")
    c5, c6 = st.columns(2)
    with c5:
        oldbalanceDest = st.number_input("Before Transaction", min_value=0.0, value=2000.0, key="dest_before")
    with c6:
        newbalanceDest = st.number_input("After Transaction",  min_value=0.0, value=3000.0, key="dest_after")

# ---- RIGHT: button + result ----
with right:
    st.subheader("Prediction Result")

    check = st.button("Check Transaction", type="primary")

    if check:
        errorBalanceOrig = oldbalanceOrg  - amount - newbalanceOrig
        errorBalanceDest = oldbalanceDest + amount - newbalanceDest

        numerical_data = pd.DataFrame([{
            "step":             step,
            "amount":           amount,
            "oldbalanceOrg":    oldbalanceOrg,
            "newbalanceOrig":   newbalanceOrig,
            "oldbalanceDest":   oldbalanceDest,
            "newbalanceDest":   newbalanceDest,
            "errorBalanceOrig": errorBalanceOrig,
            "errorBalanceDest": errorBalanceDest,
        }])

        numerical_scaled    = scaler.transform(numerical_data)
        categorical_encoded = encoder.transform(pd.DataFrame({"type": [transaction_type]}))
        final_features      = np.hstack([numerical_scaled, categorical_encoded])

        prediction        = model.predict(final_features)[0]
        fraud_probability = model.predict_proba(final_features)[0][1]

        st.metric("Fraud Probability", f"{fraud_probability * 100:.2f}%")

        if prediction == 1:
            st.error("Potential Fraud Detected")
            st.write("The model classified this transaction as potentially fraudulent.")
        else:
            st.success("Transaction Classified as Legitimate")
            st.write("The model classified this transaction as legitimate.")

        st.caption("This is a machine learning prediction, not a confirmed fraud determination.")
