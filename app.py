import streamlit as st
import pandas as pd
import joblib
import json
from pathlib import Path

# =======================
# ✅ Load Model & Scaler
# =======================
model = joblib.load("model/best_rf_model_tuned.joblib")
scaler = joblib.load("model/scaler.joblib")

with open("model/feature_column.json", "r") as f:
    feature_cols = json.load(f)["features"]

st.title("💳 Real-Time Fraud Detection System")
st.write("Enter transaction details below 👇")

# =======================
# ✅ User Input UI
# =======================
col1, col2 = st.columns(2)

with col1:
    amount = st.number_input("Transaction Amount", value=5000.0, min_value=1.0)
    customer_age = st.number_input("Customer Age", value=28, min_value=18, max_value=95)
    monthly_income = st.number_input("Monthly Income", value=30000)
    credit_score = st.number_input("Credit Score", value=650, min_value=300, max_value=900)
    transaction_hour = st.slider("Transaction Hour (0-23)", 0, 23, 14)

with col2:
    payment_method = st.selectbox("Payment Method", ["CARD", "UPI", "NETBANKING", "WALLET"])
    merchant_category = st.selectbox("Merchant Category", ["shopping", "electronics", "grocery", "travel"])
    device_type = st.selectbox("Device Type", ["Mobile", "Desktop", "Tablet"])
    customer_gender = st.selectbox("Customer Gender", ["M", "F"])
    is_international = st.selectbox("International Transaction?", [0, 1])

account_balance_before = st.number_input("Account Balance Before", value=10000.0)
account_balance_after = account_balance_before - amount

# =======================
# ✅ Construct raw input dataframe
# =======================
raw_data = pd.DataFrame([{
    "_id": 1,
    "transaction_amount": amount,
    "merchant_id": "M123",
    "merchant_category": merchant_category,
    "payment_method": payment_method,
    "customer_age": customer_age,
    "customer_gender": customer_gender,
    "customer_location": "Delhi",
    "device_type": device_type,
    "is_international": is_international,
    "account_balance_before": account_balance_before,
    "account_balance_after": account_balance_after,
    "failed_transaction_count_24h": 0,
    "average_transaction_amount_7d": amount,
    "ip_risk_score": 0.2,
    "browser_type": "Chrome",
    "transaction_type": "TRANSFER",
    "account_type": "Savings",
    "loan_active_flag": 0,
    "credit_score": credit_score,
    "monthly_income": monthly_income,
    "previous_fraud_count": 0,
    "transaction_hour": transaction_hour
}])

# =======================
# ✅ One-hot encode
# =======================
encoded = pd.get_dummies(raw_data, drop_first=False)

# Ensure model columns order
encoded = encoded.reindex(columns=feature_cols, fill_value=0)

# Scale numeric columns
X_scaled = scaler.transform(encoded)

# =======================
# ✅ Prediction
# =======================
if st.button("🚦 Predict Fraud"):
    prediction = model.predict(X_scaled)[0]
    result = "🚨 FRAUD DETECTED" if prediction == 1 else "✅ Legit Transaction"

    st.subheader(result)

    if prediction == 1:
        st.error("⚠️ This transaction is highly suspicious!")
    else:
        st.success("✅ Safe Transaction")

    st.write("### 🧾 Input Summary")
    st.json(raw_data.to_dict(orient="records")[0])
