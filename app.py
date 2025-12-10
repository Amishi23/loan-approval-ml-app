import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.preprocessing import LabelEncoder

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a modern UI theme
st.markdown("""
<style>
    body {
        background-color: #0e1117;
    }
    .block-container {
        background-color: #0e1117;
        padding: 2rem;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Load Model + Encoders
# -----------------------------
model = joblib.load("loan_model.pkl")
label_encoders = joblib.load("label_encoders.pkl")

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("Loan.csv")
df = df.drop("Loan_ID", axis=1)

# For visualization
df_plot = df.copy()
for col in df_plot.columns:
    if df_plot[col].dtype == "object":
        le = LabelEncoder()
        df_plot[col] = le.fit_transform(df_plot[col].astype(str))

# -----------------------------
# UI HEADER
# -----------------------------
st.title("🏦 Loan Approval Prediction System")
st.write("A modern ML-powered loan approval analyzer with financial insights.")

st.markdown("---")

# -----------------------------
# DATA INSIGHTS SECTION
# -----------------------------
st.header("📊 Dataset Insights")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Loan Amount Distribution")
    fig1, ax1 = plt.subplots()
    sns.histplot(df_plot["LoanAmount"], bins=20, ax=ax1)
    st.pyplot(fig1)

with col2:
    st.subheader("Applicant Income Distribution")
    fig2, ax2 = plt.subplots()
    sns.histplot(df_plot["ApplicantIncome"], bins=20, ax=ax2)
    st.pyplot(fig2)

st.subheader("Loan Approval Ratio")
fig3, ax3 = plt.subplots()
df["Loan_Status"].value_counts().plot(kind="pie", autopct="%1.1f%%", ax=ax3)
ax3.set_ylabel("")
st.pyplot(fig3)

# -----------------------------
# SIDEBAR RAW DATA
# -----------------------------
st.sidebar.header("Dataset Overview")
if st.sidebar.checkbox("Show Raw Dataset"):
    st.sidebar.write(df)

# -----------------------------
# USER INPUT FORM
# -----------------------------
st.header("📝 Enter Applicant Details")

with st.container():
    colA, colB, colC = st.columns(3)

    with colA:
        Gender = st.selectbox("Gender", ["Male", "Female"])
        Married = st.selectbox("Married", ["Yes", "No"])
        Dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])

    with colB:
        Education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        Self_Employed = st.selectbox("Self Employed", ["Yes", "No"])
        Property_Area = st.selectbox("Property Area", ["Urban", "Rural", "Semiurban"])

    with colC:
        ApplicantIncome = st.number_input("Applicant Income", min_value=0)
        CoapplicantIncome = st.number_input("Coapplicant Income", min_value=0)
        LoanAmount = st.number_input("Loan Amount", min_value=0)
        Loan_Amount_Term = st.selectbox("Loan Term (months)", [120, 180, 240, 300, 360])
        Credit_History = st.selectbox("Credit History", [0, 1])

# -----------------------------
# PREDICTION
# -----------------------------
if st.button("Predict", type="primary"):
    # Prepare input
    input_data = pd.DataFrame({
        "Gender": [Gender],
        "Married": [Married],
        "Dependents": [Dependents],
        "Education": [Education],
        "Self_Employed": [Self_Employed],
        "ApplicantIncome": [ApplicantIncome],
        "CoapplicantIncome": [CoapplicantIncome],
        "LoanAmount": [LoanAmount],
        "Loan_Amount_Term": [Loan_Amount_Term],
        "Credit_History": [Credit_History],
        "Property_Area": [Property_Area],
    })

    # Apply encoders
    for col in input_data.columns:
        if col in label_encoders:
            le = label_encoders[col]
            input_data[col] = le.transform(input_data[col])

    # Predict class
    pred = model.predict(input_data)[0]
    result = "APPROVED ✅" if pred == 1 else "REJECTED ❌"

    st.subheader("📌 Loan Status:")
    st.success(result) if pred == 1 else st.error(result)

    # -------------------------------------
    # FEATURE IMPORTANCE
    # -------------------------------------
    st.subheader("📑 Feature Importance Analysis")

    feat_imp = model.feature_importances_
    features = input_data.columns

    fig_imp, ax_imp = plt.subplots()
    ax_imp.barh(features, feat_imp)
    ax_imp.set_title("Feature Importance")
    st.pyplot(fig_imp)

    # -------------------------------------
    # FINANCIAL INSIGHTS
    # -------------------------------------
    st.subheader("💡 Personalized Financial Insights")

    # EMI Calculation
    if LoanAmount > 0:
        principal = LoanAmount
        interest = 0.09 / 12
        months = Loan_Amount_Term

        emi = principal * interest * (1 + interest)**months / ((1 + interest)**months - 1)
        st.info(f"📌 Estimated Monthly EMI: ₹{emi:,.0f}")
    else:
        st.info("Enter a valid loan amount to calculate EMI.")

    # Probability Score
    prob = model.predict_proba(input_data)[0][1] * 100
    st.metric("📈 Approval Probability", f"{prob:.2f}%")

    # Risk Indicator
    if prob > 80:
        st.success("🟢 Strong Application — very high chance of approval!")
    elif prob > 50:
        st.warning("🟡 Moderate — Improve financials for better chances.")
    else:
        st.error("🔴 High Risk — Reduce loan amount / improve credit history.")

