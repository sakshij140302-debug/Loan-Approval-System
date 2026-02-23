import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="Loan Approval Predictor", layout="centered")

st.title("🏦 Loan Approval Prediction System")

st.subheader("Enter Applicant Details")

# -------------------------------
# CATEGORICAL INPUTS (Dropdowns)
# -------------------------------

income = st.selectbox("Income Level", ["Low", "Medium", "High", "Very High"])
co_income = st.selectbox("Coapplicant Income Level", ["None", "Low", "Medium", "High"])
loan_amount = st.selectbox("Loan Amount Category", ["Small", "Medium", "Large", "Very Large"])
loan_term = st.selectbox("Loan Term", ["Short Term", "Medium Term", "Long Term"])
cibil = st.selectbox("CIBIL Score Range", 
                     ["Poor (300-579)", "Fair (580-669)", "Good (670-739)", 
                      "Very Good (740-799)", "Excellent (800-900)"])
existing_loans = st.selectbox("Existing Loans", ["None", "One", "Two", "More than Two"])
employment = st.selectbox("Employment Type", ["Salaried", "Self-Employed", "Business", "Student"])
experience = st.selectbox("Work Experience", ["Fresher", "1-3 Years", "3-7 Years", "7+ Years"])
property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])
marital = st.selectbox("Marital Status", ["Single", "Married"])
education = st.selectbox("Education Level", ["Undergraduate", "Graduate", "Postgraduate"])

# ------------------------------------
# SCORING LOGIC (BANK STYLE APPROACH)
# ------------------------------------

def calculate_score():
    score = 0

    # Income Score
    income_score = {
        "Low": 10,
        "Medium": 20,
        "High": 30,
        "Very High": 40
    }
    score += income_score[income]

    # CIBIL Score
    cibil_score = {
        "Poor (300-579)": 0,
        "Fair (580-669)": 20,
        "Good (670-739)": 40,
        "Very Good (740-799)": 60,
        "Excellent (800-900)": 80
    }
    score += cibil_score[cibil]

    # Loan Risk
    loan_risk = {
        "Small": 30,
        "Medium": 20,
        "Large": 10,
        "Very Large": 0
    }
    score += loan_risk[loan_amount]

    # Existing Loans Penalty
    loan_penalty = {
        "None": 20,
        "One": 10,
        "Two": 5,
        "More than Two": 0
    }
    score += loan_penalty[existing_loans]

    # Employment Stability
    emp_score = {
        "Salaried": 20,
        "Business": 15,
        "Self-Employed": 10,
        "Student": 5
    }
    score += emp_score[employment]

    return score


# --------------------------
# PREDICTION BUTTON
# --------------------------

if st.button("Predict Loan Status"):

    final_score = calculate_score()

    st.write(f"### 🧮 Total Risk Score: {final_score}")

    if final_score >= 120:
        st.success("✅ Loan Approved")
    elif final_score >= 90:
        st.warning("⚠️ Loan Approved with Conditions")
    else:
        st.error("❌ Loan Not Approved")
