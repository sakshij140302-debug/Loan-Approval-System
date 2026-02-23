import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Loan Approval Prediction App", layout="wide")

st.title("🏦 Loan Approval Prediction App")

# File uploader
uploaded_file = st.file_uploader("Upload Loan Dataset (CSV or Excel)", type=["csv", "xlsx"])

if uploaded_file is not None:
    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    st.subheader("📊 Dataset Preview")
    st.dataframe(df.head())

    # Filter option
    st.subheader("🔎 Filter Loans")
    filter_option = st.selectbox("Select Loan Status", ["All", "Approved", "Not Approved"])

    if filter_option == "Approved":
        filtered_df = df[df["Loan_Status"] == "Approved"]
    elif filter_option == "Not Approved":
        filtered_df = df[df["Loan_Status"] == "Not Approved"]
    else:
        filtered_df = df

    st.dataframe(filtered_df)

    # Encoding categorical columns
    le = LabelEncoder()
    df_model = df.copy()

    for col in df_model.select_dtypes(include='object').columns:
        df_model[col] = le.fit_transform(df_model[col])

    X = df_model.drop("Loan_Status", axis=1)
    y = df_model["Loan_Status"]

    # Train test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    st.subheader("🤖 Model Accuracy")
    st.write(f"Accuracy: {accuracy:.2f}")

    # Prediction Section
    st.subheader("📝 Predict New Loan Application")

    input_data = {}

    for col in X.columns:
        value = st.number_input(f"Enter {col}", value=float(X[col].mean()))
        input_data[col] = value

    if st.button("Predict Loan Status"):
        input_df = pd.DataFrame([input_data])
        prediction = model.predict(input_df)

        if prediction[0] == 1:
            st.success("✅ Loan Approved")
        else:
            st.error("❌ Loan Not Approved")

else:
    st.info("Please upload a dataset to continue.")