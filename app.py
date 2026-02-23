import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Loan Approval Prediction", layout="wide")

st.title("🏦 Loan Approval Prediction App")

# Upload Dataset
uploaded_file = st.file_uploader("Upload Loan Dataset (CSV or Excel)", type=["csv", "xlsx"])

if uploaded_file is not None:

    # Read file
    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    st.subheader("📊 Dataset Preview")
    st.dataframe(df.head())

    # Filter Section
    st.subheader("🔎 Filter Loan Status")
    filter_option = st.selectbox("Select Loan Status", ["All", "Approved", "Not Approved"])

    if filter_option != "All":
        filtered_df = df[df["Loan_Status"] == filter_option]
    else:
        filtered_df = df

    st.dataframe(filtered_df)

    # Separate Features and Target
    X = df.drop("Loan_Status", axis=1)
    y = df["Loan_Status"]

    # Identify categorical and numerical columns
    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
    numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

    # Preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ("num", "passthrough", numerical_cols),
        ]
    )

    # Pipeline
    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    # Train Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    st.subheader("🤖 Model Accuracy")
    st.write(f"Accuracy: {accuracy:.2f}")

    # ---------------------------
    # New Data Prediction Section
    # ---------------------------
    st.subheader("📝 Enter New Loan Application Details")

    input_data = {}

    # Categorical Inputs (Dropdowns)
    for col in categorical_cols:
        input_data[col] = st.selectbox(f"{col}", sorted(df[col].unique()))

    # Numerical Inputs
    for col in numerical_cols:
        input_data[col] = st.number_input(
            f"{col}",
            value=float(df[col].mean())
        )

    if st.button("Predict Loan Status"):
        input_df = pd.DataFrame([input_data])
        prediction = model.predict(input_df)

        if prediction[0] == "Approved":
            st.success("✅ Loan Approved")
        else:
            st.error("❌ Loan Not Approved")

else:
    st.info("Please upload a dataset to start.")