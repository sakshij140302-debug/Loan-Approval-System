import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Automated Loan Approval System", layout="wide")

st.title("🏦 Automated Loan Approval Prediction System")

uploaded_file = st.file_uploader("Upload Loan Dataset (CSV or Excel)", type=["csv", "xlsx"])

if uploaded_file is not None:

    # Read file
    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    st.subheader("📊 Dataset Preview")
    st.dataframe(df.head())

    # Check if target column exists
    if "Loan_Status" in df.columns:

        st.success("Target column detected. Training model automatically...")

        X = df.drop("Loan_Status", axis=1)
        y = df["Loan_Status"]

        categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
        numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

        preprocessor = ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
                ("num", "passthrough", numerical_cols),
            ]
        )

        model = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000))
        ])

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model.fit(X_train, y_train)

        y_pred_test = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred_test)

        st.subheader("🤖 Model Accuracy")
        st.write(f"Accuracy: {accuracy:.2f}")

        # Predict for entire dataset
        df["Predicted_Loan_Status"] = model.predict(X)

        st.subheader("📋 Dataset with Predictions")
        st.dataframe(df)

        # Download option
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "📥 Download Predictions",
            csv,
            "loan_predictions.csv",
            "text/csv"
        )

    else:
        st.error("Dataset must contain 'Loan_Status' column for training.")

else:
    st.info("Please upload your dataset to begin.")