import joblib
import pandas as pd
import streamlit as st

pipe = joblib.load("model/pipeline.joblib")

st.set_page_config(page_title="Loan Approval Predictor", layout="centered")
st.title("Loan Approval Prediction")

st.write("Fill the features then click **Predict**.")

# Numeric inputs
person_age = st.number_input("person_age", min_value=0, max_value=150, value=30)
person_income = st.number_input("person_income", min_value=0, value=70000)
person_emp_exp = st.number_input("person_emp_exp", min_value=0, value=5)
loan_amnt = st.number_input("loan_amnt", min_value=0, value=12000)
loan_int_rate = st.number_input("loan_int_rate", min_value=0.0, value=10.5)
loan_percent_income = st.number_input("loan_percent_income", min_value=0.0, value=0.17)
cb_person_cred_hist_length = st.number_input("cb_person_cred_hist_length", min_value=0, value=6)
credit_score = st.number_input("credit_score", min_value=0, max_value=900, value=710)

# Categorical inputs (you can adjust options to match your dataset)
person_gender = st.selectbox("person_gender", ["male", "female"])
person_education = st.selectbox("person_education", ["High School", "Associate", "Bachelor", "Master", "Doctorate", "Other"])
person_home_ownership = st.selectbox("person_home_ownership", ["RENT", "OWN", "MORTGAGE", "OTHER"])
loan_intent = st.selectbox("loan_intent", ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION", "OTHER"])
previous_loan_defaults_on_file = st.selectbox("previous_loan_defaults_on_file", ["Yes", "No"])

row = {
    "person_age": person_age,
    "person_gender": person_gender,
    "person_education": person_education,
    "person_income": person_income,
    "person_emp_exp": person_emp_exp,
    "person_home_ownership": person_home_ownership,
    "loan_amnt": loan_amnt,
    "loan_intent": loan_intent,
    "loan_int_rate": loan_int_rate,
    "loan_percent_income": loan_percent_income,
    "cb_person_cred_hist_length": cb_person_cred_hist_length,
    "credit_score": credit_score,
    "previous_loan_defaults_on_file": previous_loan_defaults_on_file,
}

if st.button("Predict"):
    X = pd.DataFrame([row])
    pred = int(pipe.predict(X)[0])
    proba = float(pipe.predict_proba(X)[0].max()) if hasattr(pipe, "predict_proba") else None

    st.subheader("Result")
    st.success("Approved ✅" if pred == 1 else "Rejected ❌")
    if proba is not None:
        st.write("Confidence:", round(proba, 4))
