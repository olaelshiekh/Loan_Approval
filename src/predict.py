import joblib
import pandas as pd

pipe = joblib.load("model/pipeline.joblib")

# Example payload (update to match your dataset categories if needed)
sample = {
    "person_age": 30,
    "person_gender": "male",
    "person_education": "Bachelor",
    "person_income": 70000,
    "person_emp_exp": 5,
    "person_home_ownership": "RENT",
    "loan_amnt": 12000,
    "loan_intent": "PERSONAL",
    "loan_int_rate": 10.5,
    "loan_percent_income": 0.17,
    "cb_person_cred_hist_length": 6,
    "credit_score": 710,
    "previous_loan_defaults_on_file": "No",
}

X = pd.DataFrame([sample])
pred = pipe.predict(X)[0]
proba = pipe.predict_proba(X)[0].max() if hasattr(pipe, "predict_proba") else None

print("prediction:", int(pred))
print("confidence:", float(proba) if proba is not None else None)
