from flask import Flask, render_template, request
from pathlib import Path
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent          # .../src
ROOT_DIR = BASE_DIR.parent                          # project root
MODEL_PATH = ROOT_DIR / "model" / "pipeline.joblib"

app = Flask(
    __name__,
    template_folder=str(ROOT_DIR / "templates"),
    static_folder=str(ROOT_DIR / "static"),
)

print("TEMPLATE FOLDER:", app.template_folder, flush=True)
print("STATIC FOLDER:", app.static_folder, flush=True)
print("INDEX EXISTS:", (ROOT_DIR / "templates" / "index.html").exists(), flush=True)

pipe = joblib.load(MODEL_PATH)

@app.get("/")
def home():
    try:
        html = render_template("index.html", result=None)
        print(f"Rendered HTML length: {len(html)}", flush=True)
        return html
    except Exception as e:
        print(f"ERROR in home(): {e}", flush=True)
        import traceback
        traceback.print_exc()
        return f"Error: {str(e)}", 500

@app.post("/predict")
def predict():
    form = request.form

    features = {
        "person_age": int(form["person_age"]),
        "person_gender": form["person_gender"],
        "person_education": form["person_education"],
        "person_income": float(form["person_income"]),
        "person_emp_exp": int(form["person_emp_exp"]),
        "person_home_ownership": form["person_home_ownership"],
        "loan_amnt": float(form["loan_amnt"]),
        "loan_intent": form["loan_intent"],
        "loan_int_rate": float(form["loan_int_rate"]),
        "loan_percent_income": float(form["loan_percent_income"]),
        "cb_person_cred_hist_length": int(form["cb_person_cred_hist_length"]),
        "credit_score": int(form["credit_score"]),
        "previous_loan_defaults_on_file": form["previous_loan_defaults_on_file"],
    }

    X = pd.DataFrame([features])
    pred = int(pipe.predict(X)[0])
    proba = float(pipe.predict_proba(X)[0].max()) if hasattr(pipe, "predict_proba") else None

    return render_template(
        "index.html",
        result={
            "prediction": pred,
            "label": "Approved ✅" if pred == 1 else "Rejected ❌",
            "confidence": round(proba, 4) if proba is not None else None,
        },
    )

if __name__ == "__main__":
    app.run(debug=True, port=5050)