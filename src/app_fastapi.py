from typing import Any, Dict, Optional
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, Form, Request
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from starlette.templating import Jinja2Templates
from pydantic import BaseModel

# Setup paths
BASE_DIR = Path(__file__).resolve().parent  # .../src
ROOT_DIR = BASE_DIR.parent  # project root
MODEL_PATH = ROOT_DIR / "model" / "pipeline.joblib"
TEMPLATE_DIR = ROOT_DIR / "templates"
STATIC_DIR = ROOT_DIR / "static"

# Initialize FastAPI app
app = FastAPI(title="Loan Approval API", description="ML Loan Approval Classifier")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Load model
pipe = joblib.load(MODEL_PATH)

# Setup templates
templates = Jinja2Templates(directory=str(TEMPLATE_DIR))


class PredictRequest(BaseModel):
    features: Dict[str, Any]


class PredictResponse(BaseModel):
    prediction: int
    label: str
    confidence: Optional[float] = None


@app.get("/")
async def root(request: Request):
    """Serve the HTML form"""
    return templates.TemplateResponse(
        "index.html",
        {"request": request, "result": None}
    )


@app.post("/predict")
async def predict_form(
    request: Request,
    person_age: int = Form(...),
    person_gender: str = Form(...),
    person_education: str = Form(...),
    person_income: float = Form(...),
    person_emp_exp: int = Form(...),
    person_home_ownership: str = Form(...),
    loan_amnt: float = Form(...),
    loan_intent: str = Form(...),
    loan_int_rate: float = Form(...),
    loan_percent_income: float = Form(...),
    cb_person_cred_hist_length: int = Form(...),
    credit_score: int = Form(...),
    previous_loan_defaults_on_file: str = Form(...),
):
    """Handle form submission from HTML UI"""
    try:
        features = {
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

        X = pd.DataFrame([features])
        pred = int(pipe.predict(X)[0])
        proba = float(pipe.predict_proba(X)[0].max()) if hasattr(pipe, "predict_proba") else None

        result = {
            "prediction": pred,
            "label": "Approved ✅" if pred == 1 else "Rejected ❌",
            "confidence": round(proba, 4) if proba is not None else None,
        }

        return templates.TemplateResponse(
            "index.html",
            {"request": request, "result": result}
        )
    except Exception as e:
        result = {
            "prediction": None,
            "label": f"Error: {str(e)}",
            "confidence": None,
        }
        return templates.TemplateResponse(
            "index.html",
            {"request": request, "result": result}
        )


@app.post("/api/predict", response_model=PredictResponse)
def predict_json(req: PredictRequest):
    """JSON API endpoint for programmatic access"""
    X = pd.DataFrame([req.features])
    pred = int(pipe.predict(X)[0])
    proba = float(pipe.predict_proba(X)[0].max()) if hasattr(pipe, "predict_proba") else None

    return PredictResponse(
        prediction=pred,
        label="Approved" if pred == 1 else "Rejected",
        confidence=proba,
    )


@app.get("/health")
def health():
    """Health check endpoint"""
    return {"status": "healthy", "message": "Loan Approval API is running"}
