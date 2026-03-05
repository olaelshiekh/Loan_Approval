# Loan Approval Classification Pipeline

End-to-end machine learning project for loan approval prediction using scikit-learn, with three deployment options:
- Streamlit UI
- Flask web app/API
- FastAPI web app/API

## Project Overview

This repository includes:
- Data preprocessing and model training pipeline (`src/train.py`)
- Prediction script for quick local testing (`src/predict.py`)
- Three serving apps:
	- `src/app_streamlit.py`
	- `src/app_flask.py`
	- `src/app_fastapi.py`
- Shared HTML/CSS UI under `templates/` and `static/`

The model is trained on the Kaggle loan approval dataset and predicts whether a loan is approved (`loan_status`).

## Project Structure

```text
loan-approval-pipeline/
├── loan_data.csv
├── requirements.txt
├── README.md
├── src/
│   ├── train.py
│   ├── predict.py
│   ├── app_streamlit.py
│   ├── app_flask.py
│   └── app_fastapi.py
├── templates/
│   └── index.html
└── static/
		└── styles.css
```

## Setup

### 1) Create and activate virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

### 3) Add dataset

Place the dataset file as:

```text
loan_data.csv
```

at the project root.

The training script expects a target column named `loan_status`.

## Train the Model

```bash
python src/train.py
```

This creates model artifacts in:
- `model/pipeline.joblib`
- `model/metadata.json`

## Run Local Prediction

```bash
python src/predict.py
```

## Run the Apps

### Streamlit UI

```bash
streamlit run src/app_streamlit.py
```

### Flask App

```bash
python src/app_flask.py
```

### FastAPI App

```bash
uvicorn src.app_fastapi:app --host 0.0.0.0 --port 8000 --reload
```

FastAPI docs:
- `http://127.0.0.1:8000/docs`

## API Example

```bash
curl -X POST http://127.0.0.1:8000/api/predict \
	-H "Content-Type: application/json" \
	-d '{
		"features": {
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
			"previous_loan_defaults_on_file": "No"
		}
	}'
```

## UI Screenshots

### FastAPI UI

![FastAPI UI](FastAPI.png)

### Flask API UI

![Flask API UI](FlaskAPI.png)

### Streamlit UI

![Streamlit UI](StreamlitUI.png)

## Notes

- Very high test accuracy can happen on synthetic or highly separable datasets.
- Perfect accuracy on truly unseen real-world data is not guaranteed.
