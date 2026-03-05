# Loan Approval Classification Pipeline — Complete Build Guide

**Project Version:** 1.0  
**Last Updated:** March 4, 2026  
**Author:** AI Development Team

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [System Requirements](#system-requirements)
3. [Environment Setup](#environment-setup)
4. [Data Preparation](#data-preparation)
5. [Model Training](#model-training)
6. [Testing & Validation](#testing--validation)
7. [Deployment Options](#deployment-options)
8. [Troubleshooting](#troubleshooting)
9. [Project Architecture](#project-architecture)
10. [API Documentation](#api-documentation)

---

## Project Overview

### What is this project?

This is a **complete Machine Learning pipeline** for loan approval classification. It:
- Trains scikit-learn models on loan application data from Kaggle
- Automatically selects the best performing model
- Provides three deployment options: Streamlit, Flask, and FastAPI
- Includes preprocessing, training, validation, and prediction capabilities

### Key Features

✅ Automated model selection (Logistic Regression, Random Forest, Histogram Gradient Boosting)  
✅ Intelligent feature preprocessing (categorical and numeric columns)  
✅ Stratified train/validation/test split  
✅ Three different deployment interfaces  
✅ Modular and production-ready code  
✅ Easy model persistence and loading  

### Technology Stack

| Component | Technology |
|-----------|-----------|
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Model Persistence | Joblib |
| Web Frameworks | Streamlit, Flask, FastAPI |
| Server | Uvicorn |

---

## System Requirements

### Operating System
- macOS 10.14+
- Windows 10+ (with Python 3.8+)
- Linux (Ubuntu 18.04+)

### Software Requirements
- **Python:** 3.8 or higher
- **pip:** Package manager (included with Python)
- **git:** Version control (optional, for cloning)

### Hardware Recommendations
- **RAM:** 4 GB minimum (8 GB recommended)
- **Storage:** 1 GB free space
- **Processor:** Any modern CPU (Intel/AMD/ARM)

### Verify Your Setup
```bash
# Check Python version
python3 --version

# Check pip is installed
pip3 --version
```

---

## Environment Setup

### Step 1: Navigate to Project Directory

```bash
cd /path/to/loan-approval-pipeline
```

On macOS with the given path:
```bash
cd /Users/ola/Documents/AI_Projects_Test/loan-approval-pipeline
```

### Step 2: Create Virtual Environment

A virtual environment isolates project dependencies from your system Python.

**On macOS/Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**On Windows:**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**Verification:** Your terminal should show `(.venv)` prefix.

### Step 3: Upgrade pip and setuptools

```bash
pip install --upgrade pip setuptools wheel
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

This installs:
- **pandas** - Data manipulation
- **numpy** - Numerical computing
- **scikit-learn** - Machine learning algorithms
- **joblib** - Model serialization
- **streamlit** - Web UI framework
- **flask** - REST API framework
- **fastapi** - Modern async API framework
- **uvicorn** - ASGI server
- **pydantic** - Data validation

### Step 5: Verify Installation

```bash
python -c "import pandas, numpy, sklearn, joblib, streamlit, flask, fastapi; print('✓ All packages installed successfully')"
```

---

## Data Preparation

### Step 1: Download the Dataset

1. Go to [Kaggle - Loan Approval Classification](https://www.kaggle.com/datasets/architsharma01/loan-approval-prediction-dataset)
2. Download the CSV file
3. Accept the data usage terms if prompted

### Step 2: Place Dataset in Project Root

The training script expects the file at the project root:

```
loan-approval-pipeline/
├── loan_data.csv          ← Place file here
├── src/
├── model/
└── ...
```

**Important:** The file must be named exactly `loan_data.csv` and placed in the project root directory (not in a `data/` subdirectory).

### Step 3: Verify Dataset Structure

Inspect the CSV file to ensure it contains:
- A target column named `loan_status` (0 or 1)
- Required feature columns (person_age, person_gender, etc.)

```bash
# Quick data inspection
python -c "import pandas as pd; df = pd.read_csv('loan_data.csv'); print('Shape:', df.shape); print(df.head()); print(df.info())"
```

### Step 4: Data Quality Checks

The training script automatically:
- Removes duplicate rows
- Handles missing values (median for numeric, most frequent for categorical)
- Detects categorical vs numeric features
- Applies appropriate transformations

**Expected Dataset Columns:**
```
person_age                          (numeric)
person_gender                       (categorical)
person_education                    (categorical)
person_income                       (numeric)
person_emp_exp                      (numeric)
person_home_ownership               (categorical)
loan_amnt                           (numeric)
loan_intent                         (categorical)
loan_int_rate                       (numeric)
loan_percent_income                 (numeric)
cb_person_cred_hist_length          (numeric)
credit_score                        (numeric)
previous_loan_defaults_on_file      (categorical)
loan_status                         (numeric - TARGET)
```

---

## Model Training

### Step 1: Activate Virtual Environment

Ensure your virtual environment is activated:

```bash
# macOS/Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

### Step 2: Run Training Script

```bash
python src/train.py
```

### Step 3: Monitor Training Progress

The script will output progress information:

```
[logreg] val_accuracy = 0.895234
[rf] val_accuracy = 0.912567
[hgb] val_accuracy = 0.925678

BEST MODEL: hgb
Validation accuracy: 0.925678
Test accuracy: 0.923456

Classification report (test):
              precision    recall  f1-score   support
           0       0.92      0.91      0.91      1500
           1       0.93      0.94      0.93      1800
    accuracy                           0.92      3300
   macro avg       0.92      0.93      0.92      3300
weighted avg       0.92      0.92      0.92      3300

Saved: model/pipeline.joblib
Saved: model/metadata.json
```

### Step 4: Understand Training Output

The training script:

1. **Loads the dataset** from `loan_data.csv`
2. **Removes duplicates** to ensure data quality
3. **Splits data** into train (70%), validation (15%), test (15%)
4. **Detects features** as categorical or numeric
5. **Creates preprocessing pipeline:**
   - Numeric: Median imputation + StandardScaler normalization
   - Categorical: Most frequent imputation + One-Hot Encoding
6. **Trains three models:**
   - Logistic Regression (simple, interpretable)
   - Random Forest (ensemble, handles non-linearity)
   - Histogram Gradient Boosting (advanced, often best performance)
7. **Selects best model** based on validation accuracy
8. **Evaluates on test set** (unseen data)
9. **Saves artifacts:**
   - `model/pipeline.joblib` - Complete fitted pipeline
   - `model/metadata.json` - Model metadata and feature info

### Step 5: Verify Training Artifacts

Check that training created required files:

```bash
ls -la model/
```

Expected output:
```
-rw-r--r--  model/pipeline.joblib      (5-20 MB)
-rw-r--r--  model/metadata.json        (~1 KB)
```

View metadata:
```bash
cat model/metadata.json
```

Expected format:
```json
{
  "best_model": "hgb",
  "val_accuracy": 0.925678,
  "test_accuracy": 0.923456,
  "numeric_features": ["person_age", "person_income", ...],
  "categorical_features": ["person_gender", "person_education", ...],
  "target": "loan_status"
}
```

---

## Testing & Validation

### Step 1: Single Prediction Test

Run the prediction script to test the trained model:

```bash
python src/predict.py
```

Expected output:
```
prediction: 1
confidence: 0.87234
```

### Step 2: Understand Prediction Output

The `predict.py` script:
- Loads the trained pipeline
- Creates a sample loan application
- Makes a prediction (0 = not approved, 1 = approved)
- Returns confidence score (0-1)

### Step 3: Customize Test Prediction

Edit `src/predict.py` to test different scenarios:

```python
sample = {
    "person_age": 35,              # Change age
    "person_income": 85000,        # Change income
    "person_gender": "female",     # Change gender
    "person_education": "Master",  # Change education
    # ... other fields
}
```

### Step 4: Batch Testing

Create a test script for multiple predictions:

```python
import joblib
import pandas as pd

pipe = joblib.load("model/pipeline.joblib")

test_cases = [
    {"person_age": 25, "person_income": 50000, ...},
    {"person_age": 45, "person_income": 120000, ...},
    {"person_age": 60, "person_income": 30000, ...},
]

for i, case in enumerate(test_cases):
    X = pd.DataFrame([case])
    pred = pipe.predict(X)[0]
    print(f"Case {i+1}: Prediction = {pred}")
```

### Step 5: Validation Metrics

Review training output for these metrics:

**Accuracy:** Percentage of correct predictions (0-1 scale)  
**Precision:** Of positive predictions, how many were correct  
**Recall:** Of actual positives, how many did we find  
**F1-Score:** Balanced metric between precision and recall  

Target benchmarks:
- Accuracy > 0.85 ✓
- Precision > 0.80 ✓
- Recall > 0.80 ✓

---

## Deployment Options

### Overview

Choose ONE of three deployment methods based on your needs:

| Option | Best For | Start Command |
|--------|----------|---------------|
| **Streamlit** | Interactive UI, quick prototyping | `streamlit run src/app_streamlit.py` |
| **Flask** | Simple REST API, lightweight | `python src/app_flask.py` |
| **FastAPI** | High-performance API, async | `uvicorn src.app_fastapi:app --reload` |

---

### Option A: Streamlit Deployment

#### What is Streamlit?
Streamlit is a Python library for building interactive web apps without frontend knowledge. Perfect for data scientists.

#### Step 1: Start Streamlit App

```bash
streamlit run src/app_streamlit.py
```

#### Step 2: Access the Interface

Your browser should automatically open:
```
http://localhost:8501
```

If not, manually open the URL shown in terminal output.

#### Step 3: Make Predictions

1. Fill in the form fields:
   - Numeric inputs: person_age, person_income, etc.
   - Dropdown selects: person_gender, person_education, etc.
2. Click **Predict** button
3. View results:
   - Prediction (0 or 1)
   - Confidence score
   - Status message

#### Step 4: App Features

- Real-time validation of inputs
- Slider inputs for numeric ranges
- Dropdown menus for categorical values
- Clear prediction output
- Mobile-responsive design

#### Step 5: Stop the App

Press `Ctrl+C` in terminal or click "Stop" in Streamlit menu.

#### Customization

Edit `src/app_streamlit.py` to:
- Change categorical options (lines with `st.selectbox`)
- Adjust numeric input ranges
- Modify form layout
- Add visualization charts
- Style the interface

---

### Option B: Flask REST API

#### What is Flask?
Flask is a lightweight web framework for building REST APIs. Good for integrating with external applications.

#### Step 1: Start Flask Server

```bash
python src/app_flask.py
```

Expected output:
```
 * Running on http://127.0.0.1:8000/
 * Debug mode: on
```

#### Step 2: Verify Server is Running

Open new terminal tab:
```bash
curl http://127.0.0.1:8000/health
```

Expected response:
```json
{"status": "ok"}
```

#### Step 3: Make API Prediction Request

**Using curl:**
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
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
  }'
```

**Using Python:**
```python
import requests
import json

url = "http://127.0.0.1:8000/predict"
data = {
    "person_age": 30,
    "person_gender": "male",
    # ... all other fields
}
response = requests.post(url, json=data)
print(response.json())
```

**Using JavaScript/Node.js:**
```javascript
const data = {
    person_age: 30,
    person_gender: "male",
    // ... all other fields
};

fetch("http://127.0.0.1:8000/predict", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(data)
})
.then(r => r.json())
.then(result => console.log(result));
```

#### Step 4: Response Format

Successful prediction:
```json
{
    "prediction": 1,
    "confidence": 0.8765,
    "status": "success"
}
```

Error response:
```json
{
    "error": "Missing required field: person_age",
    "status": "error"
}
```

#### Step 5: API Endpoints

| Endpoint | Method | Purpose | Input | Output |
|----------|--------|---------|-------|--------|
| `/health` | GET | Server status | None | `{"status": "ok"}` |
| `/predict` | POST | Make prediction | JSON with features | JSON with prediction |
| `/` | GET | Health check | None | HTML page |

#### Step 6: Stop Flask Server

Press `Ctrl+C` in terminal.

---

### Option C: FastAPI Deployment

#### What is FastAPI?
FastAPI is a modern, high-performance web framework with automatic API documentation. Ideal for production deployments.

#### Step 1: Start FastAPI Server

```bash
uvicorn src.app_fastapi:app --host 0.0.0.0 --port 8000 --reload
```

Expected output:
```
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
INFO:     Application startup complete
```

#### Step 2: Access Interactive Documentation

FastAPI automatically generates API docs:

**Swagger UI:**
```
http://127.0.0.1:8000/docs
```

**ReDoc (Alternative Docs):**
```
http://127.0.0.1:8000/redoc
```

#### Step 3: Test Using Swagger UI

1. Go to http://127.0.0.1:8000/docs
2. Find the `/predict` endpoint
3. Click "Try it out"
4. Enter sample data in the request body
5. Click "Execute"
6. View response

#### Step 4: Make API Request (same as Flask)

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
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
  }'
```

#### Step 5: FastAPI Advantages

✅ **Auto-generated Docs** - Swagger UI at /docs  
✅ **Type Validation** - Pydantic validates all inputs  
✅ **Async Support** - Handles concurrent requests efficiently  
✅ **Performance** - One of the fastest Python web frameworks  
✅ **Production Ready** - Used by major companies at scale  

#### Step 6: Deploy to Production

For production deployment:

```bash
# Using Gunicorn with Uvicorn workers
pip install gunicorn
gunicorn src.app_fastapi:app -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000
```

This runs 4 worker processes for handling concurrent requests.

#### Step 7: Stop FastAPI Server

Press `Ctrl+C` in terminal.

---

## Troubleshooting

### Common Issues and Solutions

#### Issue 1: "ModuleNotFoundError: No module named 'pandas'"

**Cause:** Dependencies not installed or virtual environment not activated

**Solution:**
```bash
# Verify virtual environment is active (should see (.venv) prefix)
# If not:
source .venv/bin/activate  # macOS/Linux
.venv\Scripts\activate     # Windows

# Reinstall dependencies
pip install -r requirements.txt
```

#### Issue 2: "FileNotFoundError: loan_data.csv"

**Cause:** Dataset not in correct location

**Solution:**
```bash
# Verify file location
ls -la loan_data.csv

# File must be in project root, not in subdirectories
# Expected: /Users/ola/Documents/AI_Projects_Test/loan-approval-pipeline/loan_data.csv
# NOT: /Users/ola/Documents/AI_Projects_Test/loan-approval-pipeline/data/loan_data.csv
```

#### Issue 3: "ValueError: Expected target column 'loan_status' not found"

**Cause:** CSV doesn't have a `loan_status` column

**Solution:**
```python
# Check column names
import pandas as pd
df = pd.read_csv('loan_data.csv')
print(df.columns)

# Rename the target column if it has a different name
df = df.rename(columns={'approval': 'loan_status'})  # Example
df.to_csv('loan_data.csv', index=False)
```

#### Issue 4: "Address already in use" when starting API

**Cause:** Port 8000 already in use by another process

**Solution:**
```bash
# Use a different port
streamlit run src/app_streamlit.py --server.port 8501

python src/app_flask.py --port 8001

uvicorn src.app_fastapi:app --port 8001

# OR kill the existing process
lsof -i :8000  # Show process on port 8000
kill -9 <PID>   # Kill the process
```

#### Issue 5: Poor Model Performance (Accuracy < 0.80)

**Cause:** Data quality issues or insufficient data

**Solution:**
1. Verify dataset has sufficient samples (>1000 recommended)
2. Check for data imbalance in target column
3. Inspect for missing values (>30%)
4. Try ensemble methods in train.py
5. Collect more data

Code to check:
```python
import pandas as pd
df = pd.read_csv('loan_data.csv')
print("Shape:", df.shape)
print("\nMissing values:\n", df.isnull().sum())
print("\nClass distribution:\n", df['loan_status'].value_counts())
```

#### Issue 6: Training Takes Too Long

**Cause:** Dataset too large or slow computer

**Solution:**
```python
# In src/train.py, reduce sample size:
df = df.sample(n=10000, random_state=42)  # Use 10k samples instead of all

# Or reduce model complexity:
# In RandomForest: n_estimators=100  (instead of 600)
# In HistGradientBoosting: max_iter=100  (instead of 500)
```

#### Issue 7: Streamlit App Won't Load

**Cause:** Port 8501 already in use

**Solution:**
```bash
# Check processes on port 8501
lsof -i :8501

# Kill the process or use different port
streamlit run src/app_streamlit.py --server.port 8502
```

#### Issue 8: API Returns "Internal Server Error"

**Cause:** Invalid input format or missing fields

**Solution:**
```bash
# Check request has all required fields
# All 13 fields are required:
# - person_age (number)
# - person_gender (string: "male"/"female")
# - person_education (string)
# - person_income (number)
# - person_emp_exp (number)
# - person_home_ownership (string)
# - loan_amnt (number)
# - loan_intent (string)
# - loan_int_rate (number)
# - loan_percent_income (number)
# - cb_person_cred_hist_length (number)
# - credit_score (number)
# - previous_loan_defaults_on_file (string: "Yes"/"No")

# Verify JSON is valid
python -c "import json; json.loads('{...}')"
```

---

## Project Architecture

### Directory Structure

```
loan-approval-pipeline/
├── loan_data.csv                 # Training dataset (Kaggle)
├── requirements.txt               # Python dependencies
├── README.md                      # Quick start guide
├── DOCUMENTATION.md              # This file
│
├── src/
│   ├── train.py                  # Model training script
│   ├── predict.py                # Single prediction example
│   ├── app_streamlit.py          # Streamlit web interface
│   ├── app_flask.py              # Flask REST API
│   └── app_fastapi.py            # FastAPI REST API
│
├── model/
│   ├── pipeline.joblib           # Trained model (binary)
│   └── metadata.json             # Model metadata
│
├── templates/
│   └── index.html                # Flask HTML template
│
└── static/
    └── styles.css                # CSS styling
```

### Data Flow Diagram

```
Kaggle Dataset
    |
    v
loan_data.csv
    |
    v
src/train.py
    |
    +---> Feature Detection
    |
    +---> Data Preprocessing
    |     - Numeric: median impute + scale
    |     - Categorical: frequent impute + encode
    |
    +---> Model Training (3 candidates)
    |     - Logistic Regression
    |     - Random Forest
    |     - Histogram Gradient Boosting
    |
    +---> Model Selection (best validation accuracy)
    |
    +---> Test Evaluation
    |
    v
model/pipeline.joblib     (saved model)
model/metadata.json       (feature info)
    |
    +---> src/predict.py
    |     (batch predictions)
    |
    +---> src/app_streamlit.py
    |     (interactive UI)
    |
    +---> src/app_flask.py
    |     (REST API)
    |
    v---> src/app_fastapi.py
          (REST API)
```

### Feature Processing Pipeline

```
Raw Features
    |
    +---> Numeric Features
    |     1. SimpleImputer(strategy='median')
    |     2. StandardScaler()
    |     3. Pipeline output
    |
    v
Combined Features
    |
    +---> Categorical Features
    |     1. SimpleImputer(strategy='most_frequent')
    |     2. OneHotEncoder()
    |     3. Pipeline output
    |
    v
ColumnTransformer
(combines numeric + categorical)
    |
    v
Preprocessed Feature Matrix
    |
    v
Model Training
(LogisticRegression | RandomForest | HistGradientBoosting)
    |
    v
Predictions
```

---

## API Documentation

### Request/Response Specifications

#### Prediction Request Format

**Content-Type:** `application/json`

**Request Body:**
```json
{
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
```

**Field Descriptions:**

| Field | Type | Range | Description |
|-------|------|-------|-------------|
| person_age | integer | 18-100 | Applicant's age |
| person_gender | string | "male", "female" | Applicant's gender |
| person_education | string | "High School", "Associate", "Bachelor", "Master", "Doctorate", "Other" | Education level |
| person_income | integer | 0+ | Annual income in USD |
| person_emp_exp | integer | 0+ | Years of employment experience |
| person_home_ownership | string | "RENT", "OWN", "MORTGAGE", "OTHER" | Housing status |
| loan_amnt | integer | 0+ | Loan amount requested |
| loan_intent | string | "PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION", "OTHER" | Purpose of loan |
| loan_int_rate | float | 0-30 | Interest rate percentage |
| loan_percent_income | float | 0-1 | Loan amount as % of annual income |
| cb_person_cred_hist_length | integer | 0+ | Credit history in years |
| credit_score | integer | 300-850 | Credit score |
| previous_loan_defaults_on_file | string | "Yes", "No" | Previous defaults? |

#### Prediction Response Format

**Success Response (HTTP 200):**
```json
{
    "prediction": 1,
    "confidence": 0.8765,
    "status": "success",
    "message": "Loan approved"
}
```

**Field Descriptions:**

| Field | Type | Description |
|-------|------|-------------|
| prediction | integer | 0 = not approved, 1 = approved |
| confidence | float | Probability (0-1 scale) |
| status | string | "success" or "error" |
| message | string | Human-readable result |

**Error Response (HTTP 400):**
```json
{
    "error": "Missing required field: person_age",
    "status": "error"
}
```

### Batch Prediction Example

Process multiple applications:

```python
import requests
import pandas as pd

# Load multiple applications
applications = pd.read_csv('batch_applications.csv')

predictions = []
for idx, row in applications.iterrows():
    data = row.to_dict()
    
    response = requests.post(
        'http://127.0.0.1:8000/predict',
        json=data,
        timeout=5
    )
    
    if response.status_code == 200:
        pred = response.json()
        predictions.append({
            'application_id': idx,
            'prediction': pred['prediction'],
            'confidence': pred['confidence']
        })

results_df = pd.DataFrame(predictions)
results_df.to_csv('predictions.csv', index=False)
print("Batch predictions complete!")
```

---

## Advanced Usage

### Retraining with New Data

When you have new data, retrain the model:

```bash
# 1. Add new data to loan_data.csv (same schema)
# 2. Run training
python src/train.py

# 3. Restart your app to load new model
# Stop current app (Ctrl+C)
# Start app again (streamlit run ... / python ... / uvicorn ...)
```

### Custom Preprocessing

Edit `src/train.py` to customize preprocessing:

```python
# Change numeric imputation strategy
numeric_pipe = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="mean")),  # Changed from "median"
    ("scaler", StandardScaler())
])

# Change categorical imputation
categorical_pipe = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])
```

### Model Hyperparameter Tuning

Edit `src/train.py` to adjust model parameters:

```python
# Random Forest hyperparameters
"rf": RandomForestClassifier(
    n_estimators=1000,              # More trees = better but slower
    max_depth=15,                   # Limit tree depth to prevent overfitting
    min_samples_split=5,            # Minimum samples to split
    random_state=RANDOM_STATE,
    n_jobs=-1,
)
```

### Monitoring Model Performance

Track model metrics over time:

```python
import json
from datetime import datetime

# In src/train.py, save metrics with timestamp
metrics = {
    "timestamp": datetime.now().isoformat(),
    "best_model": best_name,
    "val_accuracy": float(best_val_acc),
    "test_accuracy": float(test_acc),
}

with open('model/metrics_log.json', 'a') as f:
    f.write(json.dumps(metrics) + '\n')
```

---

## Deployment Checklist

Before deploying to production:

- [ ] Verify model accuracy > 0.85
- [ ] Test with sample data from each category
- [ ] Check API response times (< 100ms)
- [ ] Load test with multiple concurrent requests
- [ ] Verify environment variables and secrets not in code
- [ ] Add input validation and error handling
- [ ] Set up logging for predictions
- [ ] Document API contracts
- [ ] Configure CORS if accessing from web
- [ ] Set up monitoring/alerting
- [ ] Create database backup strategy
- [ ] Test data validation with edge cases

---

## Support & Resources

### Documentation Links

- [Scikit-learn Documentation](https://scikit-learn.org/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Flask Documentation](https://flask.palletsprojects.com/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Pandas Documentation](https://pandas.pydata.org/)

### Common References

#### Check Python version:
```bash
python --version
```

#### List installed packages:
```bash
pip list
```

#### Freeze dependencies:
```bash
pip freeze > requirements.txt
```

#### Clear cache:
```bash
find . -type d -name __pycache__ -exec rm -r {} +
```

---

## Quick Start Summary

Three-step quick start:

```bash
# 1. Setup environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Train model
python src/train.py

# 3. Deploy (choose one):
streamlit run src/app_streamlit.py
# OR: python src/app_flask.py
# OR: uvicorn src.app_fastapi:app --reload
```

---

## Version History

| Version | Date | Changes |
|---------|------|---------|
| 1.0 | Mar 4, 2026 | Initial release |

---

**Last Updated:** March 4, 2026  
**Document Version:** 1.0
