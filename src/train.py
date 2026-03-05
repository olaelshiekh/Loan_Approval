import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

RANDOM_STATE = 42


def main():
    data_path = Path("loan_data.csv")
    out_dir = Path("model")
    out_dir.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        raise FileNotFoundError(
            "Dataset not found. Place the Kaggle file at: data/loan_data.csv"
        )

    df = pd.read_csv(data_path)

    target_col = "loan_status"
    if target_col not in df.columns:
        raise ValueError(
            f"Expected target column '{target_col}' not found. "
            f"Columns found: {list(df.columns)}"
        )

    # Basic cleanup
    df = df.drop_duplicates()

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Split into train/val/test with stratification to preserve class ratios
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=RANDOM_STATE, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=RANDOM_STATE, stratify=y_temp
    )

    # Detect categorical vs numeric columns
    cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]

    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("cat", categorical_pipe, cat_cols),
        ],
        remainder="drop",
    )

    # Candidate models (good baselines for tabular data)
    candidates = {
        "logreg": LogisticRegression(max_iter=2000),
        "rf": RandomForestClassifier(
            n_estimators=600,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "hgb": HistGradientBoostingClassifier(
            random_state=RANDOM_STATE,
            learning_rate=0.06,
            max_iter=500,
        ),
    }

    best_name, best_pipe, best_val_acc = None, None, -1.0

    for name, clf in candidates.items():
        pipe = Pipeline(steps=[
            ("preprocess", preprocessor),
            ("model", clf),
        ])
        pipe.fit(X_train, y_train)
        val_pred = pipe.predict(X_val)
        val_acc = accuracy_score(y_val, val_pred)
        print(f"[{name}] val_accuracy = {val_acc:.6f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_name = name
            best_pipe = pipe

    # Final evaluation on holdout test set
    test_pred = best_pipe.predict(X_test)
    test_acc = accuracy_score(y_test, test_pred)

    print("\nBEST MODEL:", best_name)
    print("Validation accuracy:", best_val_acc)
    print("Test accuracy:", test_acc)
    print("\nClassification report (test):")
    print(classification_report(y_test, test_pred))

    # Save artifacts
    joblib.dump(best_pipe, out_dir / "pipeline.joblib")

    metadata = {
        "best_model": best_name,
        "val_accuracy": float(best_val_acc),
        "test_accuracy": float(test_acc),
        "numeric_features": num_cols,
        "categorical_features": cat_cols,
        "target": target_col,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    print("\nSaved: model/pipeline.joblib")
    print("Saved: model/metadata.json")


if __name__ == "__main__":
    main()
