import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

DATA_URL = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
TARGET_COL = "Outcome"
OUT_DIR = Path("artifacts")
RANDOM_STATE = 42

def build_preprocessor(numerical_cols):
    num_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    return ColumnTransformer(
        transformers=[("num", num_pipeline, numerical_cols)],
        remainder="drop"
    )

def main():
    df = pd.read_csv(DATA_URL)

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    numerical_cols = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    preprocessor = build_preprocessor(numerical_cols)

    candidates = {
        "logreg": LogisticRegression(max_iter=2000),
        "rf": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE),
    }

    best = None
    best_auc = -1.0
    best_name = None

    for name, model in candidates.items():
        pipe = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ])
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, "predict_proba") else None

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba) if y_proba is not None else float("nan")

        print(f"\nModel: {name}")
        print(f"Accuracy: {acc:.4f} | F1: {f1:.4f} | ROC-AUC: {auc:.4f}")

        if y_proba is not None and auc > best_auc:
            best_auc = auc
            best = pipe
            best_name = name

    if best is None:
        raise RuntimeError("No suitable model selected.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, OUT_DIR / "model.joblib")
    print(f"\nSaved best model '{best_name}' to {OUT_DIR/'model.joblib'}")

if __name__ == "__main__":
    main()
