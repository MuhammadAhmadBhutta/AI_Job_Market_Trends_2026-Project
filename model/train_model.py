from __future__ import annotations

from pathlib import Path
import pickle

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "model"
DATASET_CANDIDATES = [
    PROJECT_ROOT / "AI_Job_Market_Trends_2026.csv",
    PROJECT_ROOT / "Dataset" / "AI_Job_Market_Trends_2026.csv",
]


CANONICAL_COLUMN_MAP = {
    "job_title": "job_title",
    "company_type": "company_size",
    "country": "country",
    "remote_type": "remote_type",
    "experience_level": "experience_level",
    "years_exp": "years_experience",
    "education": "education_level",
    "skills_python": "skills_python",
    "skills_sql": "skills_sql",
    "skills_ml": "skills_ml",
    "skills_deep": "skills_deep_learning",
    "skills_cloud": "skills_cloud",
    "salary": "salary",
}


def find_dataset_path() -> Path:
    for candidate in DATASET_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Could not find AI_Job_Market_Trends_2026.csv in root or Dataset folder."
    )


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    inverse_map = {v: k for k, v in CANONICAL_COLUMN_MAP.items() if v in df.columns}
    rename_map = {source: target for source, target in inverse_map.items()}
    normalized = df.rename(columns=rename_map).copy()

    required = list(CANONICAL_COLUMN_MAP.keys())
    missing = [col for col in required if col not in normalized.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    return normalized


def build_preprocessor(categorical_cols: list[str], numeric_cols: list[str]) -> ColumnTransformer:
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("categorical", categorical_pipeline, categorical_cols),
            ("numeric", numeric_pipeline, numeric_cols),
        ]
    )


def main() -> None:
    dataset_path = find_dataset_path()
    df = pd.read_csv(dataset_path)
    df = normalize_columns(df)

    feature_cols = [
        "job_title",
        "company_type",
        "country",
        "remote_type",
        "experience_level",
        "years_exp",
        "education",
        "skills_python",
        "skills_sql",
        "skills_ml",
        "skills_deep",
        "skills_cloud",
    ]
    target_col = "salary"

    X = df[feature_cols].copy()
    y = df[target_col].copy()

    categorical_cols = [
        "job_title",
        "company_type",
        "country",
        "remote_type",
        "experience_level",
        "education",
    ]
    numeric_cols = [
        "years_exp",
        "skills_python",
        "skills_sql",
        "skills_ml",
        "skills_deep",
        "skills_cloud",
    ]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=400, random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
        ),
    }

    scores: dict[str, float] = {}
    fitted_artifacts: dict[str, tuple[ColumnTransformer, object]] = {}

    for model_name, model in models.items():
        preprocessor = build_preprocessor(categorical_cols, numeric_cols)
        X_train_processed = preprocessor.fit_transform(X_train)
        X_test_processed = preprocessor.transform(X_test)

        model.fit(X_train_processed, y_train)
        predictions = model.predict(X_test_processed)
        score = r2_score(y_test, predictions)
        scores[model_name] = score
        fitted_artifacts[model_name] = (preprocessor, model)
        print(f"{model_name} R2 Score: {score:.4f}")

    best_model_name = max(scores, key=scores.get)
    best_preprocessor, best_model = fitted_artifacts[best_model_name]

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    with open(MODEL_DIR / "best_model.pkl", "wb") as model_file:
        pickle.dump(best_model, model_file)

    with open(MODEL_DIR / "preprocessor.pkl", "wb") as prep_file:
        pickle.dump(best_preprocessor, prep_file)

    print(f"\nBest model: {best_model_name} (R2: {scores[best_model_name]:.4f})")
    print("Saved model to model/best_model.pkl")
    print("Saved preprocessor to model/preprocessor.pkl")


if __name__ == "__main__":
    main()
