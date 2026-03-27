from __future__ import annotations

from pathlib import Path
import pickle
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_ROOT / "model"
TEMPLATES_DIR = PROJECT_ROOT / "templates"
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


class PredictInput(BaseModel):
    job_title: str
    education: str
    years_exp: float = Field(ge=0, le=60)
    skills_python: int = Field(default=0, ge=0, le=1)
    skills_sql: int = Field(default=0, ge=0, le=1)
    skills_ml: int = Field(default=0, ge=0, le=1)
    skills_deep: int = Field(default=0, ge=0, le=1)
    skills_cloud: int = Field(default=0, ge=0, le=1)
    company_type: str | None = None
    country: str | None = None
    remote_type: str | None = None
    experience_level: str | None = None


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
    return normalized


def load_artifacts() -> tuple[Any, Any]:
    model_path = MODEL_DIR / "best_model.pkl"
    preprocessor_path = MODEL_DIR / "preprocessor.pkl"
    if not model_path.exists() or not preprocessor_path.exists():
        raise FileNotFoundError(
            "Model artifacts not found. Run: python model/train_model.py"
        )

    with open(model_path, "rb") as model_file:
        model = pickle.load(model_file)
    with open(preprocessor_path, "rb") as prep_file:
        preprocessor = pickle.load(prep_file)

    return model, preprocessor


app = FastAPI(title="Salary Prediction System")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

model, preprocessor = load_artifacts()
dataset_df = normalize_columns(pd.read_csv(find_dataset_path()))

dropdown_options = {
    "job_titles": sorted(dataset_df["job_title"].dropna().astype(str).unique().tolist()),
    "educations": sorted(dataset_df["education"].dropna().astype(str).unique().tolist()),
    "company_types": sorted(dataset_df["company_type"].dropna().astype(str).unique().tolist()),
    "countries": sorted(dataset_df["country"].dropna().astype(str).unique().tolist()),
    "remote_types": sorted(dataset_df["remote_type"].dropna().astype(str).unique().tolist()),
    "experience_levels": sorted(
        dataset_df["experience_level"].dropna().astype(str).unique().tolist()
    ),
}

default_context = {
    "company_type": dataset_df["company_type"].mode().iloc[0],
    "country": dataset_df["country"].mode().iloc[0],
    "remote_type": dataset_df["remote_type"].mode().iloc[0],
    "experience_level": dataset_df["experience_level"].mode().iloc[0],
}


@app.get("/", response_class=HTMLResponse)
def read_index(request: Request) -> HTMLResponse:
    # `Jinja2Templates.TemplateResponse` expects: (request, name, context=...)
    # Passing context as the second positional argument causes Jinja2 to treat the
    # dict as the template "name", which breaks template loading.
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "job_titles": dropdown_options["job_titles"],
            "educations": dropdown_options["educations"],
            "company_types": dropdown_options["company_types"],
            "countries": dropdown_options["countries"],
            "remote_types": dropdown_options["remote_types"],
            "experience_levels": dropdown_options["experience_levels"],
            "defaults": default_context,
        },
    )


@app.post("/predict")
def predict_salary(payload: PredictInput) -> JSONResponse:
    try:
        features = {
            "job_title": payload.job_title,
            "company_type": payload.company_type or default_context["company_type"],
            "country": payload.country or default_context["country"],
            "remote_type": payload.remote_type or default_context["remote_type"],
            "experience_level": payload.experience_level
            or default_context["experience_level"],
            "years_exp": payload.years_exp,
            "education": payload.education,
            "skills_python": payload.skills_python,
            "skills_sql": payload.skills_sql,
            "skills_ml": payload.skills_ml,
            "skills_deep": payload.skills_deep,
            "skills_cloud": payload.skills_cloud,
        }
        input_df = pd.DataFrame([features])
        transformed = preprocessor.transform(input_df)
        prediction = float(model.predict(transformed)[0])
        return JSONResponse(
            content={
                "predicted_salary": round(prediction, 2),
                "currency_hint": "USD",
            }
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
