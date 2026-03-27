# AI Job Market Trends 2026 - Salary Prediction System

This project is a **FastAPI** web app that predicts expected salary from an input job profile (role, education, experience, and selected skills).

## Features

- Web UI (`GET /`) to choose inputs and see the predicted salary.
- Prediction API (`POST /predict`) that returns JSON with the estimated salary.
- Training script (`python model/train_model.py`) that:
  - preprocesses categorical and numeric features
  - trains multiple regressors
  - saves the best model + preprocessor as pickles in `model/`

## Demo / Credits

Video/guide credit: **CODE WITH BHUTTA G**

YouTube Channel: https://www.youtube.com/@CODEWITHBHUTTAG

Subscrble my Channel to learn AI and Data Science by Hands on Projects

## Tech Stack

- Backend: **FastAPI**, **Jinja2** (HTML rendering), **Pydantic**
- ML: **scikit-learn**, **XGBoost**
- Frontend: **Tailwind CSS** (CDN) + small **JS** for UX

## Requirements

Run:

```bash
pip install -r requirements.txt
```

Dependencies are listed in `requirements.txt`:

- fastapi
- uvicorn
- pandas
- scikit-learn
- xgboost
- jinja2
- python-multipart

## Dataset

The app expects a CSV named:

- `AI_Job_Market_Trends_2026.csv`

It can be located in either of these places:

- Project root: `./AI_Job_Market_Trends_2026.csv`
- Dataset folder: `./Dataset/AI_Job_Market_Trends_2026.csv`

### Required columns

Training/normalization expects these columns (after normalization):

- `job_title`
- `company_type`
- `country`
- `remote_type`
- `experience_level`
- `years_exp`
- `education`
- `skills_python`
- `skills_sql`
- `skills_ml`
- `skills_deep`
- `skills_cloud`
- `salary`

## Training (Generate Model Artifacts)

Before starting the server, you must create:

- `model/best_model.pkl`
- `model/preprocessor.pkl`

Run:

```bash
python model/train_model.py
```

This script trains multiple models (Linear Regression, Random Forest, XGBoost), prints each model’s R2, selects the best one, and saves the artifacts.

## Run the Web App

```bash
uvicorn main:app --reload
```

Then open:

- `http://127.0.0.1:8000/`

## UI Theme

The home page (`/`) includes a **Theme** dropdown:

- `System`
- `Light`
- `Dark`

The selection is saved in the browser (`localStorage`) and controls the Tailwind `dark` class.

## Startup Notes

When the server starts, `main.py`:

1. Loads `model/best_model.pkl` and `model/preprocessor.pkl`
2. Loads the dataset CSV to build the dropdown options and default selections shown in the UI

## API Reference

### 1) Home Page

- `GET /`
- Returns: HTML page rendered from `templates/index.html`

### 2) Predict Salary

- `POST /predict`
- Content-Type: `application/json`
- Returns: JSON

#### Request body

```json
{
  "job_title": "AI Engineer",
  "education": "Bachelor",
  "years_exp": 2,
  "skills_python": 1,
  "skills_sql": 0,
  "skills_ml": 1,
  "skills_deep": 0,
  "skills_cloud": 0,
  "company_type": "Startup",
  "country": "Germany",
  "remote_type": "Remote",
  "experience_level": "Entry"
}
```

Notes:

- `skills_*` must be integers `0` or `1`.
- `years_exp` must be a number between `0` and `60`.
- `company_type`, `country`, `remote_type`, and `experience_level` are optional in the schema; if omitted, the app uses defaults derived from the dataset modes.

#### Response

```json
{
  "predicted_salary": 123456.78,
  "currency_hint": "USD"
}
```

## Project Structure

- `main.py` - FastAPI app, UI route, and `/predict` endpoint
- `model/train_model.py` - training pipeline + artifact export
- `templates/index.html` - the UI page
- `model/` - saved pickles: `best_model.pkl`, `preprocessor.pkl`

