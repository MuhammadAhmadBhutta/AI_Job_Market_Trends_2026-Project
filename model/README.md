# Model Training (Salary Prediction)

This folder contains the training script used to generate the model artifacts used by the FastAPI server.

## Train

The script expects the dataset CSV to exist at one of these locations:

- `./AI_Job_Market_Trends_2026.csv` (project root)
- `./Dataset/AI_Job_Market_Trends_2026.csv` (Dataset folder)

Run:

```bash
python model/train_model.py
```

## What the script does

1. Loads the dataset and normalizes column names to the canonical schema.
2. Builds preprocessing:
   - categorical features: most-frequent imputation + one-hot encoding
   - numeric features: median imputation
3. Splits data into train/test (80/20).
4. Trains multiple regressors:
   - Linear Regression
   - Random Forest
   - XGBoost (XGBRegressor)
5. Selects the best model by R2 score.
6. Saves artifacts:
   - `model/best_model.pkl`
   - `model/preprocessor.pkl`

## Output Artifacts (required for the server)

The FastAPI server (`main.py`) will fail at startup if these are missing:

- `model/best_model.pkl`
- `model/preprocessor.pkl`

