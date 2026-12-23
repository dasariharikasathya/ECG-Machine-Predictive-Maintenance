# Predictive Maintenance of ECG Machine (Machine Learning)

This project demonstrates an end-to-end machine learning pipeline in Python to predict **ECG machine failure / maintenance need**.

It includes:
- Realistic **synthetic dataset generation** (with missing values + categorical fields)
- **Preprocessing** (imputation, scaling, one-hot encoding)
- Model comparison: **Logistic Regression, Random Forest, Decision Tree, SVM**
- Evaluation: accuracy, precision, recall, F1-score, and **confusion matrix**
- Visualization: **feature importance**, confusion matrix heatmap, accuracy comparison chart
- **Best model selection** and explanation (based on F1-score)
- Prediction system
- Optional UI using **Streamlit**

## Folder Structure
- `train_and_evaluate.py`: generates data, trains models, evaluates, saves the best model
- `app.py`: Streamlit UI to enter new machine readings and get predictions
- `predict.py`: small helper for CLI predictions (loads saved model)
- `data/`: generated dataset CSV
- `artifacts/`: saved best model + feature schema
- `outputs/`: plots and evaluation artifacts

## Setup

1. Open PowerShell in this folder:
   - `C:\Users\shrav\Downloads\machine learning\ecg_predictive_maintenance`

2. Create a virtual environment (recommended):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

## Train + Evaluate (generates dataset + plots)
Run:
```powershell
python train_and_evaluate.py
```

Expected outputs:
- `data/ecg_machine_dataset.csv`
- `artifacts/best_model.joblib`
- `artifacts/feature_schema.json`
- Plots under `outputs/` (PNG files)

## Run the Streamlit UI (optional)
```powershell
streamlit run app.py
```

Then open the URL shown in the terminal (usually `http://localhost:8501`).

## How to use predictions (quick CLI)
```powershell
python predict.py
```

This prints an example prediction using the saved best model.

