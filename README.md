# Predictive Maintenance for Engine Condition

This repository implements the Great Learning AIML Predictive Maintenance capstone. It uses six engine sensor readings to classify the recorded engine condition.

## Target convention

The published descriptions of this dataset use `Engine Condition = 0` for fault/unhealthy and `1` for healthy/no failure. The project report documents the conflicting example wording in the supplied capstone brief.

## Reproducible pipeline

```text
data/engine_data.csv
        |
        v
src/validate_data.py -> src/prepare_data.py -> src/train.py
                                                   |
                                                   v
                                      models/best_xgboost.joblib
```

Run locally after installing `requirements.txt`:

```bash
python src/validate_data.py
python src/prepare_data.py
python src/train.py
streamlit run app.py
```

The GitHub Actions workflow at `.github/workflows/pipeline.yml` runs validation, preparation, tuning, MLflow tracking, and model persistence on every push to `main` and can also be started manually. The workflow commits the latest model artifact and decision threshold so the Streamlit app can load them.

## Model evaluation

The final pipeline selects the XGBoost operating threshold from training out-of-fold macro-F1. The committed CI run records its metrics in `models/metrics.json`. Macro-F1 is reported together with fault-class F1, fault recall, healthy-class F1, accuracy, and the threshold so the false-alarm trade-off remains visible.

## Deployment

To deploy on Streamlit Community Cloud, select this repository, choose `main`, and set the app file to `app.py`. Streamlit installs the dependencies from `requirements.txt`; the committed model files under `models/` are loaded at runtime.
