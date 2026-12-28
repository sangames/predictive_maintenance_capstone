# Predictive Maintenance for Engine Condition

My capstone project for the Great Learning AI and machine learning program, still in progress. It uses six engine sensor readings to classify the recorded engine condition.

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

Run the tests with `pip install pytest && python -m pytest`.

The GitHub Actions workflow at `.github/workflows/pipeline.yml` runs validation, preparation, tuning, MLflow tracking, and model persistence on every push to `main` and can also be started manually. The workflow commits the latest model artifact and decision threshold so the Streamlit app can load them.

## Results

On test rows that were not used for training or for choosing the threshold:

| Measure | Value |
|---|---|
| Macro-F1 | 0.63 |
| Fault F1 | 0.54 |
| Fault recall | 0.55 |

So the model finds a little over half of the faulty engines. That is a modest result, and it is not good enough to act on without an inspection.

## Limits

- The data has no dates, so the model sorts engines by their recorded condition. It does not show how early a failure could be seen.
- Sources disagree on which label means faulty. This project follows the published description of the dataset.
- It is a worked example, not a maintenance tool.

## Model evaluation

The final pipeline selects the XGBoost operating threshold from training out-of-fold macro-F1. The committed CI run records its metrics in `models/metrics.json`. Macro-F1 is reported together with fault-class F1, fault recall, healthy-class F1, accuracy, and the threshold so the false-alarm trade-off remains visible.

## Deployment

To deploy on Streamlit Community Cloud, select this repository, choose `main`, and set the app file to `app.py`. Streamlit installs the dependencies from `requirements.txt`; the committed model files under `models/` are loaded at runtime.

Or run it as a container:

```bash
docker build -t engine-condition .
docker run -p 8501:8501 engine-condition
```
