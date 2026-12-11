# 🌸 Iris End-to-End MLOps Pipeline

![Python](https://img.shields.io/badge/Python-3.11-blue)
![DVC](https://img.shields.io/badge/DVC-versioned-945DD6)
![MLflow](https://img.shields.io/badge/MLflow-tracking-0194E2)
![Optuna](https://img.shields.io/badge/Optuna-tuning-blue)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED)
![CI/CD](https://img.shields.io/badge/GitHub%20Actions-CI%2FCD-2088FF)

A reproducible machine learning operations (MLOps) project built on the classic Iris classification problem. It covers the production ML lifecycle: data validation, a versioned DVC pipeline, Bayesian hyperparameter search across six models, automated multi-criteria champion selection, a quarantined test set, CI/CD quality gates, containerised serving and a Streamlit web app.

## 🎯 Problem

Classify an iris flower into **Setosa**, **Versicolor** or **Virginica** from four measurements: sepal length, sepal width, petal length and petal width (150 samples, 3 balanced classes).

## 🏛️ System Architecture

![Iris MLOps Workflow](image/workflow.png)

## 🔄 Pipeline Stages

| Stage | Script | What it does |
|---|---|---|
| 1. Ingestion | `src/data_ingestion.py` | Checks the raw CSV exists, validates required columns, drops the `Id` column |
| 2. Preprocessing | `src/data_preprocessing.py` | Removes duplicate rows, then a stratified train/test split using `params.yaml` |
| 3. Feature engineering | `src/feature_engineering.py` | Selects the four features and separates the target; scaling stays inside the model pipeline to avoid leakage |
| 4. Model building | `src/model_building.py` | Optuna search with stratified cross-validation on six models, then champion selection |
| 5. Evaluation | `src/model_evaluation.py` | Scores the champion once on the held-out test set and writes the metrics |

Run everything with:

```bash
dvc repro
```

DVC skips any stage whose code, data or parameters have not changed.

## 🏆 Model Selection

Six models compete: KNN, Decision Tree, SVM, Gaussian Naive Bayes, Random Forest and Gradient Boosting. Each is tuned with Optuna (TPE sampler) and 5-fold stratified cross-validation. Every trial is logged in MLflow, and trials that overfit are penalised during the search.

The champion is chosen automatically using rules from `params.yaml`:

1. **Overfitting filter:** train accuracy minus validation accuracy must be strictly below 5 percentage points.
2. **Accuracy tolerance:** models within 1 point of the best validation accuracy become finalists.
3. **Weighted cost:** finalists are ranked by 0.4 × model size + 0.3 × training time + 0.3 × prediction latency, each min-max normalised. The lowest cost wins.

The test set is never read during training or selection. It is used once, in `model_evaluation.py`.

## 📊 Results

### Champion model

**Selected champion:** SVM (chosen automatically by the multi-criteria rules)

| Metric | Value |
|---|---|
| Test accuracy | 100.00 % |
| Test precision (macro) | 1.0000 |
| Test recall (macro) | 1.0000 |
| Test F1 (macro) | 1.0000 |
| Validation accuracy (5-fold CV) | 97.46 % |
| Training accuracy | 97.44 % |
| Train-validation gap | -0.03 pp (limit: < 5 pp) |
| Test vs validation gap | -2.54 pp (test is higher than validation) |
| Model size | 0.0042 MB (about 4.3 KB) |
| Training time | 0.005 s |
| Prediction latency | 0.826 ms |

### Benchmark of all six models

| Model | Size (MB) | Train time (s) | Predict (ms) | Train acc % | Val acc % | Gap (pp) | Test acc % | Status |
|---|---|---|---|---|---|---|---|---|
| KNN | 0.0117 | 0.0025 | 1.775 | 96.58 | 97.46 | -0.88 | 96.67 | Finalist |
| Decision Tree | 0.0031 | 0.0027 | 0.743 | 96.58 | 94.93 | 1.65 | 93.33 | Below tolerance |
| **SVM** | 0.0042 | 0.0050 | 0.826 | 97.44 | 97.46 | -0.03 | 100.00 | **Champion** |
| Gaussian NB | 0.0021 | 0.0021 | 0.738 | 95.73 | 95.72 | 0.00 | 93.33 | Below tolerance |
| Random Forest | 0.2116 | 0.2351 | 32.678 | 98.29 | 97.43 | 0.86 | 96.67 | Finalist |
| Gradient Boosting | 1.3231 | 0.7670 | 1.719 | 100.00 | 97.43 | 2.57 | 90.00 | Finalist |

All six models passed the overfitting filter (gap below 5 pp).

### Why this model won

SVM passed the gap rule (< 5.0 pp). Four finalists (SVM, KNN, Random Forest, Gradient Boosting) were within 1.0 pp of the best validation accuracy (97.46%), and SVM had the lowest weighted cost across model size, training time and prediction latency. Final finalist ranking: SVM, KNN, Random Forest, Gradient Boosting.

### Per-class performance (test set)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Iris-setosa | 1.00 | 1.00 | 1.00 | 10 |
| Iris-versicolor | 1.00 | 1.00 | 1.00 | 10 |
| Iris-virginica | 1.00 | 1.00 | 1.00 | 10 |

### Notes

- The test set was used **once**, in `model_evaluation.py`, after the champion was already chosen from training data only.
- The test set has only 30 rows, so one misclassified flower changes accuracy by about 3.3 points. SVM's 100% test accuracy and the gap between models (for example Gradient Boosting at 90%) are partly small-sample noise.
- The negative train-validation gap means cross-validated accuracy was marginally above training accuracy, which is normal on a tiny dataset and not a sign of leakage.
- Full outputs: `reports/metrics.json`, `reports/evaluation_details.json`, `reports/model_comparison.md`.
- 
## 📁 Repository Structure

```
├── .dvc/                      # DVC configuration
├── .github/workflows/
│   └── main.yaml              # CI/CD: DVC repro, quality gate, Docker smoke test
├── data/raw/                  # Source dataset (Iris.csv)
├── reports/                   # Metrics, model comparison, selection rationale
├── src/                       # Pipeline source code (five stages above)
├── .dockerignore
├── .dvcignore
├── .gitignore
├── Dockerfile                 # Container definition
├── app.py                     # Streamlit web application
├── dvc.lock                   # Record of DVC stage executions
├── dvc.yaml                   # Pipeline definition
├── params.yaml                # Central configuration
└── requirements.txt           # Serving dependencies
```

Generated at run time (not stored in Git): `data/ingested/`, `data/processed/`, `models/` and `mlruns/`.

## ⚙️ Configuration (`params.yaml`)

| Parameter | Meaning |
|---|---|
| `test_size`, `random_state` | Train/test split and reproducibility |
| `cv_folds`, `n_trials` | Cross-validation folds and Optuna trials per model |
| `selection.max_accuracy_gap_pct` | Overfitting limit (strictly below) |
| `selection.accuracy_tolerance_pct` | Finalist tolerance |
| `selection.weights` | Size, training time and latency weights |
| `measurement.*` | Repeats used when timing training and prediction |

## 🚀 Quickstart

```bash
git clone <your-repo-url>
cd <your-repo-folder>

python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Linux/macOS

pip install -r requirements-dvc.txt
dvc repro
dvc metrics show
mlflow ui                      # browse all experiment runs
streamlit run app.py           # open http://localhost:8501
```

For a quick test, set `n_trials: 5` in `params.yaml` first.

## 🔁 CI/CD (GitHub Actions)

Every push and pull request to `main` runs `.github/workflows/main.yaml`:

1. Install dependencies and run `dvc repro`.
2. **Quality gate:** fail the build if test accuracy is below the minimum, the overfitting gap is not below the limit, or the fallback rule was used.
3. Publish the model comparison table to the run summary.
4. Build the Docker image and smoke-test it by polling `/_stcore/health`.
5. Push the image to Docker Hub when the `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN` secrets are set.

## 🐳 Docker

```bash
dvc repro                                  # model.pkl must exist first
docker build -t iris-streamlit-app .
docker run -d -p 8501:8501 --name iris-app iris-streamlit-app
```

Open http://localhost:8501.

## ☁️ Streamlit Cloud

Select this repo, branch `main` and main file `app.py` on share.streamlit.io, with Python 3.11. The champion `models/model.pkl` must be in the repo (`git add -f models/model.pkl`).

## 🔮 Future Improvements

- Production drift monitoring with automatic retraining
- Remote DVC storage (S3) instead of committing the champion model
- A model registry for versioned deployments

## 👤 Author

**Sanjyot Singh Wasrikar**: [GitHub](https://github.com/wsanjyot) · [LinkedIn](https://linkedin.com/in/sanjyotsinghwasrikar)
