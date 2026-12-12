# YouTube Comment Sentiment Analysis

A machine-learning project that classifies YouTube comments into **three sentiment classes**:

- `negative`
- `neutral`
- `positive`

The project is also a practical introduction to **MLOps**: data preparation and pipeline reproducibility with **DVC**, plus experiment tracking with **MLflow**.

---

## Project pipeline

![YouTube Comment Sentiment Analysis pipeline](docs/images/pipeline.png)

The reproducible DVC pipeline has three stages:

1. **Data preparation** — clean and deduplicate comments, then create train, validation and test splits.
2. **Model building** — transform comment text with TF-IDF and train a Logistic Regression classifier.
3. **Model evaluation** — evaluate the saved model on the test set, write metrics and generate a confusion matrix.

MLflow is used separately to track model experiments, including their parameters, metrics and logged models.

---

## Tech stack

| Area | Tools |
|---|---|
| Language | Python |
| Data handling | Pandas, NumPy |
| Machine learning | scikit-learn |
| Text representation | TF-IDF |
| Baseline classifier | Logistic Regression |
| Pipeline and data versioning | DVC |
| Experiment tracking | MLflow |
| Visualization | Matplotlib |
| Model persistence | Joblib |

---

## Repository structure

```text
YoutubeProject/
├── Data/
│   ├── ...                    # Data collection, labeling and preparation
│   ├── final_data.csv         # DVC-tracked prepared dataset
│   └── splits/                # Generated train/val/test splits
├── Models/                    # Baseline and model experiments
├── scripts/
│   ├── build_model.py         # TF-IDF + Logistic Regression training
│   └── evaluate_model.py      # Test evaluation and confusion matrix
├── artifacts/
│   └── model.joblib           # Trained baseline pipeline
├── metrics/
│   └── eval.json              # Test metrics
├── plots/
│   └── confusion_matrix.png
├── docs/
│   └── images/
│       └── pipeline.png
├── dvc.yaml                   # DVC stages and dependencies
├── params.yaml                # Pipeline/model configuration
├── requirements.txt
└── README.md
```

---

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/farouk-2005/YoutubeProject.git
cd YoutubeProject
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Retrieve the DVC-tracked dataset

```bash
dvc pull
```

The repository's default DVC remote is a local path configured in `.dvc/config`. If that location is not available on your machine, configure a remote that contains the project's DVC data before running `dvc pull`.

---

## Run the pipeline

Run all stages, or only the stages whose dependencies have changed:

```bash
dvc repro
```

DVC executes the stages in dependency order:

| Stage | Script | Main output |
|---|---|---|
| Data preparation | `Data/DataPreparation.py` | `Data/splits/train.csv`, `val.csv`, `test.csv` |
| Model building | `scripts/build_model.py` | `artifacts/model.joblib` |
| Model evaluation | `scripts/evaluate_model.py` | `metrics/eval.json`, `plots/confusion_matrix.png` |

View the tracked metrics and plots:

```bash
dvc metrics show
dvc plots show
```

---

## Baseline model

The DVC baseline uses a scikit-learn `Pipeline` with:

1. **TF-IDF vectorization** to represent comment text as numerical features.
2. **Logistic Regression** to predict one of the three sentiment classes.

The model configuration is stored in `params.yaml`, rather than being hard-coded into the training script. The current configuration uses unigram and bigram features, a maximum vocabulary size of 50,000, and `class_weight: balanced`.

The evaluation script reports:

- Accuracy
- Macro F1-score
- Weighted F1-score
- Per-class precision, recall and F1-score
- Confusion matrix

The test set is used for final evaluation; it is not used to fit the baseline model.

---

## Experiment tracking with MLflow

Start the MLflow tracking UI:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open [http://localhost:5000](http://localhost:5000) in your browser.

Run an experiment script, for example:

```bash
python Models/Baseline.py
```

Use the MLflow UI to compare experiment runs, inspect logged parameters and metrics, and review saved models. The exact experiment scripts available are listed in the `Models/` directory.

---

## Configuration

The DVC pipeline is defined in `dvc.yaml`, while configurable data-splitting and model parameters are stored in `params.yaml`.

For example:

```yaml
data_ingestion:
  test_size: 0.3
  random_state: 42

model_building:
  vectorizer: tfidf
  ngram_range: [1, 2]
  max_features: 50000
  classifier: logistic_regression
  class_weight: balanced
```

The split code divides the held-out portion equally into validation and test sets. With the current `test_size: 0.3`, this gives an approximate **70% / 15% / 15%** train/validation/test split.

---

## Current limitations

- **Potential video-level leakage:** if `video_id` is absent, the current split falls back to stratified row-level splitting. Comments from the same video could therefore appear in different splits. The preparation code supports group-based splitting when `video_id` is present.
- **Noisy labels:** labels are primarily generated by a Hugging Face teacher model, with only part of the dataset reviewed. Some label errors may remain.
- **Small and imbalanced dataset:** the dataset contains approximately 5,000 English comments from a single channel, with more positive examples than neutral or negative examples.
- **Reproducibility of data retrieval:** the default DVC remote is machine-specific; collaborators may need to configure their own remote.

---

## Learning objectives

- Build a complete text-classification workflow.
- Separate data preparation, model training and model evaluation.
- Track data and pipeline dependencies with DVC.
- Track and compare model experiments with MLflow.
- Understand evaluation challenges such as class imbalance, noisy labels and data leakage.

---

## Author

**Farouk Tounakti**

[GitHub repository](https://github.com/farouk-2005/YoutubeProject)
