[# YouTube Comment Sentiment

A small learning project for 3-class sentiment classification (`negative` / `neutral` / `positive`)
of YouTube comments, built as an introduction to MLOps.

Pipeline: prepared data -> train/val/test split -> TF-IDF + Logistic Regression -> evaluation.
Data and pipeline are tracked with **DVC**; experiments with **MLflow**.

## Project layout

- `Data/` - raw data, preparation and extraction/labeling scripts
- `scripts/` - scripts used by the DVC pipeline
- `Models/` - baseline and experiment scripts
- `dvc.yaml` / `params.yaml` - pipeline definition and parameters

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Data (DVC)

`Data/final_data.csv` is tracked by DVC (pointer file: `Data/final_data.csv.dvc`).
The default remote is a local folder configured in `.dvc/config`.

```powershell
dvc pull          # fetch tracked data into the workspace
```

To use your own remote location (paths are machine-specific):

```powershell
dvc remote add -d localstorage C:\path\to\YoutubeProject-dvcstore
dvc push
```

## Run the pipeline

```powershell
dvc repro
```

Stages run in order: `data_preparation` -> `model_building` -> `model_evaluation`.

Outputs:

- `Data/splits/{train,val,test}.csv`
- `artifacts/model.joblib`
- `metrics/eval.json`
- `plots/confusion_matrix.png`

Inspect results:

```powershell
dvc metrics show
dvc plots show
```

## Experiment tracking (MLflow)

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then run e.g. `python Models/Baseline.py`.

## Reproduce from scratch

```powershell
git clone <repo-url>
cd YoutubeProject
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
dvc pull
dvc repro
```

## Known limitations

- **Possible video-level leakage.** Splits are row-level and stratified. The raw data does not
  keep `video_id`, so comments from the same video can end up in both train and test, which may
  make metrics optimistic. `Data/DataPreparation.py` already contains a group-split path keyed on
  `video_id` that activates automatically if the column is present; future extraction should keep
  `comment_id` / `video_id` (as `Data/ExtractComments.py` does) so group splitting can be used.
- **Label noise.** Labels are mostly model-generated (a HuggingFace teacher model) with only part
  of the data reviewed by an LLM; expect some incorrect labels.
- **Small, imbalanced dataset.** ~5k comments, single channel, English only, positive-heavy.
](https://github.com/farouk-2005/GoodOldDays.git)
