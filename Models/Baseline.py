import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import json
import platform
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import sklearn
from mlflow.models import infer_signature
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline

# All paths are built from this file's location, so the script works no matter
# which folder you launch Python from. The project root is one level above Models/.
BASE_DIR = Path(__file__).resolve().parents[1]
SPLIT_DIR = BASE_DIR / "Data" / "splits"
TRACKING_DB = BASE_DIR / "mlflow.db"
TRACKING_URI = f"sqlite:///{TRACKING_DB.as_posix()}"
EXPERIMENT_NAME = "youtube-comment-sentiment-baseline"

# Keep one fixed class order everywhere. This makes confusion matrices and
# per-class metrics comparable across runs.
LABELS = ["negative", "neutral", "positive"]


def load_split(name):
    # Each split file was created by DataPreparation.py and already has the
    # `classe` column, which is the label we want the model to learn.
    df = pd.read_csv(SPLIT_DIR / f"{name}.csv")

    # NLP models need text as plain strings. Missing comments become empty
    # strings so the vectorizer can still process the row.
    df["comment"] = df["comment"].fillna("").astype(str)

    # Labels can contain extra whitespace after manual edits. Stripping makes
    # values like "positive " become exactly "positive".
    df["classe"] = df["classe"].fillna("").astype(str).str.strip()

    # Drop rows whose label is not one of the three allowed classes. This keeps
    # training and evaluation consistent.
    df = df[df["classe"].isin(LABELS)].reset_index(drop=True)
    return df


def calculate_metrics(y_true, y_pred, prefix):
    # Accuracy answers: "How many predictions were correct overall?"
    # It can be misleading with imbalanced classes, so we also log macro F1.
    metrics = {
        f"{prefix}accuracy": float(accuracy_score(y_true, y_pred)),
        # Macro F1 averages the F1 score of each class equally. This is the
        # main metric here because negative comments are much rarer.
        f"{prefix}macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        # Weighted F1 accounts for class size. It is useful as a secondary
        # metric because it behaves more like accuracy.
        f"{prefix}weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }

    # Per-class precision/recall/F1 shows which sentiment the model struggles
    # with, for example whether it misses most negative comments.
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=LABELS,
        zero_division=0,
    )
    for label, p, r, f in zip(LABELS, precision, recall, f1):
        metrics[f"{prefix}precision_{label}"] = float(p)
        metrics[f"{prefix}recall_{label}"] = float(r)
        metrics[f"{prefix}f1_{label}"] = float(f)
    return metrics


def save_confusion_matrix(y_true, y_pred, output_path):
    # A confusion matrix shows where the model confuses one class with another.
    # Rows are true labels and columns are predicted labels.
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(cm, cmap="Blues")

    # Tick labels use our fixed class order.
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=45, ha="right")
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix")

    # Write the number inside each cell so the plot is easy to read.
    for row in range(len(LABELS)):
        for col in range(len(LABELS)):
            ax.text(col, row, str(cm[row, col]), ha="center", va="center")

    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    # Load the three already-deduplicated splits. We never train on validation
    # or test data; those sets are only used to measure the model.
    train = load_split("train")
    val = load_split("val")
    test = load_split("test")

    # The dummy model always predicts the most common class. It gives us a
    # simple reference point: a real model should clearly beat this score.
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(train["comment"], train["classe"])

    # A Pipeline keeps vectorization and classification together as one object.
    # This is important because the same transformations used during training
    # must also be applied automatically during prediction.
    model = Pipeline(
        steps=[
            # TF-IDF converts text into numbers:
            # - unigrams + bigrams capture words like "great" and "not great"
            # - min_df=2 ignores terms seen only once
            # - max_df=0.9 ignores extremely common terms
            # - sublinear_tf reduces the effect of repeated words
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.9,
                    max_features=50000,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            # LogisticRegression is a simple, fast linear classifier.
            # class_weight="balanced" helps because negative comments are rare.
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

    # Fit the pipeline only on the training split. From this point on, the
    # validation and test comments are treated as unseen data.
    model.fit(train["comment"], train["classe"])

    # Generate predictions for both the validation and final test splits.
    val_pred = model.predict(val["comment"])
    test_pred = model.predict(test["comment"])
    dummy_val_pred = dummy.predict(val["comment"])
    dummy_test_pred = dummy.predict(test["comment"])

    # MLflow will store metrics, parameters, plots, and the fitted model in
    # the SQLite tracking database at the project root.
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name=f"tfidf-logreg-{datetime.now():%Y%m%d-%H%M%S}") as run:
        # Tags are searchable labels in the MLflow UI.
        mlflow.set_tags(
            {
                "task": "multiclass sentiment classification",
                "language": "english youtube comments",
                "label_source": "final_label",
                "model_family": "tfidf + logistic regression",
            }
        )

        # Parameters describe exactly how this run was built, which makes the
        # experiment reproducible later.
        mlflow.log_params(
            {
                "vectorizer": "TfidfVectorizer",
                "ngram_min": 1,
                "ngram_max": 2,
                "min_df": 2,
                "max_df": 0.9,
                "max_features": 50000,
                "sublinear_tf": True,
                "strip_accents": "unicode",
                "classifier": "LogisticRegression",
                "class_weight": "balanced",
                "max_iter": 1000,
                "random_state": 42,
                "train_rows": len(train),
                "val_rows": len(val),
                "test_rows": len(test),
                "python_version": sys.version.split()[0],
                "sklearn_version": sklearn.__version__,
                "mlflow_version": mlflow.__version__,
                "platform": platform.platform(),
            }
        )

        # Log label distributions as JSON strings so we can inspect class
        # imbalance later without opening each split file.
        mlflow.log_dict(
            {
                "train": train["classe"].value_counts().to_dict(),
                "val": val["classe"].value_counts().to_dict(),
                "test": test["classe"].value_counts().to_dict(),
                "label_source_counts": train["label_source"].value_counts().to_dict(),
            },
            "dataset_summary.json",
        )

        # Collect all metrics in one dictionary. Prefixes keep validation,
        # test, and dummy-model results separate in MLflow.
        metrics = {}
        metrics.update(calculate_metrics(val["classe"], val_pred, "val_"))
        metrics.update(calculate_metrics(test["classe"], test_pred, "test_"))
        metrics.update(calculate_metrics(val["classe"], dummy_val_pred, "dummy_val_"))
        metrics.update(calculate_metrics(test["classe"], dummy_test_pred, "dummy_test_"))
        mlflow.log_metrics(metrics)

        # A temporary folder is enough because MLflow copies artifacts into
        # its own tracking storage before the folder is deleted.
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)

            # The classification report contains precision, recall, and F1 for
            # every class in a human-readable table.
            report_path = temp_path / "classification_report.txt"
            report_path.write_text(
                classification_report(
                    test["classe"],
                    test_pred,
                    labels=LABELS,
                    zero_division=0,
                ),
                encoding="utf-8",
            )
            mlflow.log_artifact(str(report_path), artifact_path="reports")

            # The confusion matrix plot helps diagnose which classes are being
            # mixed up.
            matrix_path = temp_path / "confusion_matrix.png"
            save_confusion_matrix(test["classe"], test_pred, matrix_path)
            mlflow.log_artifact(str(matrix_path), artifact_path="plots")

            # A signature tells MLflow the expected input and output format.
            # An input example is a small sample request used by the UI.
            example = train["comment"].head(5).to_numpy()
            signature = infer_signature(example, model.predict(example))

            # Save the full fitted pipeline. Loading this model later will
            # include both the TF-IDF step and the classifier step.
            mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                signature=signature,
                input_example=example,
                metadata={"labels": json.dumps(LABELS)},
            )

        # Print the most useful numbers so you can compare runs quickly in the
        # terminal as well as in the MLflow UI.
        print(f"MLflow run_id: {run.info.run_id}")
        for key in [
            "val_accuracy",
            "val_macro_f1",
            "test_accuracy",
            "test_macro_f1",
            "dummy_test_accuracy",
            "dummy_test_macro_f1",
        ]:
            print(f"{key}: {metrics[key]:.4f}")
        print(f"Tracking URI: {TRACKING_URI}")
        print(f"Experiment: {EXPERIMENT_NAME}")


if __name__ == "__main__":
    main()


# .\.venv\Scripts\Activate.ps1
# mlflow server --port 5000
# mlflow gc   (to delet a run)