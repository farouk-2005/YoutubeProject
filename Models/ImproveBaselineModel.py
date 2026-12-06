from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import chi2
from sklearn.feature_selection import f_classif
from sklearn.feature_selection import SelectKBest

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.svm import SVC
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from itertools import product
import copy
from Baseline import *
from tqdm import tqdm

import mlflow, mlflow.sklearn, mlflow.pytorch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

def ratio(dataset_full_path, ratio="median"):
    df = pd.read_csv(dataset_full_path)
    text = df["comment"].astype(str)
    num_samples = len(text)
    words_per_sample = text.str.split().str.len()
    avg = np.mean(words_per_sample)
    median = np.median(words_per_sample)
    ratio_avg = num_samples / avg
    ratio_median = num_samples / median
    if ratio == "median":
        return ratio_median
    elif ratio == "avg":
        return ratio_avg
    else:
        return AttributeError


def prepare_data(train_dataset, val_dataset, n_gram, scoring_method,
                 min_df=2, max_df=0.9, top_k=20000):
    df_train = pd.read_csv(train_dataset)
    df_val = pd.read_csv(val_dataset)
    train_text = df_train["comment"].astype(str).tolist()
    y_train = df_train["final_label"].to_numpy()
    y_val = df_val["final_label"].to_numpy()
    val_text = df_val["comment"].astype(str).tolist()

    pipe = Pipeline([("count", CountVectorizer(ngram_range=n_gram,
                                               min_df=min_df,
                                               max_df=max_df,
                                               strip_accents="unicode",)),
                     ("tfidf", TfidfTransformer()), # applies L2 normalization
                     ("selector", SelectKBest(scoring_method, k=top_k))
                     ])

    X_train = pipe[:2].fit_transform(train_text)
    X_val = pipe["count"].transform(val_text)
    X_val = pipe["tfidf"].transform(X_val)
    X_train = pipe["selector"].fit_transform(X_train, y_train).astype("float32")

    X_val = pipe["selector"].transform(X_val).astype("float32")

    return X_train, X_val, y_train, y_val, pipe


BASE_DIR = Path(__file__).resolve().parents[1]
TRAIN_PATH = BASE_DIR / "Data" / "splits" / "train.csv"
VAL_PATH = BASE_DIR / "Data" / "splits" / "val.csv"

def prepare_model(X_train, X_val, y_train, y_val, model, params):

    classes, y_train = np.unique(y_train, return_inverse=True)
    y_val = np.searchsorted(classes, y_val)

    # Scikit-learn models
    if model in ("GB", "SVC"):

        if model == "GB":
            clf = GradientBoostingClassifier(**params)
        else:
            clf = SVC(**params)
        print("Fitting clf model...")
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_val)

        return clf, classes, y_val, y_pred, None

    # PyTorch MLP
    if model == "MLP":

        Xtr = torch.tensor(X_train.toarray(), dtype=torch.float32)
        Xva = torch.tensor(X_val.toarray(), dtype=torch.float32)

        ytr = torch.tensor(y_train, dtype=torch.long)
        yva = torch.tensor(y_val, dtype=torch.long)

        loader = DataLoader(
            TensorDataset(Xtr, ytr),
            batch_size=64,
            shuffle=True
        )

        mlp = nn.Sequential(
            nn.Linear(Xtr.shape[1], params["out1"]),
            nn.ReLU(),
            nn.Linear(params["out1"], params["out2"]),
            nn.ReLU(),
            nn.Linear(params["out2"], len(classes))
        )

        loss_fn = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(
            mlp.parameters(), lr=params["lr"]
        )

        print("Fitting MLP model...")
        for epoch in tqdm(range(params["epochs"])):

            mlp.train()

            for xb, yb in loader:
                optimizer.zero_grad()
                loss = loss_fn(mlp(xb), yb)
                loss.backward()
                optimizer.step()

            mlp.eval()

            with torch.no_grad():
                val_logits = mlp(Xva)
                val_loss = loss_fn(val_logits, yva).item()

        mlp.eval()
        with torch.no_grad():
            y_pred = mlp(Xva).argmax(dim=1).numpy()

        return mlp, classes, y_val, y_pred, val_loss

    raise ValueError("model must be 'MLP', 'GB' or 'SVC'")


params = {
    "MLP":{
        "epochs": [10, 15],
        "lr": [1e-2, 1e-3, 1e-4],
        "out1":[256, 128],
        "out2":[64, 32],
},
    "GB":{
        "loss":["log_loss"],
        "learning_rate": [1e-1, 1e-2, 1e-3],
        "n_estimators": [100, 150, 200]
            },
    "SVC":{
        'C': [1, 10, 100],
        'kernel': ['linear'],
        'random_state': [42]},}


def training(X_train, X_val, y_train, y_val, model, params):

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    print("Tracking URI:", mlflow.get_tracking_uri())

    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)

    print("Experiment ID:", experiment.experiment_id)

    keys = list(params[model].keys())
    values = list(params[model].values())

    for i, combination in tqdm(enumerate(product(*values))):

        current_params = dict(zip(keys, combination)) #exp: {'epochs': 15, 'lr': 0.0001, 'out1': 128, 'out2': 64} (model="MLP")

        with mlflow.start_run(run_name=f"{model}_run_{i+1}"):

            # log hyperparams
            mlflow.log_params(current_params)

            # train, pred on val
            clf, classes, y_true, y_pred, val_loss = prepare_model(
                X_train, X_val,
                y_train, y_val,
                model, current_params
            )

            # metrics
            acc = accuracy_score(y_true, y_pred)
            f1_macro = f1_score(y_true, y_pred, average="macro")
            f1_weighted = f1_score(y_true, y_pred, average="weighted")

            metrics = {
                "accuracy": acc,
                "f1_macro": f1_macro,
                "f1_weighted": f1_weighted
            }

            if val_loss is not None:
                metrics["val_loss"] = val_loss

            # scalar metrics (mlflow accept only scalar metrics)
            mlflow.log_metrics(metrics)

            # report
            report = classification_report(
                y_true,
                y_pred,
                labels=np.arange(len(classes)),
                target_names=[str(c) for c in classes],
                output_dict=True,
                zero_division=0
            )

            mlflow.log_dict(
                report,
                "classification_report.json"
            )


            cm = confusion_matrix(
                y_true,
                y_pred,
                labels=np.arange(len(classes))
            )

            mlflow.log_dict(
                {
                    "labels": [str(c) for c in classes],
                    "matrix": cm.tolist()
                },
                "confusion_matrix.json"
            )

            input_example = torch.tensor(
                X_train[:1].toarray(),
                dtype=torch.float32
            )

            # 7. Log trained model
            if model in ("GB", "SVC"):
                mlflow.sklearn.log_model(
                    sk_model = clf,
                    name="model",
                    serialization_format="pickle",
                    input_example = X_train[:1]
                )

            elif model == "MLP":
                mlflow.pytorch.log_model(
                    pytorch_model = clf,
                    name="model",
                    serialization_format="pickle",
                    input_example = input_example
                )

            print(f"{model} | Run {i+1} | "f"Accuracy: {acc:.4f} | "f"F1: {f1_macro:.4f}")


if __name__ == "__main__":
    X_train, X_val, y_train, y_val, pipe = prepare_data(TRAIN_PATH, VAL_PATH, (1, 2), chi2)
    #training(X_train, X_val, y_train, y_val, "MLP", params)


#.\.venv\Scripts\Activate.ps1
#mlflow ui --backend-store-uri "sqlite:///C:/Users/touka/PycharmProjects/YoutubeProject/mlflow.db"
