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

X_train, X_val, y_train, y_val, pipe = prepare_data(TRAIN_PATH, VAL_PATH, (1, 2), chi2)


def prepare_model(X_train, X_val, y_train, y_val, pipe, model="MLP", epochs=10):
    # labels
    classes, y_train = np.unique(y_train, return_inverse=True)
    y_val = np.searchsorted(classes, y_val)

    # sklearn
    if model in ("GB", "SVC"):
        if model == "GB":
            clf = GradientBoostingClassifier(random_state=42)
        else:
            clf = SVC(kernel="linear", random_state=42)

        clf.fit(X_train, y_train)
        val_acc = (clf.predict(X_val) == y_val).mean()
        print(f"{model}: val_acc={val_acc:.4f}")
        return clf, classes

    # mlp
    if model == "MLP":
        Xtr = torch.tensor(X_train.toarray(), dtype=torch.float32)
        Xva = torch.tensor(X_val.toarray(), dtype=torch.float32)
        ytr = torch.tensor(y_train, dtype=torch.long)
        yva = torch.tensor(y_val, dtype=torch.long)
        loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=64, shuffle=True)

        mlp = nn.Sequential(
            nn.Linear(Xtr.shape[1], 256), nn.ReLU(),
            nn.Linear(256, 64), nn.ReLU(),
            nn.Linear(64, 3)
        )
        loss_fn = nn.CrossEntropyLoss()  # softmax + categorical cross-entropy
        optimizer = torch.optim.Adam(mlp.parameters(), lr=1e-3)

        for epoch in range(epochs):
            mlp.train()
            for xb, yb in loader:
                optimizer.zero_grad()
                loss_fn(mlp(xb), yb).backward()
                optimizer.step()

            mlp.eval()
            with torch.no_grad():
                val_logits = mlp(Xva)
                val_loss = loss_fn(val_logits, yva).item()
                val_acc = (val_logits.argmax(dim=1) == yva).float().mean().item()
            print(f"Epoch {epoch + 1}: val_loss={val_loss:.4f}, val_acc={val_acc:.4f}")
        return mlp, classes

    raise ValueError("model must be 'MLP', 'GB' or 'SVC'")


mlp, classes = prepare_model(X_train, X_val, y_train, y_val, pipe, model="MLP")
gb, classes  = prepare_model(X_train, X_val, y_train, y_val, pipe, model="GB")
svc, classes = prepare_model(X_train, X_val, y_train, y_val, pipe, model="SVC")

