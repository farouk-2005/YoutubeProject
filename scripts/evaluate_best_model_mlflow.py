import os
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from pathlib import Path
import matplotlib, mlflow, mlflow.sklearn, pandas as pd, yaml
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
ROOT = Path(__file__).resolve().parents[1]
LABELS = ["negative", "neutral", "positive"]
p = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))["model_building"]

def load_split(name):
    df = pd.read_csv(ROOT / f"Data/splits/{name}.csv")
    df["comment"] = df["comment"].fillna("").astype(str)
    df["classe"] = df["classe"].fillna("").astype(str).str.strip()
    return df[df["classe"].isin(LABELS)]

train = load_split("train")
test = load_split("test")

# rebuild the best model (same as pipeline) then evaluate on test
model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=tuple(p["ngram_range"]), min_df=p["min_df"], max_df=p["max_df"],
                              max_features=p["max_features"], sublinear_tf=p["sublinear_tf"], strip_accents=p["strip_accents"])),
    ("clf", LogisticRegression(max_iter=p["max_iter"], class_weight=p["class_weight"], C=p["C"], random_state=p["random_state"])),
])
model.fit(train["comment"], train["classe"])
pred = model.predict(test["comment"])

metrics = {
    "test_accuracy": float(accuracy_score(test["classe"], pred)),
    "test_macro_f1": float(f1_score(test["classe"], pred, average="macro")),
    "test_weighted_f1": float(f1_score(test["classe"], pred, average="weighted")),
}

# save confusion matrix as an artifact
cm = confusion_matrix(test["classe"], pred, labels=LABELS)
fig, ax = plt.subplots(figsize=(5, 4))
ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(LABELS)), LABELS); ax.set_yticks(range(len(LABELS)), LABELS)
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Best model - test")
for i in range(len(LABELS)):
    for j in range(len(LABELS)):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center")
fig.tight_layout()
plot_path = ROOT / "plots/best_model_confusion_matrix.png"
plot_path.parent.mkdir(exist_ok=True)
fig.savefig(plot_path, dpi=150); plt.close(fig)

mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
mlflow.set_experiment("youtube-comment-sentiment-best-eval")
with mlflow.start_run(run_name="best-model-test-eval") as run:
    mlflow.log_params(p)
    mlflow.log_metrics(metrics)
    mlflow.log_artifact(str(plot_path))
    mlflow.sklearn.log_model(model, name="model")
    print("run_id:", run.info.run_id)

print(classification_report(test["classe"], pred, labels=LABELS, zero_division=0))
print(metrics)
