from pathlib import Path
import json, joblib, pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["negative", "neutral", "positive"]

test = pd.read_csv(ROOT / "Data/splits/test.csv")
test["comment"] = test["comment"].fillna("").astype(str)
test["classe"] = test["classe"].fillna("").astype(str).str.strip()
test = test[test["classe"].isin(LABELS)]

model = joblib.load(ROOT / "artifacts/model.joblib")
pred = model.predict(test["comment"])

metrics = {
    "test_accuracy": float(accuracy_score(test["classe"], pred)),
    "test_macro_f1": float(f1_score(test["classe"], pred, average="macro")),
    "test_weighted_f1": float(f1_score(test["classe"], pred, average="weighted")),
}
(ROOT / "metrics").mkdir(exist_ok=True)
(ROOT / "metrics/eval.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

cm = confusion_matrix(test["classe"], pred, labels=LABELS)
fig, ax = plt.subplots(figsize=(5, 4))
ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(LABELS)), LABELS)
ax.set_yticks(range(len(LABELS)), LABELS)
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Confusion matrix")
for i in range(len(LABELS)):
    for j in range(len(LABELS)):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center")
fig.tight_layout()
(ROOT / "plots").mkdir(exist_ok=True)
fig.savefig(ROOT / "plots/confusion_matrix.png", dpi=150)
plt.close(fig)

print(classification_report(test["classe"], pred, labels=LABELS, zero_division=0))
print(metrics)
