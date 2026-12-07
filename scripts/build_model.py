from pathlib import Path
import joblib, pandas as pd, yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
p = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))["model_building"]

train = pd.read_csv(ROOT / "Data/splits/train.csv")
train["comment"] = train["comment"].fillna("").astype(str)
train["classe"] = train["classe"].fillna("").astype(str).str.strip()
train = train[train["classe"].isin(["negative", "neutral", "positive"])]

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=tuple(p["ngram_range"]),
        min_df=p["min_df"],
        max_df=p["max_df"],
        max_features=p["max_features"],
        sublinear_tf=p["sublinear_tf"],
        strip_accents=p["strip_accents"],
    )),
    ("clf", LogisticRegression(
        max_iter=p["max_iter"],
        class_weight=p["class_weight"],
        C=p["C"],
        random_state=p["random_state"],
    )),
])

model.fit(train["comment"], train["classe"])
(ROOT / "artifacts").mkdir(exist_ok=True)
joblib.dump(model, ROOT / "artifacts/model.joblib")
print("saved artifacts/model.joblib")
