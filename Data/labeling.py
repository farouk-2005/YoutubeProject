import os

from dotenv import load_dotenv


load_dotenv()
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import pandas as pd
import torch
from transformers import pipeline

MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"

df = pd.read_csv("comments.csv")

# Use GPU if available, otherwise fall back to CPU
device = 0 if torch.cuda.is_available() else -1
print(f"Using device: {'cuda:0' if device == 0 else 'cpu'}")

clf = pipeline(
    "sentiment-analysis",
    model=MODEL,
    token=os.getenv("HF_TOKEN"),  # None is fine, it just means unauthenticated
    device=device,
)

# Only classify real text; leave empty/NaN comments unlabeled
texts = df["comment"].fillna("").astype(str).str.strip()
mask = texts != ""

preds = clf(
    texts[mask].tolist(),
    batch_size=32,
    truncation=True,
    max_length=256,
)

df["sentiment_pred"] = pd.NA
df["sentiment_conf"] = pd.NA
df.loc[mask, "sentiment_pred"] = [p["label"] for p in preds]
df.loc[mask, "sentiment_conf"] = [p["score"] for p in preds]

df.to_csv("comments_prelabeled.csv", index=False, encoding="utf-8")
