import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "Data"
DEFAULT_INPUT = DATA_DIR / "comments_prelabeled.csv"
DEFAULT_OUTPUT = DATA_DIR / "labels_ai_reviewed.csv"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
LABELS = {"positive", "neutral", "negative"}

PROMPT = """Classify the sentiment of each YouTube tutorial comment.
Return only a JSON array, one object per comment, in the same order.
Each object must have exactly these keys:
index, label, confidence, reason, ambiguous, sarcasm
label must be one of: positive, neutral, negative.
confidence must be a number from 0 to 1.
reason must be at most 12 words.
ambiguous and sarcasm must be true or false.

Sentiment rules:
positive = praise, enjoyment, appreciation, support, or thanks.
neutral = questions, facts, timestamps, links, or no clear sentiment.
negative = criticism, frustration, dislike, insults, or complaints.
Detect sarcasm. Do not treat sarcastic praise as positive.

Comments:
{comments}
"""


def get_api_key():
    load_dotenv(DATA_DIR / ".env")
    return os.getenv("GEMINI_API_KEY")


def clean_json(raw):
    start = raw.find("[")
    end = raw.rfind("]")
    if start == -1 or end == -1:
        raise ValueError("Gemini response did not contain a JSON array")
    return json.loads(raw[start : end + 1])


def call_gemini(texts, model, api_key, max_chars):
    numbered = "\n".join(
        f"{i}. {str(text)[:max_chars].replace(chr(10), ' ')}"
        for i, text in enumerate(texts)
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "contents": [{"role": "user", "parts": [{"text": PROMPT.format(comments=numbered)}]}],
        "generationConfig": {
            "temperature": 0,
            "maxOutputTokens": 2048,
            "responseMimeType": "application/json",
        },
    }

    for attempt in range(3):
        response = requests.post(
            url,
            headers={"x-goog-api-key": api_key},
            json=payload,
            timeout=120,
        )
        if response.ok:
            break

        raise RuntimeError(f"Gemini API error {response.status_code}: {response.text[:300]}")

    data = response.json()
    raw = data["candidates"][0]["content"]["parts"][0]["text"]
    results = clean_json(raw)
    if len(results) != len(texts):
        raise ValueError(f"Expected {len(texts)} results, got {len(results)}")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--threshold", type=float, default=0.6)
    parser.add_argument("--accept-confidence", type=float, default=0.6)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--max-chars", type=int, default=1200)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--retry-errors", action="store_true")
    args = parser.parse_args()

    api_key = get_api_key()

    df = pd.read_csv(args.input)
    if "final_label" not in df.columns:
        df["final_label"] = df["sentiment_pred"]
    if "label_source" not in df.columns:
        df["label_source"] = "teacher"
    if "review_model" not in df.columns:
        df["review_model"] = ""
    if "ai_label" not in df.columns:
        df["ai_label"] = pd.NA
    if "ai_confidence" not in df.columns:
        df["ai_confidence"] = pd.NA
    if "ai_reason" not in df.columns:
        df["ai_reason"] = ""
    if "ai_ambiguous" not in df.columns:
        df["ai_ambiguous"] = pd.NA
    if "ai_sarcasm" not in df.columns:
        df["ai_sarcasm"] = pd.NA
    if "ai_error" not in df.columns:
        df["ai_error"] = ""

    low_confidence = df["sentiment_conf"].astype(float) < args.threshold
    if args.retry_errors:
        failed = df["ai_error"].fillna("").astype(str).str.len() > 0
        indexes = df.index[low_confidence & failed].tolist()
    else:
        indexes = df.index[low_confidence].tolist()
    if args.limit is not None:
        indexes = indexes[: args.limit]

    print(f"Reviewing {len(indexes)} rows with {args.model}")

    for start in range(0, len(indexes), args.batch_size):
        batch = indexes[start : start + args.batch_size]
        texts = df.loc[batch, "comment"].fillna("").astype(str).tolist()
        try:
            results = call_gemini(texts, args.model, api_key, args.max_chars)
        except Exception as exc:
            df.loc[batch, "ai_error"] = str(exc)[:300]
            df.loc[batch, "label_source"] = "teacher_low_confidence"
            print(f"Batch {start // args.batch_size + 1} failed: {str(exc)[:120]}")
            df.to_csv(args.output, index=False)
            continue

        for row_index, result in zip(batch, results):
            label = str(result.get("label", "")).strip().lower()
            confidence = float(result.get("confidence", 0))
            ambiguous = bool(result.get("ambiguous", False))
            sarcasm = bool(result.get("sarcasm", False))

            df.at[row_index, "ai_label"] = label if label in LABELS else pd.NA
            df.at[row_index, "ai_confidence"] = confidence
            df.at[row_index, "ai_reason"] = str(result.get("reason", ""))[:200]
            df.at[row_index, "ai_ambiguous"] = ambiguous
            df.at[row_index, "ai_sarcasm"] = sarcasm
            df.at[row_index, "review_model"] = args.model
            df.at[row_index, "ai_error"] = ""

            accepted = label in LABELS and confidence >= args.accept_confidence and not ambiguous
            if accepted:
                df.at[row_index, "final_label"] = label
                df.at[row_index, "label_source"] = "gemini_reviewed"
            else:
                df.at[row_index, "final_label"] = df.at[row_index, "sentiment_pred"]
                df.at[row_index, "label_source"] = "teacher_low_confidence"

        df.to_csv(args.output, index=False)
        print(f"Saved {min(start + args.batch_size, len(indexes))}/{len(indexes)} rows")

    print(f"Done: {args.output}")


if __name__ == "__main__":
    main()
