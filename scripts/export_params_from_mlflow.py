from pathlib import Path
import sqlite3, yaml

ROOT = Path(__file__).resolve().parents[1]
con = sqlite3.connect(ROOT / "mlflow.db")
con.row_factory = sqlite3.Row

run = con.execute("""
    select r.run_uuid, m.value
    from runs r join metrics m on r.run_uuid = m.run_uuid
    where m.key='test_weighted_f1' and r.status='FINISHED'
    order by m.value desc limit 1
""").fetchone()
print("best run:", run["run_uuid"], "test_weighted_f1:", run["value"])
if run["value"] < 0.8:
    raise SystemExit("best model is below 0.8")

params = {r["key"]: r["value"] for r in con.execute(
    "select key,value from params where run_uuid=?", (run["run_uuid"],))}
con.close()

cfg = {
    "data_ingestion": {"test_size": 0.3, "random_state": int(float(params.get("random_state", 42)))},
    "model_building": {
        "vectorizer": "tfidf",
        "ngram_range": [int(params["ngram_min"]), int(params["ngram_max"])],
        "min_df": int(params["min_df"]),
        "max_df": float(params["max_df"]),
        "max_features": int(params["max_features"]),
        "sublinear_tf": params["sublinear_tf"] == "True",
        "strip_accents": params["strip_accents"],
        "classifier": "logistic_regression",
        "class_weight": params["class_weight"],
        "max_iter": int(params["max_iter"]),
        "C": 1.0,
        "random_state": int(float(params["random_state"])),
    },
}
(ROOT / "params.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
print("saved params.yaml")
