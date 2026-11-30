import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

DATA_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = DATA_DIR / "final_data.csv"
DEFAULT_OUTPUT_DIR = DATA_DIR / "splits"
LABEL = "final_label"
TEXT = "comment"


def normalize_text(values):
    return values.fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip().str.lower()


def make_splits(df, test_size, random_state):
    if "video_id" in df.columns:
        groups = df["video_id"].fillna("missing").astype(str)
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_rel, temp_rel = next(splitter.split(df, groups=groups))
        temp = df.iloc[temp_rel]
        temp_groups = groups.iloc[temp_rel]
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=random_state)
        val_rel, test_rel = next(splitter.split(temp, groups=temp_groups))
        return df.index[train_rel], temp.index[val_rel], temp.index[test_rel]

    train_idx, temp_idx = train_test_split(
        df.index,
        test_size=test_size,
        random_state=random_state,
        stratify=df[LABEL],
    )
    temp = df.loc[temp_idx]
    val_ratio = 0.5
    try:
        val_idx, test_idx = train_test_split(
            temp.index,
            test_size=val_ratio,
            random_state=random_state,
            stratify=temp[LABEL],
        )
    except ValueError:
        val_idx, test_idx = train_test_split(
            temp.index,
            test_size=val_ratio,
            random_state=random_state,
        )
    return train_idx, val_idx, test_idx


def prepare_data(input_path=DEFAULT_INPUT, output_dir=DEFAULT_OUTPUT_DIR, test_size=0.3, random_state=42):
    df = pd.read_csv(input_path)
    rows_before = len(df)
    df = df[df[LABEL].notna()].copy()
    df["source_row"] = df.index

    duplicate_id_rows = 0
    if "comment_id" in df.columns:
        duplicate_id_rows = int(df.duplicated(subset="comment_id").sum())
        df = df.drop_duplicates(subset="comment_id", keep="first")

    df["_norm_text"] = normalize_text(df[TEXT])
    duplicate_text_rows = int(df.duplicated(subset="_norm_text").sum())
    df = df.drop_duplicates(subset="_norm_text", keep="first").drop(columns="_norm_text")

    train_idx, val_idx, test_idx = make_splits(df, test_size, random_state)
    parts = {}
    for name, indexes in {"train": train_idx, "val": val_idx, "test": test_idx}.items():
        part = df.loc[indexes].copy()
        part["classe"] = part[LABEL]
        parts[name] = part

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, part in parts.items():
        part.to_csv(output_dir / f"{name}.csv", index=False)

    summary = {
        "input": str(input_path),
        "rows_before": rows_before,
        "duplicate_comment_id_rows_removed": duplicate_id_rows,
        "duplicate_text_rows_removed": duplicate_text_rows,
        "rows_after_dedupe": len(df),
        "split_mode": "video" if "video_id" in df.columns else "row_stratified",
        "train": len(parts["train"]),
        "val": len(parts["val"]),
        "test": len(parts["test"]),
        "random_state": random_state,
    }
    return parts["train"], parts["val"], parts["test"], summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--test-size", type=float, default=0.3)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    train, val, test, summary = prepare_data(
        args.input,
        args.output_dir,
        args.test_size,
        args.random_state,
    )
    for key, value in summary.items():
        print(f"{key}: {value}")
    print(f"train classes: {train['classe'].value_counts().to_dict()}")
    print(f"val classes: {val['classe'].value_counts().to_dict()}")
    print(f"test classes: {test['classe'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
