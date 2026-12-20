"""Step 1 - Data registration.

Validates the raw dataset in data/ against the expected schema, prints a
summary, and writes a data card (row count, columns, SHA-256 hash, timestamp)
that records exactly which version of the data the pipeline was run on.

Exits with a non-zero status if any check fails, which stops the CI pipeline.
"""
import hashlib
import json
import sys
from datetime import datetime, timezone

import pandas as pd

import config


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate(df: pd.DataFrame) -> list[str]:
    """Return a list of failed checks (empty list = dataset is valid)."""
    errors = []
    expected = list(config.EXPECTED_SCHEMA)

    missing = [c for c in expected if c not in df.columns]
    extra = [c for c in df.columns if c not in expected]
    if missing:
        errors.append(f"Missing columns: {missing}")
    if extra:
        errors.append(f"Unexpected columns: {extra}")
    if missing or extra:
        return errors  # remaining checks need the right columns

    if list(df.columns) != expected:
        errors.append(f"Column order differs: {list(df.columns)}")

    for col, kind in config.EXPECTED_SCHEMA.items():
        actual = df[col].dtype.kind
        ok = actual == kind or (kind == "f" and actual == "i")
        if not ok:
            errors.append(f"{col}: expected dtype kind '{kind}', got '{actual}'")

    nulls = df.isna().sum()
    if nulls.any():
        errors.append(f"Null values found: {nulls[nulls > 0].to_dict()}")

    target = "Engine Condition"
    bad_labels = set(df[target].unique()) - {0, 1}
    if bad_labels:
        errors.append(f"Target has values other than 0/1: {sorted(bad_labels)}")

    if len(df) < config.MIN_ROWS:
        errors.append(f"Only {len(df)} rows, expected at least {config.MIN_ROWS}")

    return errors


def summarise(df: pd.DataFrame) -> None:
    renamed = df.rename(columns=config.RENAME_MAP)
    print(f"Rows: {len(df):,}   Columns: {df.shape[1]}")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print("\nColumn dtypes:")
    print(df.dtypes.to_string())
    print("\nDescriptive statistics:")
    print(df.describe().T.round(2).to_string())
    print("\nTarget distribution (Engine Condition):")
    counts = df["Engine Condition"].value_counts().sort_index()
    for label, n in counts.items():
        name = "faulty / needs maintenance" if label == 1 else "normal"
        print(f"  {label} ({name}): {n:,} ({n / len(df):.2%})")
    print("\nValues outside physical bounds (flagged as sensor faults):")
    for col, (lo, hi) in config.PHYSICAL_BOUNDS.items():
        n = ((renamed[col] < lo) | (renamed[col] > hi)).sum()
        print(f"  {col:18s} [{lo}, {hi}]: {n}")


def main() -> int:
    print(f"Registering dataset: {config.RAW_DATA.relative_to(config.ROOT)}")
    if not config.RAW_DATA.exists():
        print("FAILED: dataset file not found")
        return 1

    df = pd.read_csv(config.RAW_DATA)
    errors = validate(df)
    if errors:
        print("VALIDATION FAILED:")
        for e in errors:
            print(f"  - {e}")
        return 1

    print("Validation passed: all expected columns, dtypes, labels and row count OK\n")
    summarise(df)

    card = {
        "dataset": config.RAW_DATA.name,
        "path": str(config.RAW_DATA.relative_to(config.ROOT)),
        "sha256": sha256(config.RAW_DATA),
        "rows": int(len(df)),
        "columns": list(df.columns),
        "target": "Engine Condition",
        "class_counts": {str(k): int(v) for k, v in df["Engine Condition"].value_counts().sort_index().items()},
        "registered_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    config.DATA_CARD.write_text(json.dumps(card, indent=2))
    print(f"\nData card written: {config.DATA_CARD.relative_to(config.ROOT)}")
    print(f"SHA-256: {card['sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
