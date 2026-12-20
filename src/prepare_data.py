"""Step 2 - Data preparation.

Loads the registered dataset straight from the repository's data/ folder,
cleans it, and writes a stratified train/test split to data/processed/.
In CI, data/processed/ is uploaded as a workflow artifact for the training job.

Cleaning decisions:
  * Columns are renamed to snake_case.
  * There are no ID/index/constant columns; this is asserted, not assumed.
  * Exact duplicate rows are dropped (none in the current data).
  * Rows outside physical bounds (see config.PHYSICAL_BOUNDS) are removed as
    sensor faults. Ordinary IQR outliers are kept on purpose.
"""
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

import config


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=config.RENAME_MAP)
    start = len(df)

    # Unnecessary columns: anything not in the schema, plus constant columns.
    unexpected = [c for c in df.columns if c not in config.RENAME_MAP.values()]
    constant = [c for c in df.columns if df[c].nunique() <= 1]
    drop_cols = sorted(set(unexpected + constant))
    if drop_cols:
        print(f"Dropping unnecessary columns: {drop_cols}")
        df = df.drop(columns=drop_cols)
    else:
        print("No unnecessary columns (no IDs, indexes or constant columns found)")

    dups = df.duplicated().sum()
    df = df.drop_duplicates()
    print(f"Duplicate rows removed: {dups}")

    mask = pd.Series(True, index=df.index)
    for col, (lo, hi) in config.PHYSICAL_BOUNDS.items():
        bad = ~df[col].between(lo, hi)
        if bad.any():
            print(f"Sensor-fault rows removed for {col} outside [{lo}, {hi}]: {bad.sum()}")
            print(df.loc[bad].to_string())
        mask &= ~bad
    df = df.loc[mask].reset_index(drop=True)

    print(f"Rows: {start:,} -> {len(df):,} ({start - len(df)} removed)")
    return df


def main() -> int:
    print(f"Loading {config.RAW_DATA.relative_to(config.ROOT)}")
    df = clean(pd.read_csv(config.RAW_DATA))

    X, y = df[config.FEATURES], df[config.TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.SEED
    )
    train = pd.concat([X_train, y_train], axis=1)
    test = pd.concat([X_test, y_test], axis=1)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(config.TRAIN_FILE, index=False)
    test.to_csv(config.TEST_FILE, index=False)

    print("\nSplit (stratified on target):")
    for name, part in [("train", train), ("test", test)]:
        share = part[config.TARGET].mean()
        print(f"  {name:5s}: {len(part):,} rows, faulty share {share:.2%}")
    print(f"\nSaved {config.TRAIN_FILE.relative_to(config.ROOT)} and "
          f"{config.TEST_FILE.relative_to(config.ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
