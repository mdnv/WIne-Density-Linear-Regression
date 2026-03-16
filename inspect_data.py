import pandas as pd

from train_model import DATASET_PATH, FEATURES, TARGET, build_training_frame


def main() -> int:
    df = pd.read_csv(DATASET_PATH)
    print("Columns (raw):", list(df.columns))
    print("\n=== 10 samples (raw dataset) ===")
    print(df.head(10).to_string(index=False))

    training_df = build_training_frame(df)
    print("\nColumns (training_df):", list(training_df.columns))
    print("\n=== 10 samples (final dataset used for training) ===")
    print(training_df.head(10).to_string(index=False))

    removed = [c for c in df.columns if c not in training_df.columns]
    print("\nRemoved columns (raw -> training_df):", removed)
    print("Feature columns:", FEATURES)
    print("Target column:", TARGET)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())