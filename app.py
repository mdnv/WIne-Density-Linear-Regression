import json
import pickle
from typing import Any, Dict, Optional

import pandas as pd
from flask import Flask, render_template, request, send_file

from train_model import (
    DATASET_PATH,
    EXCLUDED_COLUMNS,
    FEATURES,
    METRICS_PATH,
    MODEL_PATH,
    PLOT_PATH,
    TARGET,
    build_training_frame,
)


app = Flask(__name__)

_MODEL: Optional[Any] = None
_METRICS: Optional[Dict] = None
_DEFAULTS: Optional[Dict[str, float]] = None
_DATASET: Optional[pd.DataFrame] = None


def pretty_label(name: str) -> str:
    return name.replace("_", " ").title()


def get_model() -> Any:
    global _MODEL
    if _MODEL is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model file not found: {MODEL_PATH.name}. Run train_model.py first."
            )
        with MODEL_PATH.open("rb") as f:
            _MODEL = pickle.load(f)
    return _MODEL


def get_metrics() -> Dict:
    global _METRICS
    if _METRICS is None:
        _METRICS = (
            json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            if METRICS_PATH.exists()
            else {}
        )
    return _METRICS


def get_default_feature_values() -> Dict[str, float]:
    global _DEFAULTS
    if _DEFAULTS is None:
        df = pd.read_csv(DATASET_PATH)
        medians = df[FEATURES].median(numeric_only=True)
        _DEFAULTS = {feature: float(medians[feature]) for feature in FEATURES}
    return _DEFAULTS


def get_dataset() -> pd.DataFrame:
    global _DATASET
    if _DATASET is None:
        _DATASET = pd.read_csv(DATASET_PATH)
    return _DATASET


def frame_to_records(df: pd.DataFrame, n: int) -> Dict[str, object]:
    sample = df.head(n).copy()
    numeric_cols = sample.select_dtypes(include="number").columns
    if len(numeric_cols) > 0:
        sample[numeric_cols] = sample[numeric_cols].round(6)
    return {
        "columns": list(sample.columns),
        "rows": sample.to_dict(orient="records"),
    }


@app.get("/plot")
def plot_image():
    if not PLOT_PATH.exists():
        return ("Plot not found. Run train_model.py to generate it.", 404)
    return send_file(PLOT_PATH)


@app.route("/", methods=["GET", "POST"])
def index():
    defaults = get_default_feature_values()
    metrics = get_metrics()

    df = get_dataset()
    raw_view = frame_to_records(df, n=10)
    training_df = build_training_frame(df)
    training_view = frame_to_records(training_df, n=10)
    removed_columns = [c for c in df.columns if c not in training_df.columns]
    excluded_columns = metrics.get("excluded_columns") or EXCLUDED_COLUMNS

    values: Dict[str, float] = dict(defaults)
    prediction: Optional[float] = None
    error: Optional[str] = None

    if request.method == "POST":
        try:
            for feature in FEATURES:
                raw = (request.form.get(feature) or "").strip()
                values[feature] = float(raw.replace(",", "."))

            X = pd.DataFrame([values], columns=FEATURES)
            prediction = float(get_model().predict(X)[0])
        except Exception as exc:
            error = str(exc)

    return render_template(
        "index.html",
        target=TARGET,
        features=FEATURES,
        labels={f: pretty_label(f) for f in FEATURES},
        values=values,
        metrics=metrics,
        prediction=prediction,
        error=error,
        has_plot=PLOT_PATH.exists(),
        raw_data=raw_view,
        training_data=training_view,
        removed_columns=removed_columns,
        excluded_columns=excluded_columns,
        artifacts={
            "model": MODEL_PATH.name,
            "plot": PLOT_PATH.name,
            "metrics": METRICS_PATH.name,
        },
    )


def main() -> int:
    app.run(host="127.0.0.1", port=5000, debug=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())