import logging

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from src.common import load_config, output_path, run_cli

LOGGER = logging.getLogger(__name__)


def make_predictions(model, features):
    return pd.DataFrame({
        "prediction": model.predict(features),
        "probability": model.predict_proba(features)[:, 1],
    })


def score_predictions(labels, predictions, prefix):
    return {
        f"{prefix}_accuracy": accuracy_score(labels, predictions["prediction"]),
        f"{prefix}_f1": f1_score(labels, predictions["prediction"], zero_division=0),
        f"{prefix}_roc_auc": roc_auc_score(labels, predictions["probability"]),
    }


def quality_metrics(model, data, prefix):
    predictions = make_predictions(model, data.drop(columns="target"))
    return score_predictions(data["target"], predictions, prefix)


def run_prediction(config_path):
    cfg = load_config(config_path)
    model = joblib.load(cfg["train"]["model_path"])
    data = pd.read_csv(cfg["predict"]["input_path"])
    predictions = make_predictions(model, data.drop(columns="target", errors="ignore"))
    path = output_path(cfg["predict"]["predictions_path"])
    predictions.to_csv(path, index=False)
    LOGGER.info("Saved %d predictions to %s", len(predictions), path)
    if "target" not in data:
        LOGGER.warning("Input has no target column. Test metrics are unavailable")
        return None
    metrics = score_predictions(data["target"], predictions, "test")
    LOGGER.info("Test accuracy=%.6f, F1=%.6f, ROC-AUC=%.6f",
                metrics["test_accuracy"], metrics["test_f1"], metrics["test_roc_auc"])
    return metrics


if __name__ == "__main__":
    run_cli(run_prediction)
