import hashlib
import json
import logging
import os
import subprocess
from pathlib import Path

import joblib
import mlflow
import pandas as pd
import yaml
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split

from src.common import load_config, output_path, run_cli
from src.predict import quality_metrics

LOGGER = logging.getLogger(__name__)


def tracked_data_hash(filename):
    path = Path(filename)
    pointer = yaml.safe_load(path.with_suffix(".csv.dvc").read_text(encoding="utf-8"))
    expected = pointer["outs"][0]["md5"]
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "md5").hexdigest()
    if actual != expected:
        raise ValueError(f"DVC checksum mismatch for {path}. Restore data with dvc pull.")
    return expected


def git_revision():
    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    if git("status", "--porcelain"):
        LOGGER.warning("The Git worktree has uncommitted changes")
        raise ValueError("Commit changes before recording an experiment")
    return git("rev-parse", "HEAD")


def train_model(config_path):
    cfg = load_config(config_path)
    train_cfg = cfg["train"]
    data_cfg = cfg["data"]
    revision = git_revision()
    hashes = {
        key.removesuffix("_path"): tracked_data_hash(data_cfg[key])
        for key in ("raw_path", "train_path", "test_path")
    }
    training_data = pd.read_csv(data_cfg["train_path"])
    fit_data, val_data = train_test_split(
        training_data,
        test_size=train_cfg["validation_size"],
        random_state=train_cfg["validation_seed"],
        stratify=training_data["target"],
    )
    classifier_params = {
        key: train_cfg[key]
        for key in ("n_estimators", "learning_rate", "max_depth", "random_state")
    }
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "./mlruns")
    mlflow.set_tracking_uri(tracking_uri)
    if mlflow.get_experiment_by_name("churn-pr2") is None:
        artifact_location = f"{tracking_uri}-artifacts" if tracking_uri.startswith("./") else None
        mlflow.create_experiment("churn-pr2", artifact_location=artifact_location)
    mlflow.set_experiment("churn-pr2")

    with mlflow.start_run(run_name=Path(config_path).stem) as run:
        mlflow.set_tags({
            "git_commit": revision,
            "mlflow.source.git.commit": revision,
            "dvc.raw.md5": hashes["raw"],
            "dvc.train.md5": hashes["train"],
            "dvc.test.md5": hashes["test"],
        })
        mlflow.log_params({
            "model": "GradientBoostingClassifier",
            **classifier_params,
            "validation_size": train_cfg["validation_size"],
            "validation_seed": train_cfg["validation_seed"],
            "fit_rows": len(fit_data),
            "val_rows": len(val_data),
        })
        mlflow.log_text(yaml.safe_dump(cfg, sort_keys=False), "config.resolved.yaml")
        model = GradientBoostingClassifier(**classifier_params)
        LOGGER.info("Training %s (fit=%d, validation=%d)",
                    run.info.run_name, len(fit_data), len(val_data))
        model.fit(fit_data.drop(columns="target"), fit_data["target"])
        metrics = {
            **quality_metrics(model, fit_data, "train"),
            **quality_metrics(model, val_data, "val"),
        }

        model_path = output_path(train_cfg["model_path"])
        metrics_path = output_path(train_cfg["metrics_path"])
        joblib.dump(model, model_path)
        mlflow.log_metrics(metrics)
        metrics_path.write_text(
            json.dumps({"run_id": run.info.run_id, **metrics}, indent=2) + "\n",
            encoding="utf-8",
        )
        mlflow.log_artifact(str(model_path))
        mlflow.log_artifact(str(metrics_path))
        LOGGER.info("MLflow run %s: val_roc_auc=%.6f, val_f1=%.6f, val_accuracy=%.6f",
                    run.info.run_id, metrics["val_roc_auc"], metrics["val_f1"],
                    metrics["val_accuracy"])


if __name__ == "__main__":
    run_cli(train_model)
