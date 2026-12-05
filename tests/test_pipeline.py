from pathlib import Path

import pandas as pd
import pytest
import yaml
from sklearn.ensemble import GradientBoostingClassifier

from src.data import prepare_data
from src.predict import make_predictions
from src.train import tracked_data_hash


@pytest.fixture
def prepared_data(tmp_path, monkeypatch):
    config = yaml.safe_load(Path("configs/config.yaml").read_text(encoding="utf-8"))
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    prepare_data(path, samples=200)
    return tuple(
        pd.read_csv(config["data"][key])
        for key in ("raw_path", "train_path", "test_path")
    )


def test_data_split(prepared_data):
    raw, train, test = prepared_data
    assert raw.shape == (200, 11)
    assert train.shape == (160, 11)
    assert test.shape == (40, 11)
    assert abs(train["target"].mean() - test["target"].mean()) <= 0.025
    pd.testing.assert_frame_equal(
        raw.sort_values("feature_0", ignore_index=True),
        pd.concat([train, test]).sort_values("feature_0", ignore_index=True),
    )


def test_prediction_schema(prepared_data):
    _, train, test = prepared_data
    model = GradientBoostingClassifier(n_estimators=5, random_state=42)
    model.fit(train.drop(columns="target"), train["target"])
    result = make_predictions(model, test.drop(columns="target"))
    assert list(result.columns) == ["prediction", "probability"]
    assert len(result) == len(test)
    assert set(result["prediction"]) <= {0, 1}
    assert result["probability"].between(0, 1).all()


def test_modified_data_rejected(tmp_path):
    csv_path = tmp_path / "train.csv"
    csv_path.write_text("feature_0,target\n1,0\n", encoding="utf-8")
    csv_path.with_suffix(".csv.dvc").write_text(
        "outs:\n- md5: 00000000000000000000000000000000\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="DVC checksum mismatch"):
        tracked_data_hash(csv_path)
