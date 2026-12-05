import logging

import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from src.common import load_config, output_path, run_cli

LOGGER = logging.getLogger(__name__)


def prepare_data(config_path, *, samples=None):
    cfg = load_config(config_path)["data"]
    sample_count = cfg["n_samples"] if samples is None else samples
    features, labels = make_classification(
        n_samples=sample_count,
        n_features=cfg["n_features"],
        n_informative=cfg["n_informative"],
        random_state=cfg["random_state"],
    )
    names = [f"feature_{i}" for i in range(cfg["n_features"])]
    data = pd.DataFrame(features, columns=names)
    data["target"] = labels

    train, test = train_test_split(
        data,
        test_size=cfg["test_size"],
        random_state=cfg["random_state"],
        stratify=data["target"],
    )
    for key, frame in (("raw_path", data), ("train_path", train), ("test_path", test)):
        path = output_path(cfg[key])
        frame.to_csv(path, index=False, lineterminator="\n")
        LOGGER.info("Saved %s (%d rows, %d columns)", path, *frame.shape)


if __name__ == "__main__":
    run_cli(prepare_data, generator=True)
