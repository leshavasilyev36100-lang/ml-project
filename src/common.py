import argparse
import logging
from pathlib import Path

import yaml

LOGGER = logging.getLogger(__name__)


def load_config(path):
    path = Path(path)
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if "base" in config:
        base = load_config(path.parent / config.pop("base"))
        for section, values in config.items():
            base[section].update(values)
        return base
    return config


def output_path(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def run_cli(action, *, generator=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    if generator:
        parser.add_argument("--samples", type=int)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    try:
        if generator:
            action(args.config, samples=args.samples)
        else:
            action(args.config)
    except Exception as error:
        LOGGER.error("%s: %s", type(error).__name__, error)
        raise SystemExit(1) from error
