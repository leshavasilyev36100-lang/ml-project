#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
config="${CONFIG_PATH:-configs/config.yaml}"
stage="${1:-all}"

case "$stage" in
    data) uv run --locked python -m src.data --config "$config" ;;
    train) uv run --locked python -m src.train --config "$config" ;;
    predict) uv run --locked python -m src.predict --config "$config" ;;
    all)
        uv run --locked dvc pull data/raw/dataset.csv.dvc data/processed/train.csv.dvc data/processed/test.csv.dvc
        uv run --locked python -m src.train --config "$config"
        uv run --locked python -m src.predict --config "$config"
        ;;
    *) echo "Usage: ./run.sh [data|train|predict|all]" >&2; exit 1 ;;
esac
