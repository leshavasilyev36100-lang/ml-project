

## Запуск из свежего клона



```shell
uv sync --locked
uv run dvc pull data/raw/dataset.csv.dvc data/processed/train.csv.dvc data/processed/test.csv.dvc
uv run ruff check .
uv run pytest -q

uv run python -m src.train --config configs/config.yaml
uv run python -m src.train --config configs/light.yaml
uv run python -m src.train --config configs/extended.yaml
uv run python -m src.predict --config configs/extended.yaml
uv run mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000
```



## Версии данных

| Тег | Строки в исходном наборе | MD5 исходного CSV |
| --- | ---: | --- |
| data-v1 | 2 000 | c4a8eed26cc2c28594d8da644e4eed3e |
| data-v2 | 2 400 | a765f5541cdfad6723d493d7b22dd01c |



```shell
git worktree add --detach ../ml-project-data-v1 data-v1
cd ../ml-project-data-v1
uv sync --locked
uv run dvc remote modify --local local url "/absolute/path/to/ml-project/dvc-store"
uv run dvc pull data/raw/dataset.csv.dvc data/processed/train.csv.dvc data/processed/test.csv.dvc
```

## Сохранённые результаты

| Конфигурация | ROC-AUC на валидации |
| --- | ---: |
| config | 0,970296 |
| light | 0,945394 |
| extended | 0,976345 |


```shell
cd evidence
uv run --project .. mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000
```
