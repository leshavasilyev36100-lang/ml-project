# Классификация оттока пользователей — практическая работа 2

Продолжение ML-пайплайна из ПР1. Данные синтетические. Git хранит код, конфигурации, lock-файл и три указателя DVC. Каталог `dvc-store/` в архиве — переносимое локальное DVC-хранилище двух версий данных. Каталоги `mlruns/` и `mlruns-artifacts/` содержат результаты трёх выполненных запусков, включая конфигурации, метрики и модели.

## Установка и восстановление

В корне проекта требуются Git, Python 3.12 и uv.

```shell
uv sync --locked
uv run dvc pull data/raw/dataset.csv.dvc data/processed/train.csv.dvc data/processed/test.csv.dvc
uv run ruff check .
uv run pytest -q
```

Теги `data-v1` и `data-v2` отмечают версии с 2000 и 2400 строками. Для восстановления, например, выполните `git switch --detach data-v1`, затем команду dvc pull из блока выше. Вернуться к экспериментам можно через `git switch pr2-experiments` и ту же команду dvc pull. Сырые данные и обе производные выборки приводятся к версии выбранного коммита. Для регистрации новой версии выполните `uv run python -m src.data --samples 2600`, обновите `data.n_samples` в YAML до 2600, затем выполните `uv run dvc add data/raw/dataset.csv data/processed/train.csv data/processed/test.csv`, `uv run dvc push data/raw/dataset.csv.dvc data/processed/train.csv.dvc data/processed/test.csv.dvc` и зафиксируйте обновлённые указатели и YAML в Git.

## Эксперименты и проверка качества

```shell
uv run python -m src.train --config configs/config.yaml
uv run python -m src.train --config configs/light.yaml
uv run python -m src.train --config configs/extended.yaml
uv run mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000
```

Откройте localhost:5000 и эксперимент `churn-pr2`. Основная метрика отбора — `val_roc_auc`. Модель обучается на 80% файла train.csv и проверяется на оставшихся 20%. Разбиение стратифицировано и одинаково для всех запусков. Тестовая выборка применяется после выбора модели. Запустите `uv run python -m src.predict --config` с путём к YAML победителя, чтобы получить прогноз и тестовые метрики. Копии моделей и разрешённых YAML доступны в артефактах запусков MLflow. `run.sh` даёт эквивалентные команды для Bash. Его режим `all` восстанавливает зафиксированные данные, обучает модель и выполняет инференс для одного конфига.

Перед обучением программа сверяет содержимое CSV с MD5 из указателей DVC и требует чистое рабочее дерево Git. MLflow хранит Git SHA, три MD5 DVC, гиперпараметры и метрики обучения и валидации. Python logging сообщает о штатных шагах на INFO, об отсутствии целевой колонки при инференсе на WARNING и о сбое команды на ERROR. `outputs/` и `models/` используются для локальных результатов, а копии моделей и метрик каждого запуска сохраняются в MLflow.

Журнал проверок и итог тестирования победителя входят в папку `evidence/` в корне архива, рядом с папкой проекта.
