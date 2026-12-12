# Классификация оттока пользователей — практическая работа № 2

Продолжение ML-пайплайна из ПР № 1. В репозитории находятся три конфигурации градиентного бустинга, две версии синтетических данных в DVC и сохранённые запуски MLflow. Коммит ПР № 1 — [86de783](https://github.com/leshavasilyev36100-lang/ml-project/commit/86de783efacc9d3f1b8cab3d953a64b679bd32f1).

## Запуск из свежего клона

Понадобятся Git, Python 3.12 и uv. Выполните команды в корне репозитория.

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

Откройте http://127.0.0.1:5000 и выберите эксперимент churn-pr2. Обучение требует чистого рабочего дерева Git и сверяет MD5 всех трёх CSV с указателями DVC. MLflow записывает Git SHA, хеши данных, параметры, метрики, конфигурацию и модель. Локальные прогнозы и метрики записываются в outputs/.

## Версии данных

| Тег | Строки в исходном наборе | MD5 исходного CSV |
| --- | ---: | --- |
| data-v1 | 2 000 | c4a8eed26cc2c28594d8da644e4eed3e |
| data-v2 | 2 400 | a765f5541cdfad6723d493d7b22dd01c |

Объекты обеих версий находятся в dvc-store/. Ветка main использует data-v2. Для проверки data-v1 создайте отдельное рабочее дерево из корня клона. В команде dvc remote modify подставьте абсолютный путь к dvc-store основного клона.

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

На отложенной выборке из 480 объектов модель extended получила Accuracy 0,929167, F1 0,926087 и ROC-AUC 0,976111. Полные значения записаны в [results.json](evidence/results.json), а прогнозы — в [extended-predictions.csv](evidence/extended-predictions.csv).

Для просмотра трёх сохранённых запусков с моделями и конфигурациями сначала завершите работающий сервер MLflow, если он использует порт 5000, затем запустите просмотр из каталога evidence/.

```shell
cd evidence
uv run --project .. mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000
```
