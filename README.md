# Moliy.AI Credit Scoring

Тестовое задание на позицию ML Engineer / AI Scoring Engineer. Проект показывает полный end-to-end pipeline кредитного скоринга: от сырых CSV-данных до обученной модели, бизнес-метрик и API для онлайн-скоринга.

## Что реализовано

- Подготовка данных из сырого датасета и справочников.
- Формирование `target` для задачи binary classification.
- Feature engineering с упором на кредитную нагрузку и платёжеспособность клиента.
- Обучение `CatBoostClassifier` с подбором гиперпараметров через `Optuna`.
- Калибровка вероятностей через `Isotonic Calibration`.
- Принятие решения по риску и по ожидаемой прибыли.

## Бизнес-задача

Нужно предсказать, станет ли клиент дефолтным по кредитному контракту.

Логика формирования `target`:

- `default = 1`, если `cumulative_delays > 90`
- `default = 1`, если статус анкеты относится к отменённым заявкам
- `default = 0` во всех остальных случаях

В коде отменённые статусы представлены как `2`, `4`, `7`.

## Данные

В проекте используется основной датасет заявок и несколько справочников для восстановления человекочитаемых признаков.

| Слой данных | Файл | Описание |
|---|---|---|
| Raw | `raw_datasets/data.csv` | исходные заявки и кредитные контракты |
| Reference | `raw_datasets/*.csv` | справочники регионов, районов, махаллей, профессий, пола |
| Flat | `flat_dataset.csv` | очищенный датасет после маппинга и разметки target |
| ML-ready | `ml_dataset.csv` | датасет после feature engineering |

Краткие характеристики:

- Всего заявок: `21,733`
- Доля good-клиентов: `12,253` (`56.38%`)
- Доля default-клиентов: `9,480` (`43.62%`)
- Размер `flat_dataset.csv`: `21,733 x 27`
- Размер `ml_dataset.csv`: `21,733 x 30`

## Pipeline

### 1. Подготовка сырых данных

Скрипт: `step1_prepare_data.py`

Что делает:

- загружает основной датасет
- подтягивает справочники и заменяет ID на названия
- восстанавливает пропуски в `contract_summa` и `contract_kmuddati_months`
- создаёт `target`
- удаляет признаки с data leakage

Удаляются признаки:

- `cumulative_delays`
- `sorovnoma_status`
- `client_status`
- `contract_close_date`

Результат: `flat_dataset.csv`

### 2. Feature Engineering

Скрипт: `step2_prepare_ml_data.py`

Что добавляется:

- `age_at_application`
- `apply_month`
- `apply_day_of_week`
- `monthly_payment`
- `pti_ratio`
- `money_left_per_person`
- `loan_to_salary_ratio`
- `salary_to_region_avg_ratio`

Дополнительно:

- даты переводятся в `datetime`
- числовые поля приводятся к numeric
- категориальные признаки нормализуются для CatBoost
- пропуски в текстовых колонках заменяются на `Missing`

Результат: `ml_dataset.csv`

### 3. Обучение модели

Скрипт: `step3_train_model.py`

Подход:

- train/validation/test split: `60% / 20% / 20%`
- `Optuna` для поиска гиперпараметров (`30` trials)
- финальная модель: `CatBoostClassifier`
- текстовый признак: `tovar_models_arr`
- калибровка вероятностей через `CalibratedClassifierCV(method="isotonic")`

Дополнительно считается бизнес-оценка:

- маржа банка: `25%` от суммы кредита
- убыток при дефолте: `60%` от суммы кредита
- решение по заявке принимается по условию `expected_profit > 0`

Результат: `credit_model.pkl`

### 4. Онлайн-скоринг через API

Скрипт: `backend.py`

API:

- `POST /predict`

Что делает endpoint:

- принимает анкету клиента
- пересчитывает признаки так же, как в обучении
- получает calibrated probability дефолта
- считает ожидаемую прибыль
- возвращает итоговый бизнес-статус: `APPROVED` или `REJECTED_BY_ECONOMICS`

Для локальной проверки запросов есть `test_api.py`.

## Архитектура проекта

```text
.
├── backend.py
├── credit_model.pkl
├── flat_dataset.csv
├── ml_dataset.csv
├── model_eval.txt
├── plot_business_metrics.png
├── plot_roc_curve.png
├── requirements.txt
├── step1_prepare_data.py
├── step2_prepare_ml_data.py
├── step3_train_model.py
├── test_api.py
├── threshold_metrics.xlsx
└── raw_datasets
    ├── data.csv
    ├── hududs.csv
    ├── jins.csv
    ├── kasbs.csv
    ├── mfylar.csv
    ├── sorovnoma_status.csv
    └── tumans.csv
```

## Результаты модели

Метрики из `model_eval.txt`:

| Метрика | Значение |
|---|---|
| ROC-AUC Train | `0.9047` |
| ROC-AUC Test | `0.8632` |
| Accuracy | `0.80` |
| Precision (default = 1) | `0.79` |
| Recall (default = 1) | `0.74` |
| F1-score (default = 1) | `0.76` |

Confusion Matrix при `threshold = 0.5`:

| Показатель | Значение |
|---|---|
| TP | `1404` |
| TN | `2070` |
| FP | `381` |
| FN | `492` |

Краткая интерпретация:

- модель хорошо разделяет классы по ROC-AUC
- разрыв между train и test умеренный, без явного критического overfitting
- recall по дефолтам показывает, что модель находит значимую часть рискованных клиентов
- поверх ML добавлен бизнес-слой принятия решения по ожидаемой прибыли

## Артефакты

- `credit_model.pkl` — сериализованная калиброванная модель
- `model_eval.txt` — итоговый текстовый отчёт по качеству
- `threshold_metrics.xlsx` — метрики качества по разным threshold
- `plot_roc_curve.png` — ROC-кривая
- `plot_business_metrics.png` — график бизнес-метрик

## Визуализации

### ROC Curve

![ROC Curve](plot_roc_curve.png)

### Business Metrics

![Business Metrics](plot_business_metrics.png)

## Быстрый старт

### 1. Установка зависимостей

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Запуск полного pipeline

```bash
python step1_prepare_data.py
python step2_prepare_ml_data.py
python step3_train_model.py
```

### 3. Запуск API

```bash
uvicorn backend:app --reload
```

После запуска документация будет доступна по адресу:

- `http://127.0.0.1:8000/docs`

### 4. Локальный тест API

```bash
python test_api.py
```

## Формат ответа API

Endpoint `/predict` возвращает структуру вида:

```json
{
  "status": "APPROVED",
  "default_probability": 0.1234,
  "expected_profit_uzs": 450000.0,
  "business_metrics": {
    "calculated_pti": 0.21,
    "monthly_payment": 750000.0,
    "goods_ordered": "tv samsung 55 inch"
  }
}
```

---