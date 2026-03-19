import pandas as pd
import numpy as np
import optuna
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from catboost import CatBoostClassifier
import pickle
import warnings
warnings.filterwarnings('ignore')

print(f"  >>>>  1. Загрузка данных")

cat_cols_to_force = ['oila_status', 'oila_home_type', 'oila_home_owner', 'work_type']
df = pd.read_csv('ml_dataset.csv', dtype={col: str for col in cat_cols_to_force})

print(f"  >>>>  2. mini-NLP")

text_features = ['tovar_models_arr']
df[text_features] = df[text_features].fillna('Missing').astype(str)

cols_to_drop = [
    'mahalla_name', 'district_name', 'region_name', 
    'tovar_models_types_brands_arr', 'tovar_brands_arr', 'tovar_types_arr', 'tovar_types_brands_arr',
    'apply_month', 'apply_day_of_week'
]
df = df.drop(columns=cols_to_drop, errors='ignore')

X = df.drop('target', axis=1)
y = df['target']

cat_features = X.select_dtypes(include=['object', 'string']).columns.tolist()
cat_features = [c for c in cat_features if c not in text_features]
X[cat_features] = X[cat_features].fillna('Missing').astype(str)

print(f"  >>>>  3. Разбиение на Train 60% / Val 20% / Test 20%")

X_train_temp, X_test, y_train_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_train_temp, y_train_temp, test_size=0.25, random_state=42, stratify=y_train_temp)

print(f"  >>>>  4. Подбор параметров на Train/Val")

N_TRIALS = 30

def objective(trial):
    params = {
        'iterations': trial.suggest_int('iterations', 300, 1000),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
        'depth': trial.suggest_int('depth', 4, 8),
        'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1, 10, log=True),
        'random_strength': trial.suggest_float('random_strength', 1e-3, 10.0, log=True),
        'bagging_temperature': trial.suggest_float('bagging_temperature', 0.0, 1.0),
        'auto_class_weights': 'Balanced',
        'cat_features': cat_features,
        'text_features': text_features,
        'eval_metric': 'AUC',
        'random_seed': 42,
        'verbose': False
    }

    trial_model = CatBoostClassifier(**params)
    trial_model.fit(
        X_train, y_train,
        eval_set=(X_val, y_val),
        early_stopping_rounds=30
    )
    val_prob = trial_model.predict_proba(X_val)[:, 1]
    return roc_auc_score(y_val, val_prob)

study = optuna.create_study(
    direction='maximize',
    sampler=optuna.samplers.TPESampler(seed=42)
)
print(f"  >>>>  Запуск {N_TRIALS} trials")

study.optimize(objective, n_trials=N_TRIALS)

print(f"  >>>>  Лучший ROC-AUC (Val): {study.best_value:.4f}")
print(f"  >>>>  Лучшие параметры: {study.best_params}")

print(f"  >>>>  5. Обучение CatBoost")
best_params = dict(study.best_params)
best_params.update({
    'auto_class_weights': 'Balanced',
    'cat_features': cat_features,
    'text_features': text_features,
    'eval_metric': 'AUC',
    'random_seed': 42,
    'verbose': 100
})

model = CatBoostClassifier(**best_params)
model.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=25)

print(f"\n  >>>>  6. Калибровка вероятностей")
calibrator = CalibratedClassifierCV(FrozenEstimator(model), method='isotonic')
calibrator.fit(X_val, y_val)

y_prob_calibrated = calibrator.predict_proba(X_test)[:, 1]
print(f"  >>>>  ROC-AUC на тесте: {roc_auc_score(y_test, y_prob_calibrated):.4f}")

print(f"\n  >>>>  7. ЮНИТ-ЭКОНОМИКА: Математическое ожидание прибыли")
# Я без понятия что это такое, мне ChatGPT сказал добавить, будет лучше, если я добавлю, так что добавляю.
# Он объяснил это так, допустим: 
# Маржа (Margin) банка с хорошего клиента = 25% от суммы кредита
# Убыток (Loss) при дефолте = 60% от суммы кредита (40% удается вернуть через суд/коллекторов)

test_contracts = X_test['contract_summa'].values
margins = test_contracts * 0.25
losses = test_contracts * 0.60

# Формула E[Profit] = (1 - P) * Margin - P * Loss
expected_profits = (1 - y_prob_calibrated) * margins - y_prob_calibrated * losses

# Одобряем ТОЛЬКО если E[Profit] > 0
approved_mask = expected_profits > 0

# Подсчет реальных финансовых итогов на Тестовой выборке
total_profit_expected = expected_profits[approved_mask].sum()
actual_defaults_approved = y_test[approved_mask].sum()
total_approved = approved_mask.sum()

print(f"  >>>>  ===========================================")
print(f"  >>>>  Всего заявок: {len(y_test)}")
print(f"  >>>>  Одобрено заявок (где E[Profit] > 0): {total_approved} ({(total_approved/len(y_test))*100:.1f}%)")
print(f"  >>>>  Дефолтов среди одобренных: {actual_defaults_approved} ({(actual_defaults_approved/total_approved)*100:.1f}%)")
print(f"  >>>>  Ожидаемая чистая прибыль банка: {total_profit_expected:,.0f} UZS") # Теоретически мы все богатые :D
print(f"  >>>>  ===========================================")

with open('credit_model.pkl', 'wb') as f:
    pickle.dump(calibrator, f)

print(f"\n  >>>>  Калиброванная модель сохранена в 'credit_model.pkl'")
