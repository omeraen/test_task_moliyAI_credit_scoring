import pandas as pd

print(f"  >>>>  1. Загрузка данных")

df = pd.read_csv('flat_dataset.csv')

print(f"  >>>>  2. Обработка дат и вычисление возраста")

# Cтроки > datetime
df['birth_date'] = pd.to_datetime(df['birth_date'], errors='coerce')
df['sorovnoma_created_at'] = pd.to_datetime(df['sorovnoma_created_at'], errors='coerce')

# Возраст в годах на момент подачи заявки
df['age_at_application'] = (df['sorovnoma_created_at'] - df['birth_date']).dt.days // 365

# Cезонность из даты заявки
df['apply_month'] = df['sorovnoma_created_at'].dt.month
df['apply_day_of_week'] = df['sorovnoma_created_at'].dt.dayofweek

# Финансовые колонки к числам
for col in ['work_salary', 'oila_azo_soni', 'contract_summa', 'contract_kmuddati_months']:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Замена нулей в знаменателе на 1 для безопасного деления
safe_salary = df['work_salary'].replace(0, 1)
safe_family_size = df['oila_azo_soni'].replace(0, 1)
safe_months = df['contract_kmuddati_months'].replace(0, 1)

# Ежемесячный платеж по контракту
df['monthly_payment'] = df['contract_summa'] / safe_months

# Какую долю ЗП будем платежом
df['pti_ratio'] = df['monthly_payment'] / safe_salary

# Остаток денег на одного члена семьи после выплаты нашего кредита
df['money_left_per_person'] = (df['work_salary'] - df['monthly_payment']) / safe_family_size

# Отношение суммы товара к зарплате
df['loan_to_salary_ratio'] = df['contract_summa'] / safe_salary

print(f"  >>>>  3. Трансформация географии")

# Средня ЗП каждого региона на основе мок данных
regional_avg_salary = df.groupby('region_name')['work_salary'].transform('mean')

# Во сколько раз ЗП клиента больше/меньше средней по его региону
# Если > 1.0, значит клиент зарабатывает больше соседей. Если < 1.0 - меньше
df['salary_to_region_avg_ratio'] = df['work_salary'] / regional_avg_salary

# NaN > средняя зп региону
df['salary_to_region_avg_ratio'] = df['salary_to_region_avg_ratio'].fillna(1.0)

print(f"  >>>>  4. Исправление данных для CatBoost")

categorical_ids = ['oila_status', 'oila_home_type', 'oila_home_owner', 'work_type']
df[categorical_ids] = df[categorical_ids].astype(str)

print(f"  >>>>  5. Очистка мусора и заполнение пропусков")

columns_to_drop = [
    'id', 'user_uid', 'birth_date', 'sorovnoma_created_at', 'contract_issue_date'
]
df = df.drop(columns=columns_to_drop, errors='ignore')

# Все NaN в текстовых колонках > 'Missing'
cat_features = df.select_dtypes(include=['object', 'string']).columns.tolist()
df[cat_features] = df[cat_features].fillna('Missing').astype(str)

df.to_csv('ml_dataset.csv', index=False)

print(f"  >>>>  ✅ Успешно! Сгенерировано колонок: {df.shape[1]}")
