import pandas as pd
import numpy as np
import os

DATA_DIR = 'raw_datasets/'

print(f"  >>>>  1. Загрузка данных")

df = pd.read_csv(os.path.join(DATA_DIR, 'data.csv'))

print(f"  >>>>  2. Загрузка справочников и маппинг")

def create_mapping_dict(filename, key_col='id', val_col='name'):
    ref_df = pd.read_csv(os.path.join(DATA_DIR, filename), skipinitialspace=True)
    ref_df.columns = ref_df.columns.str.strip()
    return dict(zip(ref_df[key_col], ref_df[val_col]))

df['jins'] = df['jins'].map(create_mapping_dict('jins.csv'))
df['viloyat_id'] = df['viloyat_id'].map(create_mapping_dict('hududs.csv'))
df['tuman_id'] = df['tuman_id'].map(create_mapping_dict('tumans.csv'))
df['work_kasb_id'] = df['work_kasb_id'].map(create_mapping_dict('kasbs.csv'))
df['mfy_id'] = df['mfy_id'].map(create_mapping_dict('mfylar.csv', key_col='mfy_id'))

df = df.rename(columns={
    'viloyat_id': 'region_name',
    'tuman_id': 'district_name',
    'mfy_id': 'mahalla_name',
    'work_kasb_id': 'profession_name'
})

print(f"  >>>>  3. Восстановление отказников и лечение пустых полей")

df['contract_summa'] = df['contract_summa'].fillna(df['tovars_amount'])
df['contract_kmuddati_months'] = df['contract_kmuddati_months'].fillna(12)

print(f"  >>>>  4. Формирование Target (Разметка плохих и хороших клиентов)")

invalid_statuses = [2, 4, 7]
df['target'] = np.where(
    (df['cumulative_delays'] > 90) | (df['sorovnoma_status'].isin(invalid_statuses)),
    1, # 1 - Дефолт 
    0  # 0 - Хороший клиент
)

print(f"  >>>>  5. Удаление Утечки Данных")

columns_to_drop = [
    'cumulative_delays',   
    'sorovnoma_status',    
    'client_status',       
    'contract_close_date'  
]
df = df.drop(columns=columns_to_drop, errors='ignore')

df.to_csv('flat_dataset.csv', index=False)

print(f"  >>>>  ✅ Успешно! Итоговая таблица для обучения: {df.shape[0]} строк.")
