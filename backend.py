from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import numpy as np
import pickle

app = FastAPI(title="Smart Credit Scoring API", version="3.0")

# 1. Загрузка модели
print("Загрузка модели...")
with open('credit_model.pkl', 'rb') as f:
    calibrator = pickle.load(f)

# CatBoost
catboost_model = calibrator.calibrated_classifiers_[0].estimator
MODEL_FEATURES = catboost_model.feature_names_
MODEL_CAT_FEATURES = [MODEL_FEATURES[i] for i in catboost_model.get_cat_feature_indices()]

# Словарик средних зарплат 
REGIONAL_AVG_SALARY = {
    "Toshkent shahri": 6000000, "Toshkent viloyati": 4500000, "Samarqand viloyati": 4000000,
    "Buxoro viloyati": 4000000, "Andijon viloyati": 3500000, "Fargona viloyati": 3500000,
    "default": 3500000 
}

class CreditRequest(BaseModel):
    birth_date: str                 
    jins: str                       
    region_name: str                
    district_name: str              
    mahalla_name: str               
    oila_status: str                
    oila_azo_soni: int              
    oila_home_type: str             
    oila_home_owner: str            
    oila_main_xarajat: float        
    work_type: str                  
    profession_name: str            
    work_lavozim: str               
    work_salary: float              
    tovar_models_arr: str
    tovar_types_arr: str            
    tovar_brands_arr: str           
    tovar_types_brands_arr: str     
    tovar_models_types_brands_arr: str 
    tovars_amount: float            
    contract_kmuddati_months: int   
    contract_summa: float           

@app.post("/predict")
def predict_default(request: CreditRequest):
    try:
        input_data = pd.DataFrame([request.model_dump()])
        
        # --- 1. БИЗНЕС-ПРАВИЛА (HARD RULES) ---
        safe_salary = max(input_data['work_salary'][0], 1)
        safe_months = max(input_data['contract_kmuddati_months'][0], 1)
        
        monthly_payment_value = input_data['contract_summa'][0] / safe_months
        pti_ratio_value = monthly_payment_value / safe_salary
        
        # ЖЕСТКИЙ ОТКАЗ: Вышибала по-прежнему на входе
        # if pti_ratio_value > 0.50:
        #     return {
        #         "status": "REJECTED_BY_POLICY",
        #         "reason": "Ежемесячный платеж превышает 50% от дохода (Высокий PTI).",
        #         "default_probability": None,
        #         "expected_profit_uzs": None,
        #         "business_metrics": {"calculated_pti": float(round(pti_ratio_value, 3))}
        #     }

        # --- 2. FEATURE ENGINEERING ---
        region = request.region_name
        avg_regional_salary = REGIONAL_AVG_SALARY.get(region, REGIONAL_AVG_SALARY["default"])
        input_data['salary_to_region_avg_ratio'] = input_data['work_salary'][0] / avg_regional_salary

        birth_date = pd.to_datetime(input_data['birth_date'][0])
        input_data['age_at_application'] = (pd.Timestamp.now() - birth_date).days // 365
        
        safe_family_size = max(input_data['oila_azo_soni'][0], 1)
        input_data['monthly_payment'] = monthly_payment_value
        input_data['pti_ratio'] = pti_ratio_value
        input_data['money_left_per_person'] = (input_data['work_salary'][0] - monthly_payment_value) / safe_family_size
        input_data['loan_to_salary_ratio'] = input_data['contract_summa'][0] / safe_salary
        
        # --- 3. ФОРМАТИРОВАНИЕ ДАННЫХ ДЛЯ МОДЕЛИ ---
        for col in MODEL_FEATURES:
            if col not in input_data.columns:
                input_data[col] = np.nan
                
        input_data = input_data[MODEL_FEATURES]
        # Заполняем пропуски в категориальных и текстовых признаках
        input_data[MODEL_CAT_FEATURES] = input_data[MODEL_CAT_FEATURES].fillna('Missing').astype(str)

        # --- 4. ПРЕДСКАЗАНИЕ ML (Калиброванное) ---
        default_probability = calibrator.predict_proba(input_data)[0][1]
        
        # --- 5. ЮНИТ-ЭКОНОМИКА (Принимаем решение на основе денег) ---
        contract_summa = input_data['contract_summa'][0]
        margin = contract_summa * 0.25 # Потенциальная прибыль
        loss = contract_summa * 0.60   # Потенциальный убыток при невозврате
        
        expected_profit = (1 - default_probability) * margin - (default_probability * loss)
        
        # Одобряем только если математическое ожидание прибыли больше нуля!
        is_approved = bool(expected_profit > 0)

        return {
            "status": "APPROVED" if is_approved else "REJECTED_BY_ECONOMICS",
            "default_probability": float(round(default_probability, 4)),
            "expected_profit_uzs": float(round(expected_profit, 2)), # Показываем ожидаемую прибыль!
            "business_metrics": {
                "calculated_pti": float(round(pti_ratio_value, 3)),
                "monthly_payment": float(round(monthly_payment_value, 2)),
                "goods_ordered": input_data['tovar_models_arr'][0] # Для логов, чтобы видеть, что прочел NLP
            }
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Ошибка обработки: {str(e)}")