import requests
import json

url = "http://127.0.0.1:8000/predict"

clients = [
    {
        "name": "Senior-разработчик (Телевизор)",
        "payload": {"birth_date": "1985-10-15", "jins": "Erkak", "region_name": "Toshkent shahri", "district_name": "Chilonzor tumani", "mahalla_name": "Katta Chilonzor", "oila_status": "1", "oila_azo_soni": 4, "oila_home_type": "1", "oila_home_owner": "1", "oila_main_xarajat": 3000000, "work_type": "1", "profession_name": "Dasturchi", "work_lavozim": "Senior", "work_salary": 15000000, "tovar_models_arr": "tv samsung 55 inch", "tovar_types_arr": "телевизор", "tovar_brands_arr": "samsung", "tovar_types_brands_arr": "телевизор_samsung", "tovar_models_types_brands_arr": "tv samsung 55 inch_телевизор_samsung", "tovars_amount": 3500000, "contract_kmuddati_months": 3, "contract_summa": 3500000}
    },
    {
        "name": "Студент/Продавец (iPhone)",
        "payload": {"birth_date": "2005-02-20", "jins": "Erkak", "region_name": "Samarqand viloyati", "district_name": "Urgut tumani", "mahalla_name": "Ipak Yuli", "oila_status": "2", "oila_azo_soni": 2, "oila_home_type": "2", "oila_home_owner": "2", "oila_main_xarajat": 1500000, "work_type": "6", "profession_name": "Sotuvchi", "work_lavozim": "Hodim", "work_salary": 3000000, "tovar_models_arr": "iphone 16 pro max 256gb", "tovar_types_arr": "смартфон", "tovar_brands_arr": "apple", "tovar_types_brands_arr": "смартфон_apple", "tovar_models_types_brands_arr": "iphone 16 pro max 256gb_смартфон_apple", "tovars_amount": 22000000, "contract_kmuddati_months": 12, "contract_summa": 22000000}
    },
    {
        "name": "Учительница (Стиралка)",
        "payload": {"birth_date": "1996-07-08", "jins": "Ayol", "region_name": "Buxoro viloyati", "district_name": "Gijduvon tumani", "mahalla_name": "Navoiy", "oila_status": "1", "oila_azo_soni": 3, "oila_home_type": "2", "oila_home_owner": "1", "oila_main_xarajat": 2000000, "work_type": "1", "profession_name": "O'qituvchi", "work_lavozim": "Mutaxassis", "work_salary": 6000000, "tovar_models_arr": "стиральная машина lg 8kg", "tovar_types_arr": "стиральная машина", "tovar_brands_arr": "lg", "tovar_types_brands_arr": "стиральная машина_lg", "tovar_models_types_brands_arr": "стиральная машина lg 8kg_стиральная машина_lg", "tovars_amount": 7500000, "contract_kmuddati_months": 6, "contract_summa": 7500000}
    },
    {
        "name": "Водитель (Микроволновка)",
        "payload": {"birth_date": "1990-11-30", "jins": "Erkak", "region_name": "Andijon viloyati", "district_name": "Asaka tumani", "mahalla_name": "Mustaqillik", "oila_status": "1", "oila_azo_soni": 5, "oila_home_type": "1", "oila_home_owner": "1", "oila_main_xarajat": 1500000, "work_type": "1", "profession_name": "Haydovchi", "work_lavozim": "Hodim", "work_salary": 3000000, "tovar_models_arr": "микроволновая печь artel", "tovar_types_arr": "микроволновая печь", "tovar_brands_arr": "artel", "tovar_types_brands_arr": "микроволновая печь_artel", "tovar_models_types_brands_arr": "микроволновая печь artel_микроволновая печь_artel", "tovars_amount": 1200000, "contract_kmuddati_months": 3, "contract_summa": 1200000}
    }
]

for i, client in enumerate(clients, 1):
    response = requests.post(url, json=client["payload"])
    print(f"\n--- Клиент {i}: {client['name']} ---")
    print(json.dumps(response.json(), indent=2, ensure_ascii=False))