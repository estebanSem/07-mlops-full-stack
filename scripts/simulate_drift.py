# scripts/simulate_drift.py
import requests
import random
import time
import sys
import json

API_URL = "http://localhost:8000/predict"


with open("dagster_mlops/request.json", "r") as f:
    BASE_REQUEST = json.load(f)

def send_request(age: int, income: int):
    payload = BASE_REQUEST.copy()
    payload["Age"] = age
    payload["MonthlyIncome"] = income
    response = requests.post(API_URL, json=payload)
    return response.json()

def send_normal_data(n=20):
    print(f"Enviando {n} predicciones normales...")
    for _ in range(n):
        send_request(
            age=random.randint(25, 60),
            income=random.randint(3000, 10000)
        )
    print(f"✅ {n} predicciones normales enviadas")

def send_drifted_data(n=20):
    print(f"Enviando {n} predicciones con drift...")
    for _ in range(n):
        send_request(
            age=random.randint(65, 85),
            income=random.randint(50000, 95000)
        )
    print(f"⚠️ {n} predicciones con drift enviadas")

def send_quality_issues(n=10):
    """
    Datos con problemas de calidad:
    - valores negativos
    - rangos imposibles
    Simula un bug en el sistema que alimenta la API
    """
    print(f"Enviando {n} predicciones con problemas de calidad...")
    issues = [
        {"Age": -5, "MonthlyIncome": 50000},       # edad negativa
        {"Age": 150, "MonthlyIncome": 50000},      # edad imposible
        {"Age": 40, "MonthlyIncome": -1000},       # ingreso negativo
        {"Age": 40, "MonthlyIncome": 999999999},   # ingreso imposible
    ]
    for i in range(n):

        num = random.randint(0,3)

        send_request(age = issues[num]['Age'], income= issues[num]['MonthlyIncome'])
        time.sleep(0.2)
    print(f"🔴 {n} predicciones con problemas de calidad enviadas")

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "normal"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 20

    if mode == "normal":
        send_normal_data(n)
    elif mode == "drift":
        send_drifted_data(n)
    elif mode == "quality":
        send_quality_issues(n)
    else:
        print("Uso: python simulate_drift.py [normal|drift|quality] [n]")