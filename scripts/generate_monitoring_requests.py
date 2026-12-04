import random
import time
import requests

from api.schemas import EXAMPLE_CLIENT

API_URL = (
    "https://sharp-leakey.152-228-141-103.plesk.page"
    "/api/predict"
)

N_REQUESTS = 400

random.seed(42)

success = 0
errors = 0

start = time.perf_counter()

for i in range(N_REQUESTS):

    # Je pars d'un profil client fictif
    client = EXAMPLE_CLIENT.copy()

    # Je fais varier les caractéristiques financières
    client["AMT_INCOME_TOTAL"] = random.uniform(80000, 300000)
    client["AMT_CREDIT"] = random.uniform(100000, 900000)
    client["AMT_ANNUITY"] = random.uniform(10000, 50000)
    client["AMT_GOODS_PRICE"] = client["AMT_CREDIT"]

    # Je fais varier les scores externes
    for feature in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]:
        client[feature] = random.uniform(0.1, 0.9)

    # Je recalcule les ratios financiers
    client["CREDIT_INCOME_PERCENT"] = (
        client["AMT_CREDIT"] / client["AMT_INCOME_TOTAL"]
    )

    client["ANNUITY_INCOME_PERCENT"] = (
        client["AMT_ANNUITY"] / client["AMT_INCOME_TOTAL"]
    )

    client["CREDIT_TERM"] = (
        client["AMT_CREDIT"] / client["AMT_ANNUITY"]
    )

    try:
        response = requests.post(
            API_URL,
            json={"data": client},
            timeout=10
        )

        if response.status_code == 200:
            success += 1
            result = response.json()

            print(
                f"{i + 1}/{N_REQUESTS} - OK - "
                f"Score : {result['probability_default']:.4f} - "
                f"Inférence : {result['inference_time_ms']:.2f} ms"
            )
        else:
            errors += 1
            print(f"{i + 1}/{N_REQUESTS} - HTTP {response.status_code}")

    except requests.RequestException as exc:
        errors += 1
        print(f"Erreur : {exc}")

    # Je limite la fréquence des appels
    time.sleep(0.2)

duration = time.perf_counter() - start

print("\n--- BILAN ---")
print(f"Requêtes : {N_REQUESTS}")
print(f"Succès : {success}")
print(f"Erreurs : {errors}")
print(f"Durée totale : {duration:.2f} s")