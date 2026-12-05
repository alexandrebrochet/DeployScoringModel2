import json
import random
import time
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import requests

from api.schemas import EXAMPLE_CLIENT


# Configuration du benchmark
API_URL = (
    "https://sharp-leakey.152-228-141-103.plesk.page/api/predict"
)

N_WARMUP = 20
N_REQUESTS = 500
SEED = 42

PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_DIR / "results" / "optimisation"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# À modifier uniquement après optimisation
BENCHMARK_NAME = "avant"


def generate_profiles(n, seed):
    """Je génère des profils reproductibles pour mes benchmarks."""

    rng = random.Random(seed)
    profiles = []

    for _ in range(n):
        client = EXAMPLE_CLIENT.copy()

        client["AMT_INCOME_TOTAL"] = rng.uniform(80000, 300000)
        client["AMT_CREDIT"] = rng.uniform(100000, 900000)
        client["AMT_ANNUITY"] = rng.uniform(10000, 50000)
        client["AMT_GOODS_PRICE"] = client["AMT_CREDIT"]

        for feature in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]:
            client[feature] = rng.uniform(0.1, 0.9)

        client["CREDIT_INCOME_PERCENT"] = (
            client["AMT_CREDIT"] / client["AMT_INCOME_TOTAL"]
        )

        client["ANNUITY_INCOME_PERCENT"] = (
            client["AMT_ANNUITY"] / client["AMT_INCOME_TOTAL"]
        )

        client["CREDIT_TERM"] = (
            client["AMT_CREDIT"] / client["AMT_ANNUITY"]
        )

        profiles.append(client)

    return profiles


def statistics(values):
    """Je calcule les principaux indicateurs de performance."""

    if not values:
        return None

    return {
        "mean": round(float(np.mean(values)), 4),
        "median": round(float(np.median(values)), 4),
        "p95": round(float(np.percentile(values, 95)), 4),
        "p99": round(float(np.percentile(values, 99)), 4),
        "min": round(float(np.min(values)), 4),
        "max": round(float(np.max(values)), 4),
    }


def main():

    profiles = generate_profiles(
        N_WARMUP + N_REQUESTS, SEED
    )

    results = []

    with requests.Session() as session:

        # Préchauffage exclu des mesures
        print(f"Préchauffage : {N_WARMUP} requêtes")

        for client in profiles[:N_WARMUP]:
            response = session.post(
                API_URL,
                json={"data": client},
                timeout=10,
            )
            response.raise_for_status()

        print(f"Benchmark : {N_REQUESTS} requêtes")

        started_at = datetime.now(timezone.utc).isoformat()
        benchmark_start = time.perf_counter()

        for i, client in enumerate(profiles[N_WARMUP:], start=1):

            start = time.perf_counter()

            try:
                response = session.post(
                    API_URL,
                    json={"data": client},
                    timeout=10,
                )

                latency = (time.perf_counter() - start) * 1000

                result = {
                    "request": i,
                    "status_code": response.status_code,
                    "http_latency_ms": round(latency, 4),
                }

                if response.status_code == 200:
                    data = response.json()

                    result.update({
                        "model_version": data["model_version"],
                        "inference_time_ms": data["inference_time_ms"],
                        "score": data["probability_default"],
                        "decision": data["decision_risk"],
                    })

            except requests.RequestException as exc:
                result = {
                    "request": i,
                    "status_code": None,
                    "error": str(exc),
                }

            results.append(result)

            if i % 50 == 0:
                print(f"{i}/{N_REQUESTS} requêtes")

        duration = time.perf_counter() - benchmark_start
        ended_at = datetime.now(timezone.utc).isoformat()

    success = [
        r for r in results if r["status_code"] == 200
    ]

    summary = {
        "benchmark": BENCHMARK_NAME,
        "started_at": started_at,
        "ended_at": ended_at,
        "seed": SEED,
        "warmup": N_WARMUP,
        "requests": N_REQUESTS,
        "success": len(success),
        "errors": N_REQUESTS - len(success),
        "success_rate_pct": len(success) / N_REQUESTS * 100,
        "duration_seconds": round(duration, 4),
        "requests_per_second": round(N_REQUESTS / duration, 4),
        "inference_ms": statistics([
            r["inference_time_ms"] for r in success
        ]),
        "http_latency_ms": statistics([
            r["http_latency_ms"] for r in success
        ]),
    }

    output = {
        "summary": summary,
        "requests": results,
    }

    output_path = RESULTS_DIR / f"benchmark_{BENCHMARK_NAME}.json"

    output_path.write_text(
        json.dumps(output, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nRésultats du benchmark")
    print(json.dumps(summary, indent=4, ensure_ascii=False))
    print(f"\nFichier enregistré : {output_path}")


if __name__ == "__main__":
    main()