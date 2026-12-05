import importlib.util
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from api.model import ScoringModel
from scripts.benchmark_api import generate_profiles


PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_DIR / "results" / "optimisation"

N_WARMUP = 20
N_REQUESTS = 500
N_REPEATS = 3
SEED = 42


def load_original_model():
    """Je charge la classe originale sans modifier le modèle."""

    path = RESULTS_DIR / "model_avant.py"

    spec = importlib.util.spec_from_file_location(
        "model_avant", path
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # Je conserve le chemin réel du modèle exporté.
    module.MODEL_PATH = (
        PROJECT_DIR / "models" / "credit_risk_v3"
    )

    return module.ScoringModel()


def measure_preparation(model, profiles):
    """Je mesure uniquement la préparation des données."""

    durations = []

    for client in profiles:
        start = perf_counter()

        model.prepare_input(client)

        duration = (perf_counter() - start) * 1000
        durations.append(duration)

    return durations


def statistics(values):
    """Je calcule les indicateurs de performance."""

    return {
        "mean_ms": float(np.mean(values)),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
        "min_ms": float(np.min(values)),
        "max_ms": float(np.max(values))
    }


def main():

    print("Chargement des deux versions...")

    original = load_original_model()
    optimized = ScoringModel()

    profiles = generate_profiles(
        N_WARMUP + N_REQUESTS, SEED
    )

    warmup_profiles = profiles[:N_WARMUP]
    test_profiles = profiles[N_WARMUP:]

    print("\nVérification de l'équivalence des données...")

    for client in test_profiles:

        before = original.prepare_input(client)
        after = optimized.prepare_input(client)

        # Je vérifie les valeurs, les types et les colonnes.
        pd.testing.assert_frame_equal(
            before,
            after,
            check_dtype=True,
            check_exact=True
        )

    print("500 DataFrames strictement identiques : OK")

    print("\nPréchauffage...")

    for client in warmup_profiles:
        original.prepare_input(client)
        optimized.prepare_input(client)

    before_times = []
    after_times = []

    # J'alterne l'ordre des mesures pour limiter
    # l'influence des conditions d'exécution.

    for repeat in range(N_REPEATS):

        print(f"Répétition {repeat + 1}/{N_REPEATS}")

        if repeat % 2 == 0:

            before_times.extend(
                measure_preparation(original, test_profiles)
            )

            after_times.extend(
                measure_preparation(optimized, test_profiles)
            )

        else:

            after_times.extend(
                measure_preparation(optimized, test_profiles)
            )

            before_times.extend(
                measure_preparation(original, test_profiles)
            )

    before_stats = statistics(before_times)
    after_stats = statistics(after_times)

    comparison = pd.DataFrame({
        "Avant": before_stats,
        "S1": after_stats
    })

    comparison["Gain (%)"] = (
        (comparison["Avant"] - comparison["S1"])
        / comparison["Avant"] * 100
    )

    print("\nRésultats en millisecondes :")
    print(comparison.round(4))

    speedup = (
        before_stats["mean_ms"]
        / after_stats["mean_ms"]
    )

    print(f"\nFacteur d'accélération : x{speedup:.2f}")

    results = {
        "strategy": "S1",
        "seed": SEED,
        "profiles": N_REQUESTS,
        "repeats": N_REPEATS,
        "measurements_per_version": len(before_times),
        "identical_dataframes": N_REQUESTS,
        "before": before_stats,
        "after": after_stats,
        "speedup": speedup
    }

    output_path = RESULTS_DIR / "benchmark_s1.json"

    output_path.write_text(
        json.dumps(results, indent=4),
        encoding="utf-8"
    )

    print(f"\nRésultats enregistrés : {output_path}")


if __name__ == "__main__":
    main()