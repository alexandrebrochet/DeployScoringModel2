import cProfile
import pstats
import time

from api.model import ScoringModel
from api.schemas import EXAMPLE_CLIENT

N_WARMUP = 20
N_REQUESTS = 500


def main():
    # Je charge le modèle une seule fois.
    print("Chargement du modèle V3...")
    model = ScoringModel()

    # Je réalise un préchauffage avant le profiling.
    print(f"Préchauffage : {N_WARMUP} prédictions")

    for _ in range(N_WARMUP):
        prepared = model.prepare_input(EXAMPLE_CLIENT.copy())
        model.predict(prepared)

    # Je mesure la préparation des données et l'inférence.
    print(f"Profiling : {N_REQUESTS} prédictions")

    profiler = cProfile.Profile()

    start = time.perf_counter()

    profiler.enable()

    for _ in range(N_REQUESTS):
        prepared = model.prepare_input(EXAMPLE_CLIENT.copy())
        model.predict(prepared)

    profiler.disable()

    duration = time.perf_counter() - start

    print(f"\nDurée totale : {duration:.4f} secondes")

    print("\n--- Classement par temps cumulé ---\n")

    stats = pstats.Stats(profiler)
    stats.strip_dirs()
    stats.sort_stats("cumulative")
    stats.print_stats(40)

    print("\n--- Classement par temps propre ---\n")

    stats.sort_stats("tottime")
    stats.print_stats(40)

    profiler.dump_stats("/tmp/profile_model_avant.prof")


if __name__ == "__main__":
    main()