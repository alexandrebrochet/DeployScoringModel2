from pathlib import Path
import hashlib

import yaml
import mlflow

PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_DIR / "models" / "credit_risk_v3"

METADATA_PATH = MODEL_DIR / "MLmodel"
MODEL_PATH = MODEL_DIR / "python_model.pkl"


def calculate_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# Empreinte du modèle avant modification
hash_before = calculate_hash(MODEL_PATH)

# Lecture des métadonnées MLflow
with METADATA_PATH.open("r", encoding="utf-8") as file:
    metadata = yaml.safe_load(file)

# Suppression des références aux exemples de données
metadata.pop("saved_input_example_info", None)

# Suppression du chemin absolu de l'ancien projet
metadata.pop("artifact_path", None)

# Suppression des fichiers contenant les exemples
for filename in [
    "input_example.json",
    "serving_input_example.json"
]:
    path = MODEL_DIR / filename

    if path.exists():
        path.unlink()
        print(f"Fichier supprimé : {filename}")

# Mise à jour des métadonnées
with METADATA_PATH.open("w", encoding="utf-8") as file:
    yaml.safe_dump(
        metadata,
        file,
        sort_keys=False,
        allow_unicode=True
    )

# Vérification de l'intégrité du modèle entraîné
hash_after = calculate_hash(MODEL_PATH)

assert hash_before == hash_after

print("Intégrité du modèle : OK")
print(f"SHA256 : {hash_after}")

# Vérification du chargement MLflow
model = mlflow.pyfunc.load_model(str(MODEL_DIR))

assert model.metadata.signature is not None

print("Signature du modèle : OK")
print("Chargement du modèle : OK")
print("Préparation du modèle pour publication terminée.")