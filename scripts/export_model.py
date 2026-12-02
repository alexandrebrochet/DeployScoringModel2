from pathlib import Path
import shutil
import os
import mlflow

# Répertoire du projet actuel
PROJECT_DIR = Path(__file__).resolve().parents[1]

# Base MLflow du premier projet
SOURCE_DIR = PROJECT_DIR.parent / "DeployScoringModel"
DB_PATH = SOURCE_DIR / "mlflow_tracking.db"

# Configuration MLflow
TRACKING_URI = f"sqlite:///{DB_PATH.as_posix()}"

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_registry_uri(TRACKING_URI)

# Modèle sélectionné dans la partie 1
MODEL_NAME = "DeployScoringModel_CreditRisk"
MODEL_VERSION = "3"
MODEL_URI = f"models:/{MODEL_NAME}/{MODEL_VERSION}"

# Répertoire de destination
DESTINATION = PROJECT_DIR / "models" / "credit_risk_v3"

if not DB_PATH.exists():
    raise FileNotFoundError(DB_PATH)

if DESTINATION.exists():
    raise FileExistsError(
        f"Le modèle existe déjà : {DESTINATION}"
    )

print(f"Export du modèle : {MODEL_URI}")

# Récupération des artefacts MLflow
os.chdir(SOURCE_DIR)
local_path = mlflow.artifacts.download_artifacts(
    artifact_uri=MODEL_URI
)

# Copie du modèle dans le nouveau projet
shutil.copytree(local_path, DESTINATION)

print(f"Modèle exporté dans : {DESTINATION}")

# Vérification du chargement
model = mlflow.pyfunc.load_model(str(DESTINATION))

print("Chargement du modèle : OK")
print("Signature du modèle :")
print(model.metadata.signature)