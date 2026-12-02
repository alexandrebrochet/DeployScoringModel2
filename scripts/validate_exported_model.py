from pathlib import Path
import os

import mlflow
import numpy as np
import pandas as pd

# Répertoires des deux projets
PROJECT_DIR = Path(__file__).resolve().parents[1]
SOURCE_DIR = PROJECT_DIR.parent / "DeployScoringModel"

# Configuration MLflow du premier projet
DB_PATH = SOURCE_DIR / "mlflow_tracking.db"
TRACKING_URI = f"sqlite:///{DB_PATH.as_posix()}"

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_registry_uri(TRACKING_URI)

MODEL_URI = "models:/DeployScoringModel_CreditRisk/3"
MODEL_PATH = PROJECT_DIR / "models" / "credit_risk_v3"

# Seuil métier retenu dans la première partie
THRESHOLD = 0.5333598706234705

# Chargement des données de test
data = pd.read_parquet(
    PROJECT_DIR / "data/processed/application_test_light.parquet"
)

# Sélection de 100 clients pour la validation
X = data.drop(
    columns=["SK_ID_CURR", "TARGET"],
    errors="ignore"
).head(100).copy()

X = X.replace([np.inf, -np.inf], np.nan)

# Chargement du modèle original
print("Chargement du modèle original V3...")

os.chdir(SOURCE_DIR)

original_model = mlflow.pyfunc.load_model(MODEL_URI)

# Chargement du modèle exporté
print("Chargement du modèle exporté...")

os.chdir(PROJECT_DIR)

exported_model = mlflow.pyfunc.load_model(str(MODEL_PATH))

# Prédictions
pred_original = original_model.predict(X)
pred_exported = exported_model.predict(X)

# Comparaison des scores
scores_original = pred_original["probability_default"].to_numpy()
scores_exported = pred_exported["probability_default"].to_numpy()

scores_identiques = np.array_equal(
    scores_original,
    scores_exported
)

# Comparaison des décisions
decisions_identiques = np.array_equal(
    pred_original["decision_risk"],
    pred_exported["decision_risk"]
)

# Vérification du seuil métier
decisions_attendues = (
    scores_exported >= THRESHOLD
).astype(int)

seuil_valide = np.array_equal(
    decisions_attendues,
    pred_exported["decision_risk"]
)

# Vérification des scores
scores_valides = bool(
    np.isfinite(scores_exported).all()
    and (scores_exported >= 0).all()
    and (scores_exported <= 1).all()
)

# Affichage des résultats
print("\n--- Validation du modèle exporté ---")

print(f"Nombre de clients : {len(X)}")
print(f"Nombre de variables : {X.shape[1]}")
print(f"Scores identiques : {scores_identiques}")
print(f"Décisions identiques : {decisions_identiques}")
print(f"Seuil métier respecté : {seuil_valide}")
print(f"Scores valides : {scores_valides}")

print(
    "Écart maximal entre les scores :",
    np.max(np.abs(scores_original - scores_exported))
)

# Contrôles de validation
assert len(X) == 100
assert X.shape[1] == 70
assert scores_identiques
assert decisions_identiques
assert seuil_valide
assert scores_valides

print("\nValidation du modèle V3 réussie.")