# api/model.py

from pathlib import Path
from time import perf_counter

import mlflow
import numpy as np
import pandas as pd


# Chemin du modèle exporté depuis MLflow
PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_DIR / "models" / "credit_risk_v3"

MODEL_NAME = "DeployScoringModel_CreditRisk"
MODEL_VERSION = "3"
MODEL_THRESHOLD = 0.5333598706234705


class ScoringModel:
    """Chargement et utilisation du modèle de scoring bancaire."""

    def __init__(self):

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Modèle introuvable : {MODEL_PATH}"
            )

        # Je charge le modèle une seule fois
        self.model = mlflow.pyfunc.load_model(str(MODEL_PATH))

        # Je récupère la signature du modèle
        self.signature = self.model.metadata.signature

        if self.signature is None or self.signature.inputs is None:
            raise ValueError("Le modèle ne possède pas de signature d'entrée.")

        self.input_schema = self.signature.inputs
        self.features = self.input_schema.input_names()

        # Je précalcule les informations utilisées à chaque prédiction.
        self.feature_set = set(self.features)

        self.feature_specs = [
            (column.name, column.type.name, column.required)
            for column in self.input_schema.inputs
        ]

        self.integer_limits = {
            "integer": np.iinfo(np.int32),
            "long": np.iinfo(np.int64)
        }

        self.float_limits = {
            "float": np.finfo(np.float32).max,
            "double": np.finfo(np.float64).max
        }

    def get_info(self):
        """Retourne les informations du modèle."""

        return {
            "model_name": MODEL_NAME,
            "model_version": MODEL_VERSION,
            "model_type": "LightGBM",
            "imputation": "none",
            "threshold": MODEL_THRESHOLD,
            "number_of_features": len(self.features),
            "features": [
                {
                    "name": column.name,
                    "type": column.type.name,
                    "required": column.required
                }
                for column in self.input_schema.inputs
            ]
        }

    @staticmethod
    def validate_business_value(name, value):
        """Je vérifie les plages de valeurs métier de l'API."""

        if name == "DAYS_BIRTH" and not -36525 <= value <= -6575:
            raise ValueError(f"{name} : âge attendu entre 18 et 100 ans.")

        if name in ("AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"):
            if value <= 0:
                raise ValueError(f"{name} doit être strictement positif.")

        if name == "CNT_CHILDREN" and value < 0:
            raise ValueError(f"{name} doit être positif ou nul.")

        if name == "CNT_FAM_MEMBERS" and value < 1:
            raise ValueError(f"{name} doit être supérieur ou égal à 1.")

        if name in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"):
            if not 0 <= value <= 1:
                raise ValueError(f"{name} doit être compris entre 0 et 1.")

    def prepare_input(self, data: dict):
        """Prépare les données selon la signature MLflow."""

        # Je vérifie les variables inconnues.
        unknown_features = sorted(set(data) - self.feature_set)

        if unknown_features:
            raise ValueError(
                f"Variables inconnues : {unknown_features}"
            )

        prepared_data = {}

        for name, dtype, required in self.feature_specs:

            value = data.get(name)

            # Je vérifie les variables obligatoires.
            if required and value is None:
                raise ValueError(
                    f"Variable obligatoire manquante : {name}"
                )

            # Je conserve les valeurs facultatives manquantes.
            if value is None:

                if dtype == "string":
                    prepared_data[name] = np.array(
                        [None], dtype="object"
                    )

                elif dtype == "float":
                    prepared_data[name] = np.array(
                        [np.nan], dtype="float32"
                    )

                else:
                    prepared_data[name] = np.array(
                        [np.nan], dtype="float64"
                    )

                continue

            # Je respecte les types attendus par MLflow.
            if dtype == "string":

                if not isinstance(value, str):
                    raise ValueError(
                        f"{name} doit être une chaîne de caractères."
                    )

                prepared_data[name] = np.array(
                    [value], dtype="object"
                )

            elif dtype in ("integer", "long"):

                if isinstance(value, bool) or not isinstance(
                    value, (int, float)
                ):
                    raise ValueError(
                        f"{name} doit être un entier."
                    )

                if not np.isfinite(value) or int(value) != value:
                    raise ValueError(
                        f"{name} doit être un entier valide."
                    )

                target_dtype = (
                    "int32" if dtype == "integer" else "int64"
                )

                limits = self.integer_limits[dtype]

                if not limits.min <= int(value) <= limits.max:
                    raise ValueError(
                        f"{name} dépasse les limites autorisées."
                    )

                prepared_data[name] = np.array(
                    [int(value)], dtype=target_dtype
                )

            elif dtype in ("float", "double"):

                if isinstance(value, bool) or not isinstance(
                    value, (int, float)
                ):
                    raise ValueError(
                        f"{name} doit être numérique."
                    )

                target_dtype = (
                    "float32" if dtype == "float" else "float64"
                )

                if (
                    not np.isfinite(value)
                    or abs(value) > self.float_limits[dtype]
                ):
                    raise ValueError(
                        f"{name} doit être un nombre fini valide."
                    )

                prepared_data[name] = np.array(
                    [value], dtype=target_dtype
                )

            else:
                raise ValueError(
                    f"Type de variable non pris en charge : {dtype}"
                )

            # Je conserve les contrôles métier existants.
            self.validate_business_value(name, value)

        # Je construis directement le DataFrame à partir
        # des tableaux NumPy en respectant l'ordre des variables.
        return pd.DataFrame(
            prepared_data,
            columns=self.features
        )
    
    
    def predict(self, input_data: pd.DataFrame):
        """Calcule le score et la classe de risque."""

        # Je mesure uniquement le temps d'inférence MLflow
        start = perf_counter()

        prediction = self.model.predict(input_data)

        inference_time_ms = (perf_counter() - start) * 1000

        return {
            "model_version": MODEL_VERSION,
            "probability_default": float(
                prediction["probability_default"].iloc[0]
            ),
            "decision_risk": int(
                prediction["decision_risk"].iloc[0]
            ),
            "threshold": MODEL_THRESHOLD,
            "inference_time_ms": round(inference_time_ms, 4)
        }