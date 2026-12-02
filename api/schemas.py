# api/schemas.py

from typing import Dict, Union, Optional

from pydantic import (
    BaseModel,
    Field,
    StrictInt,
    StrictFloat,
    StrictStr,
    ConfigDict
)


# Profil client fictif utilisé pour tester l'API
EXAMPLE_CLIENT = {
    "NAME_CONTRACT_TYPE": "Cash loans",
    "FLAG_OWN_REALTY": "Y",
    "CNT_CHILDREN": 1,
    "AMT_INCOME_TOTAL": 180000.0,
    "AMT_CREDIT": 450000.0,
    "AMT_ANNUITY": 25000.0,
    "AMT_GOODS_PRICE": 450000.0,
    "NAME_INCOME_TYPE": "Working",
    "NAME_EDUCATION_TYPE": "Secondary / secondary special",
    "NAME_FAMILY_STATUS": "Married",
    "NAME_HOUSING_TYPE": "House / apartment",
    "DAYS_BIRTH": -14600,
    "OCCUPATION_TYPE": "Laborers",
    "CNT_FAM_MEMBERS": 3.0,
    "LIVE_CITY_NOT_WORK_CITY": 0,
    "EXT_SOURCE_1": 0.55,
    "EXT_SOURCE_2": 0.65,
    "EXT_SOURCE_3": 0.60,
    "HAS_BUREAU_HISTORY": 0,
    "HAS_PREVIOUS_HISTORY": 0,
    "HAS_INSTALLMENTS_HISTORY": 0,
    "HAS_CREDIT_CARD_HISTORY": 0,
    "DAYS_EMPLOYED_ANOM": 0,
    "CREDIT_INCOME_PERCENT": 2.5,
    "ANNUITY_INCOME_PERCENT": 0.13888889,
    "CREDIT_TERM": 18.0,
    "DAYS_EMPLOYED_PERCENT": 0.15
}


class PredictionRequest(BaseModel):
    """Données transmises à l'API pour une prédiction."""

    data: Dict[
        str,
        Optional[Union[StrictInt, StrictFloat, StrictStr]]
    ]

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {"data": EXAMPLE_CLIENT}
            ]
        }
    )


class PredictionResponse(BaseModel):
    """Résultat de la prédiction retourné par l'API."""

    model_version: str

    probability_default: float = Field(
        ge=0,
        le=1,
        description="Score de risque de défaut"
    )

    decision_risk: int = Field(
        ge=0,
        le=1,
        description="Classe de risque prédite"
    )

    threshold: float = Field(
        ge=0,
        le=1,
        description="Seuil de décision métier"
    )

    inference_time_ms: float = Field(
        ge=0,
        description="Temps d'inférence en millisecondes"
    )