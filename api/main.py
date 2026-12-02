# api/main.py

import logging

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from api.model import ScoringModel
from api.schemas import PredictionRequest, PredictionResponse


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge le modèle au démarrage de l'API."""

    app.state.scoring_model = ScoringModel()

    yield

    app.state.scoring_model = None


app = FastAPI(
    title="DeployScoringModel API",
    description="API de scoring bancaire - Projet OpenClassrooms MLOps",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/", tags=["Général"])
def home():
    """Présente l'API."""

    return {
        "message": "Bienvenue sur DeployScoringModel API",
        "documentation": "/docs"
    }


@app.get("/health", tags=["Général"])
def health(request: Request):
    """Vérifie que le modèle est disponible."""

    if request.app.state.scoring_model is None:
        raise HTTPException(
            status_code=503,
            detail="Modèle indisponible"
        )

    return {
        "status": "ok",
        "model_loaded": True
    }


@app.get("/model/info", tags=["Modèle"])
def model_info(request: Request):
    """Retourne les informations du modèle MLflow."""

    return request.app.state.scoring_model.get_info()


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Prédiction"],
    responses={
        422: {"description": "Données d'entrée invalides"},
        500: {"description": "Erreur interne de prédiction"},
        503: {"description": "Modèle indisponible"}
    }
)
def predict(payload: PredictionRequest, request: Request):
    """Calcule le score de risque bancaire."""

    model = request.app.state.scoring_model

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Modèle indisponible"
        )

    try:
        # Je valide et prépare les données une seule fois
        input_data = model.prepare_input(payload.data)

    except (ValueError, TypeError, OverflowError) as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        ) from error

    try:
        # Je réalise la prédiction avec MLflow
        return model.predict(input_data)

    except Exception as error:

        logger.exception("Erreur lors de la prédiction")

        raise HTTPException(
            status_code=500,
            detail="Erreur interne lors de la prédiction"
        ) from error