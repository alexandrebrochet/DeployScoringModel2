# api/main.py

import logging
from datetime import datetime, timezone
from time import perf_counter
from uuid import uuid4

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from api.model import ScoringModel
from api.logger import create_prediction_logger, write_prediction_log
from api.schemas import PredictionRequest, PredictionResponse


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge le modèle au démarrage de l'API."""

    app.state.scoring_model = ScoringModel()

    app.state.prediction_logger = create_prediction_logger()

    try:
        yield
    finally:
        app.state.scoring_model = None
        for handler in app.state.prediction_logger.handlers:
            handler.close()


app = FastAPI(
    title="DeployScoringModel API",
    description="API de scoring bancaire - Projet OpenClassrooms MLOps",
    version="1.0.0",
    lifespan=lifespan
)


@app.middleware("http")
async def log_prediction(request: Request, call_next):
    """Je mesure les appels de scoring, y compris les requêtes rejetées."""
    if request.method != "POST" or request.url.path.rstrip("/").split("/")[-1] != "predict":
        return await call_next(request)

    start = perf_counter()
    timestamp = datetime.now(timezone.utc).isoformat()
    request_id = str(uuid4())
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        outputs = getattr(request.state, "prediction_outputs", None) if status_code == 200 else None
        event = {
            "timestamp": timestamp,
            "request_id": request_id,
            "endpoint": "/predict",
            "inputs": getattr(request.state, "prediction_inputs", None),
            "outputs": outputs,
            "model_version": outputs.get("model_version") if outputs else None,
            "inference_time_ms": outputs.get("inference_time_ms") if outputs else None,
            "response_time_ms": round((perf_counter() - start) * 1000, 4),
            "status_code": status_code,
            "error": {
                422: "Données d'entrée invalides",
                503: "Modèle indisponible",
                500: "Erreur interne"
            }.get(status_code, "Erreur HTTP" if status_code >= 400 else None)
        }
        try:
            write_prediction_log(request.app.state.prediction_logger, event)
        except Exception:
            logger.exception("Impossible de journaliser la prédiction")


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
        # Je conserve uniquement les entrées validées du modèle.
        request.state.prediction_inputs = payload.data

    except (ValueError, TypeError, OverflowError) as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        ) from error

    try:
        # Je réalise la prédiction avec MLflow
        result = model.predict(input_data)
        request.state.prediction_outputs = result
        return result

    except Exception as error:

        logger.exception("Erreur lors de la prédiction")

        raise HTTPException(
            status_code=500,
            detail="Erreur interne lors de la prédiction"
        ) from error
