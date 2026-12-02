# tests/test_api.py

from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.model import MODEL_THRESHOLD


@pytest.fixture
def mock_model():
    """Je simule le comportement du modèle MLflow."""

    model = Mock()

    model.get_info.return_value = {
        "model_name": "DeployScoringModel_CreditRisk",
        "model_version": "3",
        "model_type": "LightGBM",
        "number_of_features": 70,
        "threshold": MODEL_THRESHOLD
    }

    model.predict.return_value = {
        "model_version": "3",
        "probability_default": 0.65,
        "decision_risk": 1,
        "threshold": MODEL_THRESHOLD,
        "inference_time_ms": 10.0
    }

    return model


@pytest.fixture
def api_client(mock_model):
    """Je démarre une API utilisant le modèle simulé."""

    with patch("api.main.ScoringModel", return_value=mock_model):

        with TestClient(app) as client:

            yield client


def test_home(api_client):
    """Je vérifie que la page d'accueil répond."""

    response = api_client.get("/")

    assert response.status_code == 200
    assert "message" in response.json()


def test_health(api_client):
    """Je vérifie la disponibilité de l'API."""

    response = api_client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is True


def test_model_info(api_client):
    """Je vérifie les informations du modèle."""

    response = api_client.get("/model/info")

    assert response.status_code == 200
    assert response.json()["model_version"] == "3"
    assert response.json()["number_of_features"] == 70


def test_predict(api_client, mock_model, client_data):
    """Je vérifie le format de la réponse de prédiction."""

    response = api_client.post(
        "/predict",
        json={"data": client_data}
    )

    assert response.status_code == 200

    result = response.json()

    assert result["model_version"] == "3"
    assert result["probability_default"] == 0.65
    assert result["decision_risk"] == 1
    assert result["threshold"] == MODEL_THRESHOLD
    assert result["inference_time_ms"] >= 0

    # Je vérifie que les données ne sont préparées qu'une fois
    mock_model.prepare_input.assert_called_once_with(client_data)

    # Je vérifie que la prédiction est bien appelée
    mock_model.predict.assert_called_once_with(
        mock_model.prepare_input.return_value
    )


def test_invalid_request(api_client):
    """Je vérifie le rejet d'une requête mal structurée."""

    response = api_client.post("/predict", json={})

    assert response.status_code == 422


def test_invalid_input(api_client, mock_model, client_data):
    """Je vérifie la gestion des erreurs de validation."""

    mock_model.prepare_input.side_effect = ValueError(
        "Variable obligatoire manquante"
    )

    response = api_client.post(
        "/predict",
        json={"data": client_data}
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "Variable obligatoire manquante"

    mock_model.predict.assert_not_called()


def test_prediction_error(api_client, mock_model, client_data):
    """Je vérifie la gestion des erreurs internes."""

    mock_model.predict.side_effect = RuntimeError(
        "Erreur simulée du modèle"
    )

    response = api_client.post(
        "/predict",
        json={"data": client_data}
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Erreur interne lors de la prédiction"
    )


def test_model_unavailable(api_client, client_data):
    """Je vérifie le comportement si le modèle est indisponible."""

    app.state.scoring_model = None

    response = api_client.post(
        "/predict",
        json={"data": client_data}
    )

    assert response.status_code == 503


def test_swagger(api_client):
    """Je vérifie que la documentation Swagger est accessible."""

    response = api_client.get("/docs")

    assert response.status_code == 200


def test_openapi(api_client):
    """Je vérifie la présence de la documentation OpenAPI."""

    response = api_client.get("/openapi.json")

    assert response.status_code == 200
    assert "/predict" in response.json()["paths"]