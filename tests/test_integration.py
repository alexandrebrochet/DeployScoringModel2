# tests/test_integration.py

import pytest
import numpy as np

from fastapi.testclient import TestClient

from api.main import app
from api.model import MODEL_THRESHOLD


@pytest.fixture(scope="module")
def integration_client():
    """Je démarre FastAPI avec le véritable modèle MLflow."""

    with TestClient(app) as client:
        yield client


def test_real_model_health(integration_client):
    """Je vérifie la disponibilité du véritable modèle."""

    response = integration_client.get("/health")

    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_real_model_info(integration_client):
    """Je vérifie les caractéristiques du modèle déployé."""

    response = integration_client.get("/model/info")

    assert response.status_code == 200

    result = response.json()

    assert result["model_version"] == "3"
    assert result["number_of_features"] == 70
    assert result["threshold"] == MODEL_THRESHOLD


def test_real_prediction(integration_client, client_data):
    """Je vérifie une prédiction complète avec MLflow."""

    response = integration_client.post(
        "/predict",
        json={"data": client_data}
    )

    assert response.status_code == 200

    result = response.json()

    assert result["model_version"] == "3"
    assert np.isfinite(result["probability_default"])
    assert 0 <= result["probability_default"] <= 1
    assert result["decision_risk"] in (0, 1)
    assert result["threshold"] == MODEL_THRESHOLD
    assert result["inference_time_ms"] >= 0


def test_decision_threshold(integration_client, client_data):
    """Je vérifie le respect du seuil métier."""

    response = integration_client.post(
        "/predict",
        json={"data": client_data}
    )

    assert response.status_code == 200

    result = response.json()

    expected_decision = int(
        result["probability_default"] >= MODEL_THRESHOLD
    )

    assert result["decision_risk"] == expected_decision


def test_prediction_consistency(integration_client, client_data):
    """Je vérifie la stabilité des prédictions."""

    response1 = integration_client.post(
        "/predict",
        json={"data": client_data}
    )

    response2 = integration_client.post(
        "/predict",
        json={"data": client_data}
    )

    assert response1.status_code == 200
    assert response2.status_code == 200

    result1 = response1.json()
    result2 = response2.json()

    assert result1["probability_default"] == pytest.approx(
        result2["probability_default"], abs=1e-10, rel=0
    )

    assert result1["decision_risk"] == result2["decision_risk"]


def test_api_vs_local_model(
    integration_client, scoring_model, client_data
):
    """Je compare la prédiction API à celle du modèle local."""

    input_data = scoring_model.prepare_input(client_data)

    local_result = scoring_model.model.predict(input_data)

    response = integration_client.post(
        "/predict",
        json={"data": client_data}
    )

    assert response.status_code == 200

    api_result = response.json()

    assert api_result["probability_default"] == pytest.approx(
        float(local_result["probability_default"].iloc[0]),
        abs=1e-10,
        rel=0
    )

    assert api_result["decision_risk"] == int(
        local_result["decision_risk"].iloc[0]
    )


def test_real_prediction_missing_optional(
    integration_client, client_data
):
    """Je vérifie la gestion des valeurs facultatives manquantes."""

    client_data.pop("EXT_SOURCE_1", None)
    client_data.pop("EXT_SOURCE_3", None)
    client_data.pop("OCCUPATION_TYPE", None)

    response = integration_client.post(
        "/predict",
        json={"data": client_data}
    )

    assert response.status_code == 200

    result = response.json()

    assert 0 <= result["probability_default"] <= 1


def test_real_prediction_missing_required(
    integration_client, client_data
):
    """Je vérifie le rejet des données obligatoires manquantes."""

    del client_data["AMT_INCOME_TOTAL"]

    response = integration_client.post(
        "/predict",
        json={"data": client_data}
    )

    assert response.status_code == 422
    assert "AMT_INCOME_TOTAL" in response.json()["detail"]


@pytest.mark.parametrize("feature, value", [
    ('DAYS_BIRTH', 1825),
    ('AMT_INCOME_TOTAL', 0),
    ('AMT_CREDIT', -1),
    ('EXT_SOURCE_2', 1.1),
])
def test_real_prediction_invalid_business_value(integration_client, client_data, feature, value):
    """Je vérifie que l'API rejette les valeurs incohérentes avec HTTP 422."""
    client_data[feature] = value
    response = integration_client.post("/predict", json={"data": client_data})
    assert response.status_code == 422
    assert feature in response.json()["detail"]
