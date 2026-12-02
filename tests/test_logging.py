import json
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from api.main import app
from api.schemas import EXAMPLE_CLIENT


def test_prediction_logging(tmp_path, monkeypatch):
    """Je vérifie la journalisation des succès et des erreurs de scoring."""
    path = tmp_path / "predictions.jsonl"
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(path))
    model = Mock()
    model.predict.return_value = {
        "model_version": "3", "probability_default": 0.3,
        "decision_risk": 0, "threshold": 0.5333598706234705,
        "inference_time_ms": 12.0
    }
    with patch("api.main.ScoringModel", return_value=model):
        with TestClient(app) as client:
            assert client.post("/predict", json={"data": EXAMPLE_CLIENT}).status_code == 200
            assert client.post("/predict", json={}).status_code == 422
            model.prepare_input.side_effect = ValueError("Données invalides")
            assert client.post("/predict", json={"data": EXAMPLE_CLIENT}).status_code == 422
            model.prepare_input.side_effect = None
            model.predict.side_effect = RuntimeError("Erreur simulée")
            assert client.post("/predict", json={"data": EXAMPLE_CLIENT}).status_code == 500
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [event["status_code"] for event in events] == [200, 422, 422, 500]
    assert events[0]["inputs"] == EXAMPLE_CLIENT
    assert events[0]["outputs"] == model.predict.return_value
    assert events[0]["inference_time_ms"] == 12.0
    assert len({event["request_id"] for event in events}) == 4
    assert all(event["response_time_ms"] >= 0 for event in events)
    assert all(event["error"] for event in events[1:])
    assert all(event["outputs"] is None for event in events[1:])
