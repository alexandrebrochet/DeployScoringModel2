# tests/conftest.py

import pytest

from api.model import ScoringModel
from api.schemas import EXAMPLE_CLIENT


@pytest.fixture(scope="session")
def scoring_model():
    """Je charge le modèle une seule fois pour les tests."""

    return ScoringModel()


@pytest.fixture
def client_data():
    """Je retourne une copie du profil client fictif."""

    return EXAMPLE_CLIENT.copy()