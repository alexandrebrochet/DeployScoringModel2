# tests/test_model.py

import pandas as pd
import pytest


def test_model_loaded(scoring_model):
    """Je vérifie que le modèle MLflow est chargé."""

    assert scoring_model.model is not None


def test_model_features(scoring_model):
    """Je vérifie que le modèle attend 70 variables."""

    assert len(scoring_model.features) == 70


def test_prepare_input(scoring_model, client_data):
    """Je vérifie la préparation des données."""

    df = scoring_model.prepare_input(client_data)

    assert isinstance(df, pd.DataFrame)
    assert df.shape == (1, 70)
    assert list(df.columns) == scoring_model.features


def test_missing_required_feature(scoring_model, client_data):
    """Je vérifie le rejet d'une variable obligatoire absente."""

    del client_data["NAME_CONTRACT_TYPE"]

    with pytest.raises(ValueError, match="NAME_CONTRACT_TYPE"):
        scoring_model.prepare_input(client_data)


def test_invalid_feature_type(scoring_model, client_data):
    """Je vérifie le rejet d'un type incorrect."""

    client_data["CNT_CHILDREN"] = "abc"

    with pytest.raises(ValueError, match="CNT_CHILDREN"):
        scoring_model.prepare_input(client_data)


def test_unknown_feature(scoring_model, client_data):
    """Je vérifie le rejet d'une variable inconnue."""

    client_data["TEST_INCONNU"] = 10

    with pytest.raises(ValueError, match="Variables inconnues"):
        scoring_model.prepare_input(client_data)


def test_missing_optional_feature(scoring_model, client_data):
    """Je vérifie la conservation des valeurs manquantes."""

    client_data.pop("EXT_SOURCE_1", None)

    df = scoring_model.prepare_input(client_data)

    assert pd.isna(df["EXT_SOURCE_1"].iloc[0])


def test_integer_feature(scoring_model, client_data):
    """Je vérifie le type des variables entières."""

    df = scoring_model.prepare_input(client_data)

    assert str(df["CNT_CHILDREN"].dtype) == "int64"
    assert str(df["HAS_BUREAU_HISTORY"].dtype) == "int32"


def test_invalid_infinite_value(scoring_model, client_data):
    """Je vérifie le rejet des valeurs infinies."""

    client_data["AMT_INCOME_TOTAL"] = float("inf")

    with pytest.raises(ValueError, match="AMT_INCOME_TOTAL"):
        scoring_model.prepare_input(client_data)


def test_empty_input(scoring_model):
    """Je vérifie le rejet de données vides."""

    with pytest.raises(ValueError):
        scoring_model.prepare_input({})