"""Journalisation structurée des appels de scoring."""

import json
import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path


def create_prediction_logger():
    """Je conserve les logs dans un fichier JSONL avec rotation."""
    default_path = Path(__file__).resolve().parents[1] / "data/production/predictions.jsonl"
    path = Path(os.environ.get("PREDICTION_LOG_PATH", str(default_path)))
    path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.Logger("scoring.predictions", level=logging.INFO)
    handler = RotatingFileHandler(
        path, maxBytes=10 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    return logger


def write_prediction_log(logger, event):
    """Je n'enregistre qu'un objet JSON par ligne."""
    logger.info(json.dumps(event, ensure_ascii=False, allow_nan=False))
