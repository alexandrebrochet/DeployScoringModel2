# J'utilise une image Python légère
FROM python:3.12-slim

# Je configure l'environnement Python
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# J'installe la bibliothèque système nécessaire à LightGBM
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Je définis le répertoire de travail
WORKDIR /app

# J'installe les dépendances Python
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

# Je copie l'API et le modèle MLflow
COPY api/ ./api/
COPY models/credit_risk_v3/ ./models/credit_risk_v3/

# Je crée un utilisateur non-root pour sécuriser le conteneur
RUN groupadd --system appuser \
    && useradd --system --gid appuser appuser

USER appuser

# J'expose le port de l'API
EXPOSE 8000

# Je vérifie automatiquement la disponibilité de l'API
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

# Je démarre l'API FastAPI
CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]