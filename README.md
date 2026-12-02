# DeployScoringModel — MLOps

Projet 6 — Formation Ingénieur en intelligence artificielle — OpenClassrooms  
Initiez-vous au MLOps — Partie 2/2

## 1. Présentation du projet

Ce projet a pour objectif de mettre en production un modèle de scoring bancaire permettant d'évaluer le risque de défaut de remboursement d'un client.

Dans la première partie du projet, j'ai préparé les données, comparé plusieurs approches de modélisation, optimisé le seuil de décision selon un coût métier et enregistré le modèle retenu dans MLflow.

Dans cette seconde partie, je mets en place une architecture MLOps permettant d'automatiser les tests, le déploiement, la surveillance et l'optimisation du modèle.

## 2. Objectifs

- Développer une API REST de prédiction avec FastAPI.
- Garantir le bon fonctionnement du modèle grâce aux tests automatisés.
- Conteneuriser l'application avec Docker.
- Automatiser les tests et le déploiement avec GitHub Actions.
- Mettre en place une surveillance des prédictions et de la dérive des données.
- Mesurer et optimiser les performances du modèle en production.

## 3. Modèle de scoring

J'ai retenu un modèle LightGBM sans imputation préalable des variables numériques, capable de gérer nativement les valeurs manquantes.

| Caractéristique | Valeur |
|---|---|
| Algorithme | LightGBM |
| Version du modèle | V3 |
| Registre | MLflow |
| Nom du modèle | DeployScoringModel_CreditRisk |
| Nombre de variables | 70 |
| Seuil métier | 0.5333598706234705 |
| ROC-AUC sur le jeu d'évaluation | 0.7775 |
| Recall | 0.6659 |
| PR-AUC | 0.2708 |
| Coût métier moyen | 0.4991 |

Le coût métier attribue une pénalité dix fois plus importante aux faux négatifs qu'aux faux positifs.

Le seuil de décision a été déterminé à partir des prédictions out-of-fold afin de minimiser ce coût.

Le score retourné par le modèle n'est pas une probabilité de défaut calibrée. La classe prédite constitue une indication du niveau de risque et non une décision automatique d'octroi ou de refus de crédit.

## 4. Technologies utilisées

| Technologie | Utilisation |
|---|---|
| Python 3.12 | Développement |
| Pandas et NumPy | Traitement des données |
| Scikit-learn | Prétraitement et évaluation |
| LightGBM | Modèle de classification |
| MLflow | Gestion et chargement du modèle |
| FastAPI | API REST |
| Pydantic | Validation des données |
| Uvicorn | Serveur applicatif |
| Pytest | Tests automatisés |
| Docker | Conteneurisation |
| Git et GitHub | Gestion des versions |
| GitHub Actions | Pipeline CI/CD prévu |
| Streamlit | Interface et visualisation du monitoring prévues |
| VPS OVHcloud | Environnement de déploiement prévu |

## 5. Architecture du projet

```text
DeployScoringModel2/
├── .github/
│   └── workflows/         # Pipeline CI/CD
├── api/
│   ├── __init__.py
│   ├── main.py            # Endpoints FastAPI
│   ├── model.py           # Chargement et prédiction
│   └── schemas.py         # Validation des requêtes
├── models/
│   └── credit_risk_v3/    # Modèle MLflow exporté
├── notebooks/            # Travaux de la première partie
├── scripts/              # Gestion et validation du modèle
├── tests/
│   ├── conftest.py
│   ├── test_model.py
│   ├── test_api.py
│   └── test_integration.py
├── monitoring/           # Surveillance du modèle
├── data/                 # Données locales non versionnées
├── .dockerignore
├── .gitignore
├── Dockerfile
├── requirements.txt
└── README.md
```

Les répertoires vides et les données locales ne sont pas nécessairement présents après le clonage du dépôt.

## 6. Installation locale

### Prérequis

- Python 3.12
- Git

### Création de l'environnement virtuel

Sous Windows, depuis la racine du projet :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Installation des dépendances

```powershell
python -m pip install -r requirements.txt
python -m pip check
```

Les versions des principales dépendances sont fixées afin de faciliter la reproductibilité de l'environnement.

## 7. Démarrage de l'API

```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```

L'API est accessible à l'adresse :

http://127.0.0.1:8000

La documentation interactive Swagger est disponible à l'adresse :

http://127.0.0.1:8000/docs

Le modèle MLflow V3 est chargé une seule fois au démarrage de l'application. Aucun serveur MLflow externe n'est nécessaire pour utiliser l'API.

## 8. Endpoints disponibles

| Méthode | Endpoint | Description |
|---|---|---|
| GET | / | Présentation de l'API |
| GET | /health | Vérification de la disponibilité du modèle |
| GET | /model/info | Informations et signature du modèle |
| POST | /predict | Calcul du score de risque |

Un profil client fictif est disponible directement dans Swagger pour tester la prédiction.

La réponse contient les informations suivantes :

- `model_version` : version du modèle utilisé.
- `probability_default` : score de risque de défaut.
- `decision_risk` : classe de risque prédite.
- `threshold` : seuil de décision métier.
- `inference_time_ms` : temps d'inférence en millisecondes.

L'API contrôle les variables obligatoires, les types de données et les variables inconnues. Les valeurs facultatives manquantes sont acceptées.

## 9. Tests automatisés

J'ai mis en place 28 tests automatisés avec Pytest.

| Catégorie | Nombre de tests |
|---|---:|
| Chargement du modèle et préparation des données | 10 |
| Tests unitaires de l'API | 10 |
| Tests d'intégration | 8 |
| Total | 28 |

Les tests unitaires de l'API utilisent un modèle simulé afin de vérifier son comportement indépendamment du modèle MLflow.

Les tests d'intégration utilisent le véritable modèle V3 et vérifient notamment la cohérence entre les prédictions locales et les prédictions retournées par l'API.

### Exécution des tests

```powershell
python -m pytest tests/ -v
```

Les 28 tests ont été validés dans l'environnement de développement local.

## 10. Conteneurisation Docker

J'ai préparé un Dockerfile permettant de construire une image autonome contenant l'API, le modèle et ses dépendances.

L'image repose sur Python 3.12 Slim et utilise un utilisateur non-root.

### Construction de l'image

```bash
docker build -t deployscoringmodel:local .
```

### Démarrage du conteneur

```bash
docker run -d \
  --name deployscoringmodel \
  -p 127.0.0.1:8000:8000 \
  deployscoringmodel:local
```

Un contrôle de disponibilité est intégré au Dockerfile.

La construction et la validation de l'image sous Linux seront réalisées lors de la mise en place du pipeline CI/CD.

## 11. Intégration et déploiement continus

Le pipeline GitHub Actions sera organisé en trois étapes distinctes :

1. **Test** : installation des dépendances et exécution des tests automatisés.
2. **Build** : construction, vérification et publication de l'image Docker si les tests réussissent.
3. **Deploy** : déploiement de l'image sur le VPS OVHcloud.

L'image sera stockée dans GitHub Container Registry.

L'accès public à l'application sera assuré par Nginx en HTTPS. Les informations de connexion nécessaires au déploiement seront stockées dans les secrets GitHub Actions.

Cette partie est en cours de réalisation.

## 12. Monitoring et optimisation

Les prochaines étapes du projet porteront sur :

- La journalisation des appels à l'API.
- Le stockage sécurisé des données de prédiction.
- La surveillance des temps de réponse et des erreurs.
- La détection de la dérive des données.
- La visualisation des indicateurs avec Streamlit.
- L'analyse de la consommation CPU et mémoire.
- L'optimisation des performances d'inférence.
- La vérification de l'absence de régression des prédictions.

## 13. Notebooks et scripts historiques

Les notebooks de la première partie sont conservés afin de documenter la préparation des données, les expérimentations, la sélection du modèle et sa validation.

| Notebook | Description |
|---|---|
| 01_preparation_donnees | Préparation et enrichissement des données |
| 02_comparaison_imputation_mediane_knn_iterative | Comparaison des méthodes d'imputation |
| 03_modelisation_scoring_cv_mlflow_final_v3 | Entraînement et sélection du modèle |
| 04_validation_serving_mlflow_v3 | Validation du serving MLflow |

Les scripts permettent d'exporter le modèle, de préparer sa publication et de vérifier la conformité du modèle exporté.

La réexécution des travaux historiques nécessite les données d'origine, les dépendances propres aux notebooks et, pour certaines opérations, le registre MLflow de la première partie.

Ces éléments ne sont pas nécessaires pour démarrer l'API ou exécuter les tests automatisés.

## 14. Sécurité et confidentialité

Les données brutes, les données préparées, les données de production, les environnements virtuels et les fichiers de configuration sensibles sont exclus du dépôt Git.

Les exemples utilisés dans Swagger et les tests automatisés reposent sur des profils fictifs.

Les exemples de données initialement enregistrés dans les artefacts MLflow ont été supprimés sans modifier le modèle sérialisé.

Le projet constitue une démonstration pédagogique d'une architecture MLOps et n'est pas destiné à prendre de véritables décisions bancaires.

## 15. État d'avancement

- [x] Préparation et sélection du modèle
- [x] Exportation du modèle MLflow V3
- [x] Développement de l'API FastAPI
- [x] Documentation Swagger
- [x] Tests unitaires et d'intégration
- [x] Création du Dockerfile
- [ ] Validation de l'image Docker
- [ ] Pipeline CI/CD
- [ ] Déploiement sur le VPS
- [ ] Monitoring et détection de dérive
- [ ] Optimisation des performances

---

Projet réalisé dans le cadre de la formation Ingénieur en intelligence artificielle d'OpenClassrooms.