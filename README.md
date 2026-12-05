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
| GitHub Actions | Pipeline CI/CD automatisé |
| GitHub Container Registry (GHCR) | Publication des images Docker |
| Nginx et Plesk | Reverse proxy HTTPS et gestion du domaine |
| Streamlit et Plotly | Tableau de bord local du monitoring |
| Evidently | Détection de la dérive des données |
| VPS OVHcloud | Environnement de déploiement réel |

## 5. Architecture du projet

```text
DeployScoringModel2/
├── .github/
│   └── workflows/
│       └── ci-cd.yml      # Pipeline CI/CD
├── api/
│   ├── __init__.py
│   ├── main.py            # Endpoints FastAPI
│   ├── model.py           # Chargement, validation métier et prédiction
│   ├── schemas.py         # Validation des requêtes
│   └── logger.py          # Journalisation des appels
├── models/
│   └── credit_risk_v3/    # Modèle MLflow exporté
├── notebooks/            # Modélisation, validation, monitoring et optimisation
├── scripts/              # Gestion du modèle, benchmarks et profiling
├── tests/
│   ├── conftest.py
│   ├── test_model.py
│   ├── test_api.py
│   ├── test_integration.py
│   └── test_logging.py
├── monitoring/
│   └── dashboard.py      # Scoring Monitor
├── .streamlit/
│   └── config.toml       # Thème du dashboard
├── data/                 # Données locales non versionnées
├── .dockerignore
├── .gitignore
├── Dockerfile
├── requirements.txt
├── requirements-monitoring.txt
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

### Validation métier

J'ai ajouté des contrôles sur les valeurs incohérentes avant la prédiction.

| Variable | Règle |
|---|---|
| `DAYS_BIRTH` | De -36525 à -6575 jours (environ 18 à 100 ans) |
| `AMT_INCOME_TOTAL`, `AMT_CREDIT`, `AMT_ANNUITY`, `AMT_GOODS_PRICE` | Strictement positives |
| `CNT_CHILDREN` | Positif ou nul |
| `CNT_FAM_MEMBERS` | Supérieur ou égal à 1 |
| `EXT_SOURCE_1`, `EXT_SOURCE_2`, `EXT_SOURCE_3` | Entre 0 et 1 inclus |

Ces règles sont des hypothèses métier retenues pour la démonstration pédagogique, et non des critères bancaires validés sur l'ensemble des données d'entraînement.

### Gestion des erreurs

| Code HTTP | Signification |
|---|---|
| 200 | Requête réussie |
| 422 | Données d'entrée invalides |
| 500 | Erreur interne de prédiction |
| 503 | Modèle indisponible |

## 9. Tests automatisés

J'ai mis en place 52 tests automatisés avec Pytest.

| Catégorie | Nombre de tests |
|---|---:|
| Chargement du modèle, préparation et validation des données | 29 |
| Tests unitaires de l'API | 10 |
| Tests d'intégration | 12 |
| Journalisation | 1 |
| Total | 52 |

Les tests unitaires de l'API utilisent un modèle simulé afin de vérifier son comportement indépendamment du modèle MLflow.

Les tests d'intégration utilisent le véritable modèle V3 et vérifient notamment la cohérence entre les prédictions locales et les prédictions retournées par l'API.

### Exécution des tests

```powershell
python -m pytest tests/ -v
```

Le rapport Pytest du 2 décembre 2026 confirme 51 tests réussis. Après ajout du test de journalisation et lors de l’expérimentation S1, les 52 tests ont réussi localement. Les tests couvrent notamment les champs obligatoires manquants, les types incorrects, les valeurs hors limites, les bornes autorisées et le retour HTTP 422.

GitHub Actions conserve le rapport XML sous forme d'artefact `pytest-results`.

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

La construction et la validation de l'image sous Linux sont réalisées dans GitHub Actions. Une prédiction avec un profil fictif est également testée dans le conteneur avant sa publication.

## 11. Intégration et déploiement continus

J'ai mis en place un pipeline GitHub Actions dans `.github/workflows/ci-cd.yml`, organisé en trois jobs distincts :

1. **Test** : installation des dépendances, exécution de Pytest et publication du rapport de tests.
2. **Build** : construction de l'image Docker, contrôle de disponibilité, test de prédiction et publication dans GHCR si les tests réussissent.
3. **Deploy** : connexion SSH au VPS, récupération de l'image correspondant au commit, démarrage avec Docker Compose et contrôle de disponibilité en HTTPS.

```text
Push sur main -> Test -> Build -> GHCR -> Deploy -> VPS OVHcloud
```

Les images sont publiées dans `ghcr.io/alexandrebrochet/deployscoringmodel2` avec le SHA Git du commit et le tag `latest`. Le déploiement utilise le SHA pour identifier précisément la version à installer. Les pull requests déclenchent les tests, sans déploiement.

### Configuration du déploiement

J'utilise un utilisateur SSH dédié. La clé privée est enregistrée dans le secret GitHub `VPS_SSH_KEY`. Les paramètres `VPS_HOST`, `VPS_USER` et `VPS_KNOWN_HOSTS` sont enregistrés dans les variables GitHub Actions. La clé publique du serveur permet de vérifier son identité lors de la connexion SSH.

Sur le VPS, les fichiers `compose.yaml`, `deploy.sh` et `.env` sont regroupés dans le répertoire `docker/` du domaine Plesk. Le script est exécuté via une autorisation sudo dédiée.

### Environnement cible

| Caractéristique | Configuration |
|---|---|
| Hébergement | VPS OVHcloud, Debian 13 |
| Ressources du serveur | 2 vCPU, environ 3,7 Gio de RAM |
| Limites du conteneur API | 1 CPU, 1 Gio de RAM |
| Serveur applicatif | Uvicorn, un worker |
| Port interne | 127.0.0.1:8000 |
| Accès externe | Nginx, HTTPS, préfixe `/api/` |

Le contrôle initial au repos a relevé environ 222 Mio de mémoire utilisée par le conteneur. Ce relevé ne constitue pas un test de charge.

L'API est accessible sur le domaine de démonstration avec les chemins `/api/docs`, `/api/health`, `/api/model/info` et `/api/predict`. L'adresse du serveur est conservée dans la configuration GitHub plutôt que répétée dans ce document public.

### Validation du pipeline

Les trois jobs Test, Build et Deploy ont été exécutés avec succès pour le commit `d4d3757`. Le rapport de tests ultérieur confirme également la réussite des 51 tests après l'ajout des validations métier. Le pipeline a ensuite été validé après l’ajout de la journalisation. La campagne de 501 appels HTTPS confirme le fonctionnement de l’API déployée et de la collecte des logs.

## 12. Monitoring et détection des anomalies

### 12.1. Collecte et stockage

J'ai ajouté une journalisation automatique des appels à `/predict` au format JSONL. Chaque enregistrement contient l'horodatage, l'identifiant de requête, les entrées et sorties disponibles, la version du modèle, les temps d'inférence et de réponse, le code HTTP et l'erreur éventuelle.

Le fichier `data/production/predictions.jsonl` est conservé sur le VPS grâce à un volume Docker persistant. Je le télécharge via Plesk dans `data/production/predictions_vps.jsonl` pour réaliser les analyses localement. Les logs des tests locaux sont distincts de cette copie du VPS.

### 12.2. Détection des anomalies opérationnelles

J'ai retenu trois seuils indicatifs pour le prototype :

| Indicateur | Seuil d'alerte |
|---|---:|
| Taux d'erreur serveur HTTP 5xx | 5 % |
| Temps d'inférence P95 | 200 ms |
| Temps de réponse P95 | 500 ms |

Le P95 correspond au 95e percentile des durées des appels réussis. Les erreurs client 4xx sont suivies séparément. Une alerte est déclenchée lorsque la valeur dépasse le seuil retenu.

J'ai testé la détection sur deux scénarios simulés dans le notebook :

| Indicateur | Scénario normal | Scénario dégradé |
|---|---:|---:|
| Erreurs serveur | 0 % | 15 % |
| Inférence P95 | 56,84 ms | 350 ms |
| Réponse P95 | 89,71 ms | 800 ms |
| Résultat | Aucune alerte | Trois alertes |

### 12.3. Analyse du data drift

J'utilise Evidently pour comparer les distributions des données collectées à celles du jeu d'entraînement (246 008 observations, séparation stratifiée 80/20, graine 42). Je retiens cinq variables pour cette étude : `AMT_INCOME_TOTAL`, `AMT_CREDIT`, `EXT_SOURCE_2`, `EXT_SOURCE_3` et `CREDIT_INCOME_PERCENT`.

Les rapports utilisent la distance de Wasserstein normalisée, avec un seuil individuel de 0,1 pour les expérimentations réalisées. Le seuil de dérive globale est de 50 % des variables évaluées.

| Scénario | Variables en dérive | Proportion | Dérive globale |
|---|---:|---:|---|
| Population normale simulée (500 profils) | 1/5 | 20 % | Non |
| Population avec dérive simulée (500 profils) | 5/5 | 100 % | Oui |
| Profils synthétiques envoyés au VPS (501 prédictions) | 5/5 | 100 % | Oui |

Dans le scénario normal, le ratio crédit/revenu présente une dérive malgré l'absence de dérive globale. L'échantillonnage indépendant des variables peut modifier leurs dépendances et expliquer ce résultat.

Les profils envoyés au VPS sont générés artificiellement. Leurs distributions diffèrent de celles du jeu d'entraînement. La dérive détectée valide le fonctionnement du dispositif, mais ne démontre pas une évolution réelle des demandeurs de crédit ni une baisse de performance du modèle.

### 12.4. Validation sur le VPS

Le 4 décembre 2026, j'ai analysé 501 appels réels à l'API déployée, réalisés avec des profils synthétiques.

| Indicateur | Résultat |
|---|---:|
| Nombre d'appels | 501 |
| Taux de réussite | 100 % |
| Erreurs client et serveur | 0 |
| Inférence P95 | 24,85 ms |
| Réponse API P95 | 51,02 ms |

Les trois indicateurs opérationnels restent sous leurs seuils. Quelques pics ponctuels sont visibles, sans dépassement des seuils P95. Les durées journalisées correspondent aux mesures côté API, et non à la latence réseau complète du client. Cette campagne séquentielle ne constitue pas un test de charge.

### 12.5. Tableau de bord Scoring Monitor

J'ai développé un tableau de bord local avec Streamlit et Plotly, organisé en trois pages : vue d'ensemble des performances et alertes, distribution des prédictions V3, et analyse du data drift avec Evidently.

Pour le démarrer depuis la racine du projet, dans l'environnement virtuel :

```powershell
python -m pip install -r requirements-monitoring.txt
python -m streamlit run monitoring/dashboard.py
```

Le dashboard utilise les fichiers locaux suivants :

- `data/production/predictions_vps.jsonl` : copie des logs du VPS.
- `data/reference/application_train_light.parquet` : données préparées de la première partie, utilisées pour reconstruire le jeu de référence.
- `results/monitoring/drift_normal.html` et `drift_simule.html` : rapports générés par le notebook `05_monitoring_data_drift.ipynb`.

Ces données et rapports générés ne sont pas fournis dans Git. Ils doivent être récupérés ou régénérés localement. Pour générer de nouveaux appels de test, j'utilise `python -m scripts.generate_monitoring_requests` depuis la racine du projet, après avoir vérifié l'adresse de l'API dans le script.

L'analyse des logs est lancée depuis le dashboard lorsque le nombre de prédictions V3 atteint 500. Chaque variable évaluée doit également disposer d'au moins 500 valeurs renseignées dans les deux populations. Ce minimum est un choix pédagogique, non une exigence d'Evidently. Le rapport est enregistré dans `results/monitoring/drift_production.html`.

### 12.6. Limites

La collecte est automatique sur le VPS, tandis que le transfert et le lancement de l'analyse de dérive restent à la demande. Le prototype ne nécessite aucun service de monitoring supplémentaire sur le VPS. Il ne traite que des profils fictifs et ne mesure pas la performance prédictive en production en l'absence de résultats réels de remboursement.

## 13. Optimisation des performances

J'ai utilisé `cProfile` pour identifier les traitements les plus coûteux. La préparation des données représente environ 49 % du temps profilé (hors HTTP).

J'ai testé deux stratégies :

- **S1 — Optimisation de la préparation des données** : utilisation de NumPy et mise en cache des informations du schéma. Le temps moyen de préparation local passe de 2,75 à 0,61 ms (−77,92 %).
- **S2 — Appel direct au modèle Python** : gain moyen de 0,80 ms, mais contournement de la validation native MLflow. Je ne retiens pas cette stratégie.

Je conserve S1, le modèle V3, la validation MLflow et les ressources matérielles existantes.

### Résultats en production

J'ai comparé deux benchmarks de 500 requêtes séquentielles, avec 20 requêtes de préchauffage, les mêmes profils synthétiques (graine 42) et les mêmes limites Docker.

| Indicateur | Avant | Après | Évolution |
|---|---:|---:|---:|
| Inférence moyenne | 16,67 ms | 17,87 ms | +7,21 % |
| Réponse API moyenne | 35,23 ms | 23,93 ms | −32,08 % |
| Réponse API P95 | 55,18 ms | 34,61 ms | −37,27 % |
| Latence HTTP moyenne | 64,32 ms | 51,85 ms | −19,38 % |
| Débit | 15,53 req/s | 19,26 req/s | +24,03 % |
| Pic CPU observé | 98,03 % | 81,03 % | −17,34 % |
| Pic RAM observé | 243 MiB | 219,40 MiB | −9,71 % |
| Erreurs | 0 | 0 | Identique |

Le gain concerne surtout les traitements internes hors inférence (18,56 à 6,06 ms). Les 500 profils produisent les mêmes scores et décisions avant et après S1. L'expérience S2 sur 61 503 observations confirme également l'identité des prédictions et des indicateurs de biais étudiés pour cette expérience ; elle ne constitue pas un audit exhaustif de l'équité.

Les mesures ont été réalisées à des moments différents. La charge du serveur, le réseau et l'état du conteneur peuvent influencer les résultats. Les relevés CPU/RAM ne sont pas horodatés et les benchmarks ne constituent pas un test de montée en charge. Je n'attribue donc pas l'intégralité des gains à S1.

Les résultats et la démarche sont présentés dans `notebooks/06_optimisation_performances.ipynb`.

## 14. Notebooks et scripts

Les notebooks de la première partie sont conservés afin de documenter la préparation des données, les expérimentations, la sélection du modèle et sa validation.

| Notebook | Description |
|---|---|
| 01_preparation_donnees | Préparation et enrichissement des données |
| 02_comparaison_imputation_mediane_knn_iterative | Comparaison des méthodes d'imputation |
| 03_modelisation_scoring_cv_mlflow_final_v3 | Entraînement et sélection du modèle |
| 04_validation_serving_mlflow_v3 | Validation du serving MLflow |
| 05_monitoring_data_drift | Analyse du drift et des anomalies opérationnelles |
| 06_optimisation_performances | Profiling, optimisations et comparaison avant/après |

Les scripts permettent d'exporter le modèle, de préparer sa publication et de vérifier la conformité du modèle exporté.

La réexécution des travaux historiques nécessite les données d'origine, les dépendances propres aux notebooks et, pour certaines opérations, le registre MLflow de la première partie.

Ces éléments ne sont pas nécessaires pour démarrer l'API ou exécuter les tests automatisés.

### Réexécution des notebooks de monitoring et d'optimisation

Depuis l'environnement virtuel, installer les dépendances de monitoring et le support Jupyter si nécessaire :

```powershell
python -m pip install -r requirements-monitoring.txt
python -m pip install ipykernel matplotlib pyarrow
```

Sélectionner le kernel Python de cet environnement dans Jupyter ou VS Code.

Le notebook 06 utilise les fichiers locaux suivants, exclus de Git :

```text
 data/reference/application_train_light.parquet
 data/production/predictions_vps.jsonl
 data/production/predictions_vps_apres.jsonl
 results/optimisation/benchmark_avant.json
 results/optimisation/benchmark_apres.json
 results/optimisation/benchmark_s1.json
 results/optimisation/benchmark_s2.json
 results/optimisation/benchmark_avant_resources_clean.csv
 results/optimisation/benchmark_apres_resources_clean.csv
```

Le fichier Parquet provient des données préparées de la première partie. Les logs sont téléchargés depuis Plesk. Les fichiers de benchmark sont les résultats des expériences déjà réalisées ; le notebook les relit sans relancer les benchmarks. Je conserve ces fichiers localement pour la soutenance et garde les sorties des notebooks exécutés pour permettre la consultation des résultats après clonage.

Les scripts `benchmark_api.py`, `profile_model.py` et `benchmark_preparation.py` documentent les mesures. Pour reproduire le benchmark de préparation S1, conserver également la copie initiale `results/optimisation/model_avant.py`. Un nouveau benchmark sur la version finale ne permet pas de reconstituer à l'identique les mesures historiques de la version initiale.

## 15. Sécurité et confidentialité

Les données brutes, les données préparées, les données de production, les environnements virtuels et les fichiers de configuration sensibles sont exclus du dépôt Git.

Les exemples utilisés dans Swagger et les tests automatisés reposent sur des profils fictifs.

Les exemples de données initialement enregistrés dans les artefacts MLflow ont été supprimés sans modifier le modèle sérialisé.

Le déploiement est temporaire. L’API est accessible en HTTPS, mais ne dispose pas d’une authentification applicative ; seuls des profils fictifs doivent être utilisés. Le répertoire parent Plesk n’est pas entièrement contrôlé par root, ce qui constitue un risque résiduel pour le script privilégié.

Le projet constitue une démonstration pédagogique d'une architecture MLOps et n'est pas destiné à prendre de véritables décisions bancaires.

## 16. État d'avancement

- [x] Préparation et sélection du modèle
- [x] Exportation du modèle MLflow V3
- [x] Développement de l'API FastAPI
- [x] Documentation Swagger
- [x] Tests unitaires et d'intégration
- [x] Création du Dockerfile
- [x] Validation des valeurs métier
- [x] Validation de l'image Docker
- [x] Pipeline CI/CD
- [x] Déploiement sur le VPS
- [x] Validation du déploiement avec journalisation
- [x] Monitoring et détection de dérive
- [x] Optimisation des performances et comparaison avant/après
- [ ] Vérification finale du pipeline CI/CD de la version optimisée

---

Projet réalisé dans le cadre de la formation Ingénieur en intelligence artificielle d'OpenClassrooms.
