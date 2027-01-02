# Radar intelligent des rappels produits

Projet de Master 2 I2A, Université Paris 8.
Pipeline automatique sur les rappels de produits publiés en France : collecte,
nettoyage, stockage PostgreSQL et prédiction du type de risque.

## Démarrage rapide

Prérequis : Python 3.11, Git et un compte Neon (base PostgreSQL du projet).

### 1. Récupérer le projet

```powershell
git clone https://github.com/Selma7369/radar-rappels.git
cd radar-rappels
```

### 2. Installer les dépendances

Un environnement virtuel est conseillé, mais facultatif. Pour l'utiliser,
lancer d'abord :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Puis installer les dépendances :

```powershell
python -m pip install -r requirements.txt
```

### 3. Préparer la base

Créer un projet sur [neon.com](https://neon.com) et copier sa chaîne de
connexion. Le pipeline crée automatiquement la table `fiches`.

### 4. Créer le fichier `.env`

Copier `.env.example` en `.env`, puis remplir :

```
DATABASE_URL=<chaîne de connexion>
CSV_URL=https://data.economie.gouv.fr/api/explore/v2.1/catalog/datasets/rappelconso-v2-gtin-trie/exports/csv
```

`.env` contient un mot de passe : il ne doit jamais être publié.

### 5. Lancer

```powershell
python -m src.pipeline        # collecte, nettoyage, chargement
python -m src.entrainement    # modèle de référence -> results/baseline.json
```

Le pipeline affiche le nombre de fiches enregistrées. Ce nombre évolue avec la
publication de nouveaux rappels.

## En cas de problème

| Message | Solution |
|---|---|
| `DATABASE_URL manquante` | Créer `.env` à la racine du projet |
| `Ajoute CSV_URL` | Renseigner `CSV_URL` dans `.env` |
| `ParserError` | Vérifier que `CSV_URL` télécharge bien le CSV (environ 33 Mo) |
| `No module named ...` | Relancer l'installation des dépendances |

## Automatisation

`.github/workflows/pipeline.yml` lance le pipeline chaque jour. Dans GitHub,
*Settings → Secrets and variables → Actions* :

- secret `DATABASE_URL`
- variable `CSV_URL`

## API de prédiction

Avec Python :

    python -m uvicorn src.api:app --reload

Ou avec Docker :

    docker build -t radar-rappels .
    docker run --rm -p 8000:8000 radar-rappels

Puis ouvrir http://127.0.0.1:8000/docs

## Rappels similaires et dashboard

```powershell
python -m src.embeddings                      # vecteurs des motifs (pgvector)
python -m src.similaires "morceaux de verre"  # recherche par le sens
python -m src.clusters                        # groupes de rappels proches
python -m streamlit run dashboard.py          # dashboard
```

- Les vecteurs et les groupes sont dans des tables séparées de `fiches`.
- Modèle : `paraphrase-multilingual-MiniLM-L12-v2` (384 dimensions).
- Groupes : KMeans, avec le nombre de groupes choisi par la silhouette.
- Chaque jour, les nouvelles fiches rejoignent le groupe existant le plus proche.
  `python -m src.clusters --recalculer` refait tous les groupes.
- `results/verification_clusters.csv` : exemples à vérifier à la main.

## Organisation

```
src/
  config.py         paramètres et connexion à la base
  collecte.py       téléchargement du CSV
  nettoyage.py      contrôles de qualité et dédoublonnage
  chargement.py     écriture dans PostgreSQL
  pipeline.py       enchaîne les trois étapes
  entrainement.py   modèle de référence
  embeddings.py     vecteurs des motifs
  similaires.py     recherche de rappels proches
  clusters.py       groupes de rappels proches
dashboard.py        dashboard Streamlit
```

## Données

[RappelConso V2 sur data.gouv.fr](https://www.data.gouv.fr/datasets/rappelconso-v2-produits-tries-par-gtin),
Licence Ouverte 2.0. Ce jeu ne contient que les produits ayant un code-barres.

## Choix méthodologiques

- Une ligne par fiche (dernière version).
- Entrée : catégorie, sous-catégorie et motif. La description complémentaire du
  risque est exclue, car elle peut contenir la réponse.
- Classification multi-label. Les risques ayant moins de 100 exemples sont
  regroupés en « classe rare ».
- Découpage 80 / 20 sans motif commun entre entraînement et test.
- Seuils de décision choisis sur une validation séparée.

## Résultats de référence

12 816 fiches, 25 classes.

| Modèle TF-IDF + régression logistique | micro F1 | macro F1 |
|---|---|---|
| Seuil 0,5 | 0,648 | 0,575 |
| Seuils ajustés | 0,711 | 0,618 |

La ligne « Seuil 0,5 » provient d'un essai préliminaire, antérieur à ce dépôt.
## Limites actuelles

- Un seul découpage aléatoire.
- Les seuils sont choisis sur un petit échantillon : certaines classes baissent.
- La table est remplacée à chaque exécution : pas encore d'historique.
- Les données changent chaque jour : il faudra figer un jeu d'évaluation.
