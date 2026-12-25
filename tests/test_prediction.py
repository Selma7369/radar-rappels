"""Test de la prédiction avec un faux modèle et une base temporaire."""
import joblib
import numpy as np
import pandas as pd

from src.chargement import charger
from src.config import moteur
from src.prediction import predire


class FauxModele:
    def predict_proba(self, textes):
        return np.array([[0.9, 0.1]] * len(textes))


def test_predit_une_seule_fois(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    maintenant = pd.Timestamp.now(tz="UTC")
    charger(pd.DataFrame({
        "numero_fiche": ["recente", "ancienne"],
        "numero_version": [1, 1],
        "categorie_produit": ["alimentation"] * 2,
        "sous_categorie_produit": ["lait"] * 2,
        "motif_rappel": ["listeria"] * 2,
        "risques_encourus": ["listeria"] * 2,
        "date_publication": [
            maintenant.isoformat(),
            (maintenant - pd.Timedelta(days=400)).isoformat()],
    }))
    fichier = tmp_path / "modele.joblib"
    joblib.dump({"modele": FauxModele(), "seuils": np.array([0.5, 0.5]),
                 "classes": ["listeria", "choc"], "date": "test"}, fichier)

    assert predire(fichier=fichier) == 1
    assert predire(fichier=fichier) == 0

    table = pd.read_sql("SELECT * FROM predictions", moteur())
    assert list(table["numero_fiche"]) == ["recente"]
    assert list(table["risques_predits"]) == ["listeria"]
