"""Tests sur de petites données inventées. La base Neon n'est jamais touchée."""
import pandas as pd
import pytest

from src.chargement import charger
from src.nettoyage import nettoyer
from src.qualite import controler


def exemple(n=3):
    return pd.DataFrame({
        "numero_fiche": [f"F{i}" for i in range(n)],
        "numero_version": [1] * n,
        "categorie_produit": ["alimentation"] * n,
        "sous_categorie_produit": ["lait"] * n,
        "motif_rappel": ["présence de listeria"] * n,
        "risques_encourus": ["listeria"] * n,
        "date_publication": [pd.Timestamp.now(tz="UTC").isoformat()] * n,
    })


def test_garde_la_derniere_version(tmp_path):
    df = exemple(2)
    nouvelle = df.iloc[[0]].assign(numero_version=2, motif_rappel="corrigé")
    chemin = tmp_path / "rappels.csv"
    pd.concat([nouvelle, df]).to_csv(chemin, index=False, sep=";")

    fiches = nettoyer(chemin)

    assert len(fiches) == 2
    ligne = fiches[fiches["numero_fiche"] == "F0"].iloc[0]
    assert ligne["motif_rappel"] == "corrigé"


def test_colonne_manquante(tmp_path):
    chemin = tmp_path / "rappels.csv"
    exemple().drop(columns="motif_rappel").to_csv(chemin, index=False, sep=";")

    with pytest.raises(ValueError, match="Colonnes manquantes"):
        nettoyer(chemin)


def test_donnees_correctes():
    controler(exemple(), minimum=3)


@pytest.mark.parametrize("colonne, valeur, message", [
    ("motif_rappel", "  ", "vides"),
    ("numero_fiche", "F1", "double"),
    ("date_publication", "pas une date", "illisibles"),
])
def test_donnees_incorrectes(colonne, valeur, message):
    df = exemple()
    df.loc[0, colonne] = valeur

    with pytest.raises(ValueError, match=message):
        controler(df, minimum=3)


def test_fichier_incomplet_refuse(tmp_path, monkeypatch):
    # Base temporaire à la place de Neon
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    charger(exemple(20))

    with pytest.raises(ValueError, match="Chargement refusé"):
        charger(exemple(5))
