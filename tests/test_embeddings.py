"""Tests des embeddings avec un faux modèle. La base Neon n'est jamais touchée.

Le test complet demande une base PostgreSQL de test avec pgvector, indiquée
dans TEST_DATABASE_URL. Sans elle, il est ignoré.
"""
import os

import pandas as pd
import pytest
from sqlalchemy import text

from src import embeddings
from src.config import TABLE, moteur
from src.similaires import chercher

BASE_TEST = os.environ.get("TEST_DATABASE_URL")


def faux_encodeur(textes):
    # Un axe pour « verre », un autre pour « listeria »
    return [[float("verre" in t), float("listeria" in t), 0.1]
            + [0.0] * (embeddings.DIMENSION - 3) for t in textes]


def ecrire(versions):
    """versions : {numero_fiche: (version, motif)}"""
    pd.DataFrame([{
        "numero_fiche": n, "numero_version": v, "motif_rappel": m,
        "categorie_produit": "alimentation", "risques_encourus": "test",
        "date_publication": "2026-01-01",
    } for n, (v, m) in versions.items()]).to_sql(
        TABLE, moteur(), if_exists="replace", index=False)


def test_format_pgvector():
    assert embeddings.en_texte([1, 0.5]) == "[1.0,0.5]"


@pytest.mark.skipif(not BASE_TEST, reason="TEST_DATABASE_URL absente")
def test_calcul_mise_a_jour_et_recherche(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", BASE_TEST)
    monkeypatch.setattr(embeddings, "TAILLE_LOT", 2)
    with moteur().begin() as c:
        c.execute(text(f"DROP TABLE IF EXISTS {embeddings.TABLE_EMBEDDINGS}"))

    ecrire({"A": (1, "verre"), "B": (1, "listeria"), "C": (1, "verre")})
    assert embeddings.calculer(faux_encodeur) == 3
    assert embeddings.calculer(faux_encodeur) == 0      # rien à refaire

    # A et C ont le même motif : un seul résultat
    trouves = chercher("du verre", encodeur=faux_encodeur)
    assert list(trouves["motif_rappel"]) == ["verre", "listeria"]

    # B change de version, C disparaît, D arrive
    ecrire({"A": (1, "verre"), "B": (2, "verre cassé"), "D": (1, "listeria")})
    assert embeddings.calculer(faux_encodeur) == 2
    fiches = pd.read_sql(
        f"SELECT numero_fiche FROM {embeddings.TABLE_EMBEDDINGS} ORDER BY 1",
        moteur())
    assert list(fiches["numero_fiche"]) == ["A", "B", "D"]
    trouves = chercher("listeria", nombre=1, encodeur=faux_encodeur)
    assert list(trouves["numero_fiche"]) == ["D"]
