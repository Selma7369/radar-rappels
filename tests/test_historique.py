"""Test de la détection des nouveautés, sur une base temporaire."""
import pandas as pd

from src.chargement import charger
from src.config import moteur


def fiches(versions):
    return pd.DataFrame({
        "numero_fiche": list(versions),
        "numero_version": list(versions.values()),
    })


def test_detecte_nouvelles_et_mises_a_jour(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")

    charger(fiches({"A": 1, "B": 1}))             # premier chargement
    charger(fiches({"A": 1, "B": 2, "C": 1}))     # B modifiée, C nouvelle
    charger(fiches({"A": 1, "B": 2, "C": 1}))     # rien de neuf

    base = moteur()
    nouveautes = pd.read_sql(
        "SELECT * FROM nouveautes ORDER BY numero_fiche", base)
    journal = pd.read_sql("SELECT * FROM executions", base)

    assert list(nouveautes["numero_fiche"]) == ["B", "C"]
    assert list(nouveautes["type"]) == ["mise à jour", "nouvelle"]
    assert list(journal["nouvelles"]) == [0, 1, 0]
    assert list(journal["mises_a_jour"]) == [0, 1, 0]
