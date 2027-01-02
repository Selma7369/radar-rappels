"""Tests du regroupement, avec de faux vecteurs. Neon n'est jamais touchée."""
import pandas as pd
import pytest
from sqlalchemy import text

from src import clusters, embeddings
from src.config import moteur
from tests.test_embeddings import BASE_TEST, ecrire, faux_encodeur


def test_nomme_un_groupe_avec_ses_mots():
    noms = clusters.nommer(
        ["présence de verre", "verre dans le bocal", "présence de listeria"],
        [0, 0, 1])
    assert noms[0].startswith("verre")
    assert noms[1] == "listeria"


@pytest.mark.skipif(not BASE_TEST, reason="TEST_DATABASE_URL absente")
def test_groupes_puis_nouvelle_fiche(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", BASE_TEST)
    monkeypatch.setattr(clusters, "FICHIER_VERIFICATION", tmp_path / "v.csv")
    with moteur().begin() as c:
        for table in (clusters.TABLE_CLUSTERS, embeddings.TABLE_EMBEDDINGS):
            c.execute(text(f"DROP TABLE IF EXISTS {table}"))

    fiches = {"A": (1, "verre"), "B": (1, "verre brisé"),
              "C": (1, "listeria"), "D": (1, "listeria trouvée")}
    ecrire(fiches)
    embeddings.calculer(faux_encodeur)
    assert clusters.main(candidats=(2,)) == 4
    assert (tmp_path / "v.csv").exists()

    # E arrive et B change de motif : les deux rejoignent le groupe listeria
    ecrire(fiches | {"E": (1, "listeria"), "B": (2, "listeria")})
    embeddings.calculer(faux_encodeur)
    assert clusters.main() == 2
    assert clusters.main() == 0
    groupe = pd.read_sql(f"SELECT * FROM {clusters.TABLE_CLUSTERS}",
                         moteur()).set_index("numero_fiche")["cluster"]
    assert len(groupe) == 5
    assert groupe["B"] == groupe["C"] == groupe["D"] == groupe["E"]
    assert groupe["A"] != groupe["C"]
