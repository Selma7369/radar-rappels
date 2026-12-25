import numpy as np
from fastapi.testclient import TestClient

from src.api import app, charger_modele


class FauxModele:
    def predict_proba(self, textes):
        return np.array([[0.9, 0.2]] * len(textes))


FAUX = {"modele": FauxModele(), "seuils": np.array([0.5, 0.5]),
        "classes": ["listeria", "salmonella"], "date": "2026-01-01"}


def test_api_predit_et_refuse_un_motif_vide():
    app.dependency_overrides[charger_modele] = lambda: FAUX
    client = TestClient(app)

    reponse = client.post("/predire", json={"motif": "présence de listeria"})
    assert reponse.status_code == 200
    assert reponse.json()["risques"] == [{"risque": "listeria", "score": 0.9}]
    assert client.post("/predire", json={"motif": "  "}).status_code == 422
    assert client.get("/sante").json()["classes"] == 2

    app.dependency_overrides.clear()
