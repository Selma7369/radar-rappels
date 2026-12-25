"""API de prédiction des risques d'un rappel produit.

Lancement :  python -m uvicorn src.api:app --reload
Page de test : http://127.0.0.1:8000/docs
"""
from functools import lru_cache

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field, field_validator

from src.modele import FICHIER_MODELE, preparer_texte

app = FastAPI(title="Radar des rappels produits", version="1.0")


class Rappel(BaseModel):
    motif: str = Field(examples=["détection de listeria monocytogenes"])
    categorie: str = Field("", examples=["alimentation"])
    sous_categorie: str = Field("", examples=["laits et produits laitiers"])

    @field_validator("motif")
    @classmethod
    def motif_non_vide(cls, valeur):
        if len(valeur.strip()) < 3:
            raise ValueError("le motif doit contenir au moins 3 caractères")
        return valeur.strip()


@lru_cache
def lire_modele():
    return joblib.load(FICHIER_MODELE)


def charger_modele():
    if not FICHIER_MODELE.exists():
        raise HTTPException(503, "Aucun modèle enregistré")
    return lire_modele()


@app.get("/", include_in_schema=False)
def accueil():
    return RedirectResponse("/docs")


@app.get("/sante")
def sante(sauvegarde=Depends(charger_modele)):
    return {"statut": "ok", "modele_date": sauvegarde["date"],
            "classes": len(sauvegarde["classes"])}


@app.post("/predire")
def predire(rappel: Rappel, sauvegarde=Depends(charger_modele)):
    fiche = pd.DataFrame([{"categorie_produit": rappel.categorie,
                           "sous_categorie_produit": rappel.sous_categorie,
                           "motif_rappel": rappel.motif}])
    proba = sauvegarde["modele"].predict_proba(preparer_texte(fiche))[0]
    risques = [{"risque": classe, "score": round(float(p), 3)}
               for classe, p, seuil in zip(sauvegarde["classes"], proba,
                                           sauvegarde["seuils"])
               if p >= seuil]
    risques.sort(key=lambda r: r["score"], reverse=True)
    return {"risques": risques, "modele_date": sauvegarde["date"]}
