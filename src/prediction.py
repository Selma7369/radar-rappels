"""Applique le modèle enregistré aux rappels récents, nouveaux ou modifiés.

Résultat dans la table `predictions`. Une fiche déjà prédite (même version)
n'est pas traitée une seconde fois.
"""
import joblib
import pandas as pd
from sqlalchemy import inspect

from src.config import TABLE, moteur
from src.modele import FICHIER_MODELE, preparer_texte

CLE = ["numero_fiche", "numero_version"]


def a_predire(connexion, jours):
    """Fiches publiées récemment ou signalées nouvelles, pas encore prédites."""
    fiches = pd.read_sql(f"SELECT * FROM {TABLE}", connexion)
    dates = pd.to_datetime(fiches["date_publication"], utc=True,
                           format="ISO8601")
    choisies = dates >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=jours)

    tables = inspect(connexion)
    if tables.has_table("nouveautes"):
        nouveautes = pd.read_sql("SELECT numero_fiche FROM nouveautes",
                                 connexion)
        choisies |= fiches["numero_fiche"].isin(nouveautes["numero_fiche"])
    fiches = fiches[choisies]

    if tables.has_table("predictions"):
        faites = pd.read_sql(
            "SELECT numero_fiche, numero_version FROM predictions", connexion)
        fusion = fiches.merge(faites.drop_duplicates(), on=CLE, how="left",
                              indicator=True)
        fiches = fusion[fusion["_merge"] == "left_only"]
    return fiches


def predire(jours=7, fichier=FICHIER_MODELE):
    if not fichier.exists():
        print("Aucun modèle enregistré : lancer python -m src.entrainement")
        return 0

    sauvegarde = joblib.load(fichier)
    with moteur().begin() as connexion:
        fiches = a_predire(connexion, jours)
        if fiches.empty:
            print("Aucune nouvelle fiche à prédire")
            return 0

        proba = sauvegarde["modele"].predict_proba(preparer_texte(fiches))
        retenus = proba >= sauvegarde["seuils"]
        classes = sauvegarde["classes"]

        resultat = fiches[CLE].copy()
        resultat["risques_predits"] = [
            "|".join(c for c, oui in zip(classes, ligne) if oui)
            for ligne in retenus]
        resultat["risques_declares"] = fiches["risques_encourus"].values
        resultat["score_max"] = proba.max(axis=1).round(3)
        resultat["modele_date"] = sauvegarde["date"]
        resultat["predit_le"] = pd.Timestamp.now(tz="UTC").isoformat()
        resultat.to_sql("predictions", connexion, if_exists="append",
                        index=False)

    print(f"{len(resultat)} fiches prédites")
    return len(resultat)


if __name__ == "__main__":
    predire()
