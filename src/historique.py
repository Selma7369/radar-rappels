"""Repère les rappels nouveaux ou modifiés et garde un journal.

Tables créées :
  nouveautes  une ligne par fiche nouvelle ou mise à jour
  executions  une ligne par exécution du pipeline
"""
import pandas as pd
from sqlalchemy import inspect

from src.config import TABLE

COLONNES = ["numero_fiche", "numero_version", "type", "detecte_le"]


def comparer(connexion, fiches):
    """Compare les fiches téléchargées avec celles déjà en base."""
    # Premier chargement : rien à comparer
    if not inspect(connexion).has_table(TABLE):
        return pd.DataFrame(columns=COLONNES)

    anciennes = pd.read_sql(
        f"SELECT numero_fiche, numero_version FROM {TABLE}", connexion)
    fusion = fiches[["numero_fiche", "numero_version"]].merge(
        anciennes, on="numero_fiche", how="left", suffixes=("", "_avant"))

    nouvelles = fusion["numero_version_avant"].isna()
    modifiees = fusion["numero_version"] > fusion["numero_version_avant"]

    changements = fusion[nouvelles | modifiees][
        ["numero_fiche", "numero_version"]].copy()
    changements["type"] = "mise à jour"
    changements.loc[nouvelles[nouvelles | modifiees], "type"] = "nouvelle"
    changements["detecte_le"] = pd.Timestamp.now(tz="UTC").isoformat()
    return changements


def enregistrer(connexion, changements, total):
    """Ajoute les changements et une ligne au journal."""
    nouvelles = int((changements["type"] == "nouvelle").sum())
    mises_a_jour = len(changements) - nouvelles

    if len(changements):
        changements.to_sql("nouveautes", connexion, if_exists="append",
                           index=False)
    pd.DataFrame([{
        "date": pd.Timestamp.now(tz="UTC").isoformat(),
        "total": total,
        "nouvelles": nouvelles,
        "mises_a_jour": mises_a_jour,
    }]).to_sql("executions", connexion, if_exists="append", index=False)

    print(f"Nouvelles fiches : {nouvelles}, mises à jour : {mises_a_jour}")
