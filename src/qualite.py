"""Contrôles de qualité avant d'écrire dans la base.

Si un contrôle échoue, le pipeline s'arrête et l'ancienne table reste en place.
"""
import pandas as pd


def controler(fiches, minimum=10_000, age_max_jours=30):
    problemes = []

    if len(fiches) < minimum:
        problemes.append(f"trop peu de fiches : {len(fiches)}")

    if fiches["numero_fiche"].duplicated().any():
        problemes.append("numéros de fiche en double")

    for colonne in ("motif_rappel", "risques_encourus"):
        vides = fiches[colonne].fillna("").str.strip().eq("").sum()
        if vides:
            problemes.append(f"{vides} valeurs vides dans {colonne}")

    dates = pd.to_datetime(fiches["date_publication"], utc=True,
                           errors="coerce", format="ISO8601")
    if dates.isna().any():
        problemes.append("dates de publication illisibles")
    elif len(dates):
        age = (pd.Timestamp.now(tz="UTC") - dates.max()).days
        if age > age_max_jours:
            problemes.append(f"aucun rappel publié depuis {age} jours")

    if problemes:
        raise ValueError("Contrôle qualité échoué : " + " ; ".join(problemes))
    print("Contrôles de qualité réussis")
