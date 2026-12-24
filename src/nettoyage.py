"""Nettoyage et contrôles de qualité."""
import pandas as pd

OBLIGATOIRES = [
    "numero_fiche", "numero_version", "categorie_produit",
    "sous_categorie_produit", "motif_rappel", "risques_encourus",
    "date_publication",
]


def nettoyer(chemin):
    df = pd.read_csv(chemin, sep=None, engine="python")
    df.columns = df.columns.str.replace("\ufeff", "")

    manquantes = [c for c in OBLIGATOIRES if c not in df.columns]
    if manquantes:
        raise ValueError(f"Colonnes manquantes : {manquantes}")

    # Une seule ligne par fiche : la version la plus récente
    fiches = (df.sort_values("numero_version")
                .drop_duplicates("numero_fiche", keep="last"))

    vides = fiches[["motif_rappel", "risques_encourus"]].isna().any(axis=1)
    if vides.any():
        print(f"{vides.sum()} fiches sans motif ou sans risque, écartées")
        fiches = fiches[~vides]

    print(f"{len(df)} lignes lues, {len(fiches)} fiches conservées")
    return fiches.reset_index(drop=True)
