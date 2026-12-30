"""Prépare le fichier data/camembert.csv à envoyer sur Kaggle.

Lancement :  python -m src.export_kaggle
Même découpage et mêmes classes que analyse_erreurs et masquage.
"""
import unicodedata

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.analyse_erreurs import OBSOLETES, decouper
from src.config import RACINE, TABLE, moteur
from src.masquage import MOTS
from src.modele import preparer_texte


def masquer(texte):
    """Retire les mots masqués en gardant les accents du reste du texte."""
    texte = unicodedata.normalize("NFC", texte)
    # Version sans accents ni majuscules, de même longueur que l'original
    simple = "".join(unicodedata.normalize("NFKD", c)[0].lower()[0]
                     for c in texte)
    caracteres = list(texte)
    for m in MOTS.finditer(simple):
        caracteres[m.start():m.end()] = " " * (m.end() - m.start())
    return " ".join("".join(caracteres).split())


def main():
    fiches = pd.read_sql(f"SELECT * FROM {TABLE} ORDER BY numero_fiche",
                         moteur())
    train, test, motifs = decouper(fiches)

    listes = (fiches["risques_encourus"].str.split("|")
              .apply(lambda l: [r.strip() for r in l
                                if r.strip().lower() not in OBSOLETES]))
    garde = listes.str.len().to_numpy() > 0
    train, test = train[garde[train]], test[garde[test]]
    freq = listes.iloc[train].explode().value_counts()
    frequents = set(freq[freq >= 100].index)
    labels = listes.apply(lambda l: "|".join(
        sorted({r if r in frequents else "classe rare" for r in l})))

    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
    _, i_val = next(split.split(train, groups=motifs.iloc[train]))
    ensemble = np.full(len(fiches), "", dtype=object)
    ensemble[train] = "train"
    ensemble[train[i_val]] = "val"
    ensemble[test] = "test"

    masques = fiches.copy()
    masques["motif_rappel"] = fiches["motif_rappel"].fillna("").apply(masquer)
    sortie = pd.DataFrame({
        "numero_fiche": fiches["numero_fiche"],
        "ensemble": ensemble,
        "texte": preparer_texte(fiches),
        "texte_masque": preparer_texte(masques),
        "labels": labels,
    })
    sortie = sortie[sortie["ensemble"] != ""]
    (RACINE / "data").mkdir(exist_ok=True)
    sortie.to_csv(RACINE / "data" / "camembert.csv", index=False)
    print(sortie["ensemble"].value_counts().to_string())


if __name__ == "__main__":
    main()
