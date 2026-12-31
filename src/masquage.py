"""Compare le modèle avec et sans les mots qui donnent la réponse.

Lancement :  python -m src.masquage
La base est seulement lue, et models/modele.joblib n'est pas modifié.
"""
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MultiLabelBinarizer

from src.analyse_erreurs import OBSOLETES, decouper
from src.config import RACINE, TABLE, moteur
from src.modele import preparer_texte

# Débuts de mots qui nomment un risque (écrits sans accents)
MOTS = re.compile(
    r"\b(?:listeri|monocytogen|salmonel|escherichia|coli\b|stec\b|shiga|"
    r"toxinogen|allerg|pesticide|histamin|aflatoxin|norovirus|bacillus|cereus|"
    r"clostridium|botuli|staphyloco|datura|ogm\b|etouff|suffoc|asphyx|"
    r"strangul|noyade|incendie|brulure|blessure|electrocution|chimique|"
    r"microbiologi)\w*")


def sans_accents(texte):
    decompose = unicodedata.normalize("NFKD", texte.lower())
    return "".join(c for c in decompose if not unicodedata.combining(c))


def evaluer(X, Y, train, test, motifs):
    """Même méthode que analyse_erreurs : seuils choisis sur une validation."""
    modele = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, strip_accents="unicode"),
        OneVsRestClassifier(
            LogisticRegression(max_iter=1000, class_weight="balanced")),
    )
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
    i_app, i_val = next(split.split(train, groups=motifs.iloc[train]))
    app, val = train[i_app], train[i_val]
    modele.fit(X.iloc[app], Y[app])
    proba_val = modele.predict_proba(X.iloc[val])
    grille = np.arange(0.10, 0.95, 0.05)
    seuils = np.array([
        max(grille, key=lambda s: f1_score(Y[val, k], proba_val[:, k] >= s,
                                           zero_division=0))
        for k in range(Y.shape[1])
    ])
    modele.fit(X.iloc[train], Y[train])
    return (modele.predict_proba(X.iloc[test]) >= seuils).astype(int)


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
    mlb = MultiLabelBinarizer()
    Y = mlb.fit_transform(listes.apply(
        lambda l: sorted({r if r in frequents else "classe rare" for r in l})))

    masques = fiches.copy()
    textes = fiches["motif_rappel"].fillna("").apply(sans_accents)
    masques["motif_rappel"] = textes.str.replace(MOTS, " ", regex=True)
    touches = textes.iloc[test].str.contains(MOTS).mean()
    print(f"Motifs du test contenant un mot masqué : {touches:.0%}")

    bilan = pd.DataFrame({"risque": mlb.classes_,
                          "exemples_test": Y[test].sum(axis=0)})
    for nom, donnees in (("avec_mots", fiches), ("masque", masques)):
        pred = evaluer(preparer_texte(donnees), Y, train, test, motifs)
        micro = f1_score(Y[test], pred, average="micro", zero_division=0)
        macro = f1_score(Y[test], pred, average="macro", zero_division=0)
        print(f"{nom:10} F1 micro : {micro:.3f}   F1 macro : {macro:.3f}")
        bilan[f"f1_{nom}"] = f1_score(Y[test], pred, average=None,
                                      zero_division=0).round(3)

    bilan["perte"] = (bilan["f1_avec_mots"] - bilan["f1_masque"]).round(3)
    bilan = bilan.sort_values("perte", ascending=False)
    bilan.to_csv(RACINE / "results" / "masquage.csv", index=False)
    bilan["risque"] = bilan["risque"].str[:40]
    print("\nLes 8 risques qui perdent le plus :")
    print(bilan.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
