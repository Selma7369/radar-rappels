"""Modèle de référence : TF-IDF + régression logistique (multi-label).

Lancement :  python -m src.entrainement
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MultiLabelBinarizer

from src.config import RACINE, TABLE, moteur
from src.modele import FICHIER_MODELE, preparer_texte


def main():
    fiches = pd.read_sql(f"SELECT * FROM {TABLE} ORDER BY numero_fiche",
                         moteur())

    # Risques : on regroupe ceux qui ont moins de 100 exemples
    listes = (fiches["risques_encourus"].str.split("|")
              .apply(lambda l: [r.strip() for r in l]))
    freq = listes.explode().value_counts()
    frequents = set(freq[freq >= 100].index)
    labels = listes.apply(
        lambda l: sorted({r if r in frequents else "classe rare" for r in l}))
    mlb = MultiLabelBinarizer()
    Y = mlb.fit_transform(labels)

    X = preparer_texte(fiches)

    # Un même motif ne doit pas être dans deux ensembles à la fois
    groupes = fiches["motif_rappel"].str.lower().str.strip()
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train, test = next(split.split(X, Y, groupes))
    sous_split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
    i_app, i_val = next(sous_split.split(train, groups=groupes.iloc[train]))
    app, val = train[i_app], train[i_val]

    modele = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, strip_accents="unicode"),
        OneVsRestClassifier(
            LogisticRegression(max_iter=1000, class_weight="balanced")),
    )

    # Un seuil de décision par risque, choisi sur la validation
    modele.fit(X.iloc[app], Y[app])
    proba_val = modele.predict_proba(X.iloc[val])
    grille = np.arange(0.10, 0.95, 0.05)
    seuils = np.array([
        max(grille, key=lambda s: f1_score(Y[val, k], proba_val[:, k] >= s,
                                           zero_division=0))
        for k in range(Y.shape[1])
    ])

    modele.fit(X.iloc[train], Y[train])
    pred = modele.predict_proba(X.iloc[test]) >= seuils

    scores = {
        "fiches": len(fiches),
        "classes": len(mlb.classes_),
        "micro_f1": round(f1_score(Y[test], pred, average="micro",
                                   zero_division=0), 3),
        "macro_f1": round(f1_score(Y[test], pred, average="macro",
                                   zero_division=0), 3),
    }
    print(classification_report(Y[test], pred,
                                target_names=[c[:40] for c in mlb.classes_],
                                zero_division=0))
    print(scores)

    (RACINE / "results").mkdir(exist_ok=True)
    (RACINE / "results" / "baseline.json").write_text(
        json.dumps(scores, indent=2), encoding="utf-8")

    # Modèle évalué, enregistré pour la prédiction automatique
    FICHIER_MODELE.parent.mkdir(exist_ok=True)
    joblib.dump({"modele": modele, "seuils": seuils,
                 "classes": list(mlb.classes_),
                 "date": pd.Timestamp.now(tz="UTC").isoformat()},
                FICHIER_MODELE, compress=3)
    print(f"Modèle enregistré : {FICHIER_MODELE.stat().st_size / 1e6:.1f} Mo")


if __name__ == "__main__":
    main()
