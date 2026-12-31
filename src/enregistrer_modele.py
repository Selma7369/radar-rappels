"""Enregistre le modèle retenu (TF-IDF) dans models/modele.joblib.

Lancement :  python -m src.enregistrer_modele
Utilise data/camembert.csv (produit par src.export_kaggle), donc les mêmes
fiches et les mêmes classes que la comparaison des modèles.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MultiLabelBinarizer

from src.config import RACINE
from src.modele import FICHIER_MODELE


def main():
    df = pd.read_csv(RACINE / "data" / "camembert.csv").fillna("")
    mlb = MultiLabelBinarizer()
    Y = mlb.fit_transform(df["labels"].str.split("|"))
    X = df["texte"]
    app = np.flatnonzero(df["ensemble"] == "train")
    val = np.flatnonzero(df["ensemble"] == "val")
    tout = np.flatnonzero(df["ensemble"] != "test")
    test = np.flatnonzero(df["ensemble"] == "test")

    modele = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, strip_accents="unicode"),
        OneVsRestClassifier(
            LogisticRegression(max_iter=1000, class_weight="balanced")),
    )
    # Seuils choisis sur la validation, puis réentraînement sans le test
    modele.fit(X.iloc[app], Y[app])
    proba = modele.predict_proba(X.iloc[val])
    grille = np.arange(0.10, 0.95, 0.05)
    seuils = np.array([
        max(grille, key=lambda s: f1_score(Y[val, k], proba[:, k] >= s,
                                           zero_division=0))
        for k in range(Y.shape[1])
    ])
    modele.fit(X.iloc[tout], Y[tout])

    pred = modele.predict_proba(X.iloc[test]) >= seuils
    for moyenne in ("micro", "macro"):
        score = f1_score(Y[test], pred, average=moyenne, zero_division=0)
        print(f"F1 {moyenne} : {score:.3f}")

    FICHIER_MODELE.parent.mkdir(exist_ok=True)
    joblib.dump({"modele": modele, "seuils": seuils,
                 "classes": list(mlb.classes_),
                 "date": pd.Timestamp.now(tz="UTC").isoformat()},
                FICHIER_MODELE, compress=3)
    print(f"{len(mlb.classes_)} classes, modèle enregistré : "
          f"{FICHIER_MODELE.stat().st_size / 1e6:.1f} Mo")


if __name__ == "__main__":
    main()
