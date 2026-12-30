"""Enregistre dans MLflow les essais TF-IDF et CamemBERT.

Lancement :  python -m src.suivi_mlflow
TF-IDF est réentraîné sur data/camembert.csv (mêmes fiches que CamemBERT) ;
les scores de CamemBERT sont repris des résultats de Kaggle.
"""
import mlflow
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MultiLabelBinarizer

from src.config import RACINE

VARIANTES = {"avec_mots": "texte", "masque": "texte_masque"}


def tfidf(df, Y, colonne):
    """Seuils choisis sur la validation, puis réentraînement complet."""
    app = np.flatnonzero(df["ensemble"] == "train")
    val = np.flatnonzero(df["ensemble"] == "val")
    tout = np.flatnonzero(df["ensemble"] != "test")
    test = np.flatnonzero(df["ensemble"] == "test")
    X = df[colonne]
    modele = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, strip_accents="unicode"),
        OneVsRestClassifier(
            LogisticRegression(max_iter=1000, class_weight="balanced")),
    )
    modele.fit(X.iloc[app], Y[app])
    proba = modele.predict_proba(X.iloc[val])
    grille = np.arange(0.10, 0.95, 0.05)
    seuils = np.array([
        max(grille, key=lambda s: f1_score(Y[val, k], proba[:, k] >= s,
                                           zero_division=0))
        for k in range(Y.shape[1])
    ])
    modele.fit(X.iloc[tout], Y[tout])
    return test, modele.predict_proba(X.iloc[test]) >= seuils


def main():
    df = pd.read_csv(RACINE / "data" / "camembert.csv").fillna("")
    mlb = MultiLabelBinarizer()
    Y = mlb.fit_transform(df["labels"].str.split("|"))
    communs = {"classes": Y.shape[1],
               "fiches_entrainement": int((df["ensemble"] != "test").sum()),
               "fiches_test": int((df["ensemble"] == "test").sum())}

    mlflow.set_tracking_uri(f"sqlite:///{(RACINE / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("radar-rappels")

    for variante, colonne in VARIANTES.items():
        test, pred = tfidf(df, Y, colonne)
        scores = {
            f"{moyenne}_f1": f1_score(Y[test], pred, average=moyenne,
                                      zero_division=0)
            for moyenne in ("micro", "macro")}
        with mlflow.start_run(run_name=f"tfidf_{variante}"):
            mlflow.log_params({**communs, "modele": "TF-IDF + LogReg",
                               "variante": variante, "ngrammes": "1-2",
                               "min_df": 2, "poids_classes": "balanced"})
            mlflow.log_metrics(scores)
            mlflow.log_table(pd.DataFrame({
                "risque": mlb.classes_,
                "f1": f1_score(Y[test], pred, average=None, zero_division=0),
            }), "f1_par_classe.json")
        print(f"tfidf_{variante} :",
              {nom: round(v, 3) for nom, v in scores.items()})

    resultats = pd.read_csv(RACINE / "results" / "camembert_scores.csv")
    for ligne in resultats.itertuples():
        with mlflow.start_run(run_name=f"camembert_{ligne.variante}"):
            mlflow.log_params({**communs, "modele": "almanach/camembert-base",
                               "variante": ligne.variante, "epoques": 4,
                               "taille_lot": 16, "longueur_max": 256,
                               "pas": 3e-5, "entraine_sur": "Kaggle"})
            mlflow.log_metrics({"micro_f1": ligne.micro_f1,
                                "macro_f1": ligne.macro_f1})
            mlflow.log_artifact(
                str(RACINE / "results" / "camembert_par_classe.csv"))
        print(f"camembert_{ligne.variante} :",
              {"micro_f1": ligne.micro_f1, "macro_f1": ligne.macro_f1})


if __name__ == "__main__":
    main()
