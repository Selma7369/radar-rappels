"""Fige le jeu d'évaluation et analyse les erreurs du modèle de référence.

Lancement :  python -m src.analyse_erreurs
La base est seulement lue, et models/modele.joblib n'est pas modifié.
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MultiLabelBinarizer

from src.config import RACINE, TABLE, moteur
from src.modele import preparer_texte

JEU_TEST = RACINE / "results" / "jeu_test.csv"
# Absents des fiches publiées après 2024
OBSOLETES = {"arrêt respiratoire", "dommages internes", "intoxication"}


def decouper(fiches):
    """Test = les 20 % de fiches les plus récentes, figées au premier lancement."""
    dates = pd.to_datetime(fiches["date_publication"], utc=True,
                           format="ISO8601")
    if not JEU_TEST.exists():
        recentes = dates.sort_values(kind="stable").index
        choisies = recentes[-int(0.2 * len(fiches)):]
        JEU_TEST.parent.mkdir(exist_ok=True)
        fiches.loc[choisies, ["numero_fiche"]].sort_values(
            "numero_fiche").to_csv(JEU_TEST, index=False)
        print(f"Jeu de test figé : {JEU_TEST}")

    ids = set(pd.read_csv(JEU_TEST, dtype=str)["numero_fiche"])
    test = fiches["numero_fiche"].astype(str).isin(ids)
    motifs = fiches["motif_rappel"].str.lower().str.strip()
    # Entraînement : plus ancien que le test, sans motif commun avec lui
    train = (~test) & (dates <= dates[test].min()) & ~motifs.isin(motifs[test])
    return np.flatnonzero(train), np.flatnonzero(test), motifs


def main():
    fiches = pd.read_sql(f"SELECT * FROM {TABLE} ORDER BY numero_fiche",
                         moteur())
    train, test, motifs = decouper(fiches)

    listes = (fiches["risques_encourus"].str.split("|")
              .apply(lambda l: [r.strip() for r in l]))
    listes = listes.apply(
        lambda l: [r for r in l if r.strip().lower() not in OBSOLETES])
    # Les fiches qui n'avaient que ces risques sont écartées
    garde = listes.str.len().to_numpy() > 0
    print(f"{(~garde).sum()} fiches sans autre risque, écartées")
    train, test = train[garde[train]], test[garde[test]]
    # Classes fréquentes décidées sur l'entraînement uniquement
    freq = listes.iloc[train].explode().value_counts()
    frequents = set(freq[freq >= 100].index)
    mlb = MultiLabelBinarizer()
    Y = mlb.fit_transform(listes.apply(
        lambda l: sorted({r if r in frequents else "classe rare" for r in l})))
    classes = np.array(mlb.classes_)
    X = preparer_texte(fiches)

    modele = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, strip_accents="unicode"),
        OneVsRestClassifier(
            LogisticRegression(max_iter=1000, class_weight="balanced")),
    )

    # Seuils choisis sur une validation prise dans l'entraînement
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
    pred = (modele.predict_proba(X.iloc[test]) >= seuils).astype(int)
    vrai = Y[test]

    print(f"\n{len(train)} fiches d'entraînement, {len(test)} de test")
    for moyenne in ("micro", "macro"):
        score = f1_score(vrai, pred, average=moyenne, zero_division=0)
        print(f"F1 {moyenne} : {score:.3f}")

    p, r, f, n = precision_recall_fscore_support(vrai, pred, zero_division=0)
    bilan = pd.DataFrame({
        "risque": classes, "exemples_test": n, "precision": p.round(3),
        "rappel": r.round(3), "f1": f.round(3),
        "oublis": ((vrai == 1) & (pred == 0)).sum(axis=0),
        "fausses_alertes": ((vrai == 0) & (pred == 1)).sum(axis=0),
    }).sort_values("f1")
    bilan.to_csv(RACINE / "results" / "erreurs_par_classe.csv", index=False)
    print("\nLes 10 risques les moins bien prédits :")
    print(bilan.head(10).to_string(index=False))

    fausses = np.flatnonzero((vrai != pred).any(axis=1))
    exemples = pd.DataFrame({
        "numero_fiche": fiches["numero_fiche"].iloc[test[fausses]].values,
        "motif": fiches["motif_rappel"].iloc[test[fausses]].values,
        "attendu": ["|".join(classes[vrai[i] == 1]) for i in fausses],
        "predit": ["|".join(classes[pred[i] == 1]) for i in fausses],
    })
    # data/ n'est pas publié sur GitHub
    (RACINE / "data").mkdir(exist_ok=True)
    exemples.to_csv(RACINE / "data" / "erreurs_exemples.csv", index=False,
                    encoding="utf-8-sig")
    print(f"\n{len(fausses)} fiches avec au moins une erreur "
          "(détail : data/erreurs_exemples.csv)")


if __name__ == "__main__":
    main()
