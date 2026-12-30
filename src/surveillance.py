"""Surveille la qualité du modèle mois par mois.

Lancement :  python -m src.surveillance
Compare les prédictions du modèle enregistré aux risques déclarés, sur les
fiches qu'il n'a pas apprises (jeu de test et fiches plus récentes).
La base est seulement lue.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.preprocessing import MultiLabelBinarizer

from src.analyse_erreurs import JEU_TEST, OBSOLETES
from src.config import RACINE, TABLE, moteur
from src.modele import FICHIER_MODELE, preparer_texte

REFERENCE = 0.732   # micro F1 sur le jeu de test figé
BAISSE_TOLEREE = 0.10
MINIMUM = 30        # en dessous, trop peu de fiches pour conclure


def main():
    sauvegarde = joblib.load(FICHIER_MODELE)
    classes = sauvegarde["classes"]
    fiches = pd.read_sql(f"SELECT * FROM {TABLE} ORDER BY numero_fiche",
                         moteur())
    dates = pd.to_datetime(fiches["date_publication"], utc=True,
                           format="ISO8601")
    test = fiches["numero_fiche"].astype(str).isin(
        set(pd.read_csv(JEU_TEST, dtype=str)["numero_fiche"]))
    suivies = test | (dates > dates[test].max())

    listes = (fiches["risques_encourus"].str.split("|")
              .apply(lambda l: [r.strip() for r in l
                                if r.strip().lower() not in OBSOLETES]))
    suivies &= listes.str.len() > 0
    fiches, dates, listes = fiches[suivies], dates[suivies], listes[suivies]

    # Un risque que le modèle ne connaît pas compte comme « classe rare »
    inconnus = listes.apply(lambda l: any(r not in classes for r in l))
    mlb = MultiLabelBinarizer(classes=classes)
    Y = mlb.fit_transform(listes.apply(
        lambda l: {r if r in classes else "classe rare" for r in l}))
    pred = (sauvegarde["modele"].predict_proba(preparer_texte(fiches))
            >= sauvegarde["seuils"])

    mois = dates.dt.strftime("%Y-%m").to_numpy()
    lignes = []
    for m in sorted(set(mois)):
        ici = np.flatnonzero(mois == m)
        f1 = f1_score(Y[ici], pred[ici], average="micro", zero_division=0)
        if len(ici) < MINIMUM:
            etat = "trop peu de fiches"
        elif f1 < REFERENCE - BAISSE_TOLEREE:
            etat = "ALERTE"
        else:
            etat = "ok"
        lignes.append({"mois": m, "fiches": len(ici), "micro_f1": round(f1, 3),
                       "risques_hors_modele": round(
                           float(inconnus.iloc[ici].mean()), 3),
                       "etat": etat})

    bilan = pd.DataFrame(lignes)
    (RACINE / "results").mkdir(exist_ok=True)
    bilan.to_csv(RACINE / "results" / "surveillance.csv", index=False)
    print(bilan.to_string(index=False))
    alertes = (bilan["etat"] == "ALERTE").sum()
    print(f"\n{alertes} mois en alerte "
          f"(micro F1 sous {REFERENCE - BAISSE_TOLEREE:.3f})")


if __name__ == "__main__":
    main()
