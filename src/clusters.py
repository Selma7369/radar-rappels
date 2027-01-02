"""Regroupe les rappels dont les motifs se ressemblent (KMeans).

Lancement :
  python -m src.clusters                 crée les groupes la première fois,
                                         puis classe seulement les nouvelles fiches
  python -m src.clusters --recalculer    refait tous les groupes

Résultats :
  table `fiches_clusters`                le groupe de chaque fiche
  results/verification_clusters.csv      exemples à vérifier à la main
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import silhouette_score
from sqlalchemy import inspect, text

from src.config import RACINE, TABLE, moteur
from src.embeddings import TABLE_EMBEDDINGS

TABLE_CLUSTERS = f"{TABLE}_clusters"
FICHIER_VERIFICATION = RACINE / "results" / "verification_clusters.csv"
NOMBRES_TESTES = (10, 15, 20, 25, 30, 40)

# Mots trop fréquents pour décrire un groupe
MOTS_VIDES = """a au aux avec avoir ayant car ce ces cette d dans de des du elle en
est et eu il l la le les leur lors mais n ne nous on ou par pas peut plus pour pouvant
qu que qui s sa sans se ses si son sont suite sur un une été être
présence presence rappel produit produits risque risques possible potentielle
détection detection suspicion lot lots certains""".split()


def lire(connexion, seulement_nouvelles=False):
    """Fiches avec leur vecteur ; au choix, seulement celles sans groupe."""
    filtre = ""
    if seulement_nouvelles:
        filtre = f"""LEFT JOIN {TABLE_CLUSTERS} c
                            ON c.numero_fiche = e.numero_fiche
                     WHERE c.numero_fiche IS NULL
                        OR c.numero_version <> e.numero_version"""
    fiches = pd.read_sql(text(f"""
        SELECT e.numero_fiche, e.numero_version, f.motif_rappel,
               f.categorie_produit, CAST(e.embedding AS TEXT) AS embedding
        FROM {TABLE_EMBEDDINGS} e
        JOIN {TABLE} f ON CAST(f.numero_fiche AS TEXT) = e.numero_fiche
        {filtre}
        ORDER BY 1"""), connexion)
    return fiches.drop(columns="embedding"), normaliser(fiches["embedding"])


def normaliser(textes):
    """Vecteurs ramenés à la longueur 1 : KMeans compare alors leur direction,
    comme la distance cosinus."""
    if len(textes) == 0:
        return np.empty((0, 0))
    vecteurs = np.array([json.loads(t) for t in textes], dtype=np.float32)
    return vecteurs / np.linalg.norm(vecteurs, axis=1, keepdims=True)


def choisir_nombre(vecteurs, candidats=NOMBRES_TESTES):
    """Garde le nombre de groupes qui a la meilleure silhouette.

    Silhouette : de -1 à 1. Plus elle est haute, plus les groupes sont
    resserrés et bien séparés les uns des autres.
    """
    scores = {}
    for k in candidats:
        if k >= len(vecteurs):
            break
        groupes = KMeans(k, n_init=3, random_state=42).fit_predict(vecteurs)
        scores[k] = silhouette_score(vecteurs, groupes, random_state=42,
                                     sample_size=min(3000, len(vecteurs)))
        print(f"  {k} groupes : silhouette {scores[k]:.3f}")
    if not scores:
        raise SystemExit("Pas assez de motifs différents pour les regrouper")
    return max(scores, key=scores.get)


def nommer(motifs, groupes, mots=3):
    """Nomme chaque groupe avec ses mots les plus caractéristiques.

    C'est un TF-IDF où chaque groupe compte comme un seul document : un mot est
    retenu s'il est fréquent dans le groupe et rare dans les autres.
    """
    textes = pd.Series(list(motifs)).str.lower().groupby(list(groupes)).agg(" ".join)
    compteur = CountVectorizer(stop_words=MOTS_VIDES,
                               token_pattern=r"(?u)\b[^\W\d_]{2,}\b")
    comptes = compteur.fit_transform(textes).toarray()
    vocabulaire = compteur.get_feature_names_out()
    frequence = comptes / np.maximum(comptes.sum(axis=1, keepdims=True), 1)
    rarete = np.log(1 + comptes.sum() / len(textes) / comptes.sum(axis=0))
    scores = frequence * rarete
    return {g: ", ".join(vocabulaire[i] for i in np.argsort(-ligne)[:mots]
                         if ligne[i] > 0) or "divers"
            for g, ligne in zip(textes.index, scores)}


def ecrire_verification(fiches, exemples=3):
    """Par groupe : les motifs les plus proches du centre et les plus éloignés.

    Les éloignés sont les plus utiles : c'est là que se trouvent les erreurs.
    """
    morceaux = []
    for _, groupe in fiches.groupby("cluster"):
        groupe = groupe.drop_duplicates("motif_rappel").sort_values(
            "proximite", ascending=False)
        proches = groupe.head(exemples).assign(position="proche du centre")
        loin = groupe.iloc[exemples:].tail(exemples).assign(
            position="loin du centre")
        morceaux += [proches, loin]
    tableau = pd.concat(morceaux)[["cluster", "nom", "position", "proximite",
                                   "numero_fiche", "motif_rappel"]]
    tableau["bien_place"] = ""      # à remplir à la main : oui / non
    FICHIER_VERIFICATION.parent.mkdir(exist_ok=True)
    # utf-8-sig et ; pour une ouverture directe dans Excel en français
    tableau.to_csv(FICHIER_VERIFICATION, index=False, sep=";",
                   encoding="utf-8-sig")
    print(f"Exemples à vérifier : {FICHIER_VERIFICATION.name}")


def creer_groupes(connexion, candidats=NOMBRES_TESTES):
    fiches, vecteurs = lire(connexion)
    if fiches.empty:
        raise SystemExit("Lancer d'abord : python -m src.embeddings")

    # Un motif répété des centaines de fois ne doit pas attirer les groupes
    cles = fiches["motif_rappel"].str.lower().str.strip()
    uniques = np.flatnonzero(~cles.duplicated())
    nombre = choisir_nombre(vecteurs[uniques], candidats)
    modele = KMeans(nombre, n_init=10, random_state=42).fit(vecteurs[uniques])

    fiches["cluster"] = modele.predict(vecteurs)
    noms = nommer(fiches["motif_rappel"].iloc[uniques],
                  fiches["cluster"].iloc[uniques])
    fiches["nom"] = fiches["cluster"].map(noms)
    centres = modele.cluster_centers_
    centres = centres / np.linalg.norm(centres, axis=1, keepdims=True)
    fiches["proximite"] = (vecteurs * centres[fiches["cluster"]]).sum(
        axis=1).round(3)

    fiches[["numero_fiche", "numero_version", "cluster", "nom", "proximite"]
           ].to_sql(TABLE_CLUSTERS, connexion, if_exists="replace",
                    index=False, chunksize=1000)
    ecrire_verification(fiches)
    print(f"{len(fiches)} fiches réparties en {nombre} groupes")
    return len(fiches)


def classer_nouvelles(connexion):
    """Place les nouvelles fiches dans le groupe existant le plus proche.

    Les groupes gardent ainsi leur numéro et leur nom d'un jour à l'autre.
    """
    connexion.execute(text(f"""
        DELETE FROM {TABLE_CLUSTERS} c
        WHERE NOT EXISTS (SELECT 1 FROM {TABLE_EMBEDDINGS} e
                          WHERE e.numero_fiche = c.numero_fiche)"""))
    fiches, vecteurs = lire(connexion, seulement_nouvelles=True)
    if fiches.empty:
        print("Toutes les fiches ont déjà un groupe")
        return 0

    # Centre d'un groupe = moyenne des vecteurs de ses fiches
    centres = pd.read_sql(text(f"""
        SELECT c.cluster, c.nom, CAST(AVG(e.embedding) AS TEXT) AS centre
        FROM {TABLE_CLUSTERS} c
        JOIN {TABLE_EMBEDDINGS} e ON e.numero_fiche = c.numero_fiche
        GROUP BY c.cluster, c.nom ORDER BY c.cluster"""), connexion)
    proximites = vecteurs @ normaliser(centres["centre"]).T
    choix = proximites.argmax(axis=1)

    resultat = fiches[["numero_fiche", "numero_version"]].copy()
    resultat["cluster"] = centres["cluster"].to_numpy()[choix]
    resultat["nom"] = centres["nom"].to_numpy()[choix]
    resultat["proximite"] = proximites.max(axis=1).round(3)

    connexion.execute(
        text(f"DELETE FROM {TABLE_CLUSTERS} WHERE numero_fiche = :fiche"),
        [{"fiche": n} for n in resultat["numero_fiche"]])
    resultat.to_sql(TABLE_CLUSTERS, connexion, if_exists="append", index=False)
    print(f"{len(resultat)} nouvelles fiches classées")
    return len(resultat)


def main(recalculer=False, candidats=NOMBRES_TESTES):
    # Une seule transaction : en cas d'erreur, les anciens groupes restent
    with moteur().begin() as connexion:
        tables = inspect(connexion)
        if not tables.has_table(TABLE_EMBEDDINGS):
            raise SystemExit("Lancer d'abord : python -m src.embeddings")
        if recalculer or not tables.has_table(TABLE_CLUSTERS):
            return creer_groupes(connexion, candidats)
        return classer_nouvelles(connexion)


if __name__ == "__main__":
    main(recalculer="--recalculer" in sys.argv)
