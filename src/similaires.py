"""Trouve les rappels dont le motif ressemble à un texte.

Lancement :  python -m src.similaires "morceaux de verre dans un bocal"
"""
import sys

import pandas as pd
from sqlalchemy import text

from src.config import TABLE, moteur
from src.embeddings import TABLE_EMBEDDINGS, en_texte, encoder


def chercher(texte, nombre=5, encodeur=encoder):
    """Renvoie les rappels les plus proches, un seul par motif identique.

    <=> est la distance cosinus de pgvector. Similarité = 1 - distance :
    plus elle est proche de 1, plus les motifs se ressemblent.
    """
    vecteur = en_texte(encodeur([texte])[0])
    with moteur().connect() as connexion:
        return pd.read_sql(text(f"""
            SELECT * FROM (
                SELECT DISTINCT ON (LOWER(TRIM(f.motif_rappel)))
                       CAST(f.numero_fiche AS TEXT) AS numero_fiche,
                       f.categorie_produit, f.motif_rappel, f.risques_encourus,
                       1 - (e.embedding <=> CAST(:vecteur AS vector))
                           AS similarite
                FROM {TABLE_EMBEDDINGS} e
                JOIN {TABLE} f ON CAST(f.numero_fiche AS TEXT) = e.numero_fiche
                ORDER BY LOWER(TRIM(f.motif_rappel)), f.date_publication DESC
            ) proches
            ORDER BY similarite DESC
            LIMIT :nombre"""), connexion,
            params={"vecteur": vecteur, "nombre": nombre})


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit('Exemple : python -m src.similaires "présence de verre"')
    for r in chercher(" ".join(sys.argv[1:])).itertuples():
        print(f"{r.similarite:.2f}  {r.numero_fiche}  [{r.categorie_produit}]")
        print(f"      motif   : {r.motif_rappel}")
        print(f"      risques : {r.risques_encourus}")
