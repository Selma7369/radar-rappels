"""Calcule les embeddings des motifs et les stocke avec pgvector.

Un embedding est une liste de 384 nombres qui représente le sens d'un texte :
deux motifs au sens proche ont des vecteurs proches.

La table `fiches` est seulement lue. Les vecteurs vont dans une table séparée,
car `fiches` est remplacée à chaque exécution du pipeline.

Lancement :  python -m src.embeddings
"""
from functools import lru_cache

import pandas as pd
from sqlalchemy import text

from src.config import TABLE, moteur

# Modèle multilingue (français compris), exécuté sur le processeur
MODELE = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DIMENSION = 384
# Le nom suit TABLE : un essai sur une autre table ne touche pas aux vrais vecteurs
TABLE_EMBEDDINGS = f"{TABLE}_embeddings"
TAILLE_LOT = 256


@lru_cache
def lire_modele():
    # Importé ici pour que les autres modules n'aient pas besoin de fastembed
    from fastembed import TextEmbedding
    return TextEmbedding(MODELE)


def encoder(textes):
    """Transforme une liste de textes en liste de vecteurs."""
    return list(lire_modele().embed(list(textes)))


def en_texte(vecteur):
    """Écrit un vecteur au format attendu par pgvector : [0.1,0.2,...]"""
    return "[" + ",".join(str(float(x)) for x in vecteur) + "]"


def creer_table(connexion):
    connexion.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    connexion.execute(text(f"""
        CREATE TABLE IF NOT EXISTS {TABLE_EMBEDDINGS} (
            numero_fiche   TEXT PRIMARY KEY,
            numero_version BIGINT NOT NULL,
            embedding      vector({DIMENSION}) NOT NULL
        )"""))


def supprimer_absentes(connexion):
    """Retire les vecteurs des fiches qui ne sont plus dans la base."""
    connexion.execute(text(f"""
        DELETE FROM {TABLE_EMBEDDINGS} e
        WHERE NOT EXISTS (SELECT 1 FROM {TABLE} f
                          WHERE CAST(f.numero_fiche AS TEXT) = e.numero_fiche)
        """))


def a_calculer(connexion):
    """Fiches sans vecteur, ou dont la version a changé."""
    return pd.read_sql(text(f"""
        SELECT CAST(f.numero_fiche AS TEXT) AS numero_fiche,
               f.numero_version, f.motif_rappel
        FROM {TABLE} f
        LEFT JOIN {TABLE_EMBEDDINGS} e
               ON e.numero_fiche = CAST(f.numero_fiche AS TEXT)
        WHERE e.numero_fiche IS NULL OR e.numero_version <> f.numero_version
        ORDER BY f.motif_rappel, f.numero_fiche"""), connexion)


def enregistrer(connexion, lot, vecteurs):
    """Ajoute les vecteurs, ou les remplace si la fiche en avait déjà un."""
    lignes = [{"fiche": fiche, "version": int(version), "vecteur": en_texte(v)}
              for fiche, version, v in zip(lot["numero_fiche"],
                                           lot["numero_version"], vecteurs)]
    connexion.execute(text(f"""
        INSERT INTO {TABLE_EMBEDDINGS} (numero_fiche, numero_version, embedding)
        VALUES (:fiche, :version, CAST(:vecteur AS vector))
        ON CONFLICT (numero_fiche) DO UPDATE
        SET numero_version = EXCLUDED.numero_version,
            embedding = EXCLUDED.embedding"""), lignes)


def calculer(encodeur=encoder):
    base = moteur()
    with base.begin() as connexion:
        creer_table(connexion)
        supprimer_absentes(connexion)
        fiches = a_calculer(connexion)
    if fiches.empty:
        print("Tous les embeddings sont à jour")
        return 0

    print(f"{len(fiches)} embeddings à calculer")
    # Chaque lot est enregistré tout de suite : après une coupure,
    # relancer le script reprend là où il s'était arrêté
    for debut in range(0, len(fiches), TAILLE_LOT):
        lot = fiches.iloc[debut:debut + TAILLE_LOT]
        # Un motif présent plusieurs fois n'est calculé qu'une fois par lot
        motifs = lot["motif_rappel"].str.strip()
        uniques = list(motifs.unique())
        vecteurs = dict(zip(uniques, encodeur(uniques)))
        # Neon ferme les connexions inactives : en ouvrir une neuve par lot
        base.dispose()
        with base.begin() as connexion:
            enregistrer(connexion, lot, [vecteurs[m] for m in motifs])
        print(f"  {debut + len(lot)}/{len(fiches)}")
    return len(fiches)


if __name__ == "__main__":
    calculer()
