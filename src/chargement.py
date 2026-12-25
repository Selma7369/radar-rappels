"""Écrit les fiches dans PostgreSQL."""
from sqlalchemy import inspect, text

from src.config import TABLE, moteur
from src.historique import comparer, enregistrer


def charger(fiches):
    # Une seule transaction : en cas d'erreur, l'ancienne table reste en place
    with moteur().begin() as connexion:
        if inspect(connexion).has_table(TABLE):
            avant = connexion.execute(
                text(f"SELECT COUNT(*) FROM {TABLE}")).scalar()
            if len(fiches) < 0.9 * avant:
                raise ValueError(
                    f"Chargement refusé : {len(fiches)} fiches contre "
                    f"{avant} en base (fichier incomplet ?)")
        # Comparer avant de remplacer la table
        changements = comparer(connexion, fiches)
        fiches.to_sql(TABLE, connexion, if_exists="replace",
                      index=False, chunksize=1000)
        enregistrer(connexion, changements, len(fiches))
    print(f"{len(fiches)} fiches enregistrées")
