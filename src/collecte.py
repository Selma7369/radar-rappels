"""Télécharge le CSV RappelConso.

Sans CSV_URL, le script utilise le fichier déjà placé dans data/rappels.csv.
"""
import os

import requests

from src.config import FICHIER_CSV


def telecharger():
    url = os.environ.get("CSV_URL")
    if not url:
        if FICHIER_CSV.exists():
            print("CSV_URL absente : utilisation du fichier local")
            return FICHIER_CSV
        raise SystemExit("Ajoute CSV_URL dans .env ou place data/rappels.csv")

    FICHIER_CSV.parent.mkdir(exist_ok=True)
    temporaire = FICHIER_CSV.with_suffix(".part")
    with requests.get(url, stream=True, timeout=120) as reponse:
        reponse.raise_for_status()
        with open(temporaire, "wb") as sortie:
            for bloc in reponse.iter_content(chunk_size=1 << 20):
                sortie.write(bloc)
    # Le fichier n'est remplacé que si le téléchargement est complet
    temporaire.replace(FICHIER_CSV)
    print(f"Fichier téléchargé : {FICHIER_CSV.stat().st_size / 1e6:.1f} Mo")
    return FICHIER_CSV
