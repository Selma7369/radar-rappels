"""Télécharge le CSV RappelConso.

Sans CSV_URL, le script utilise le fichier déjà placé dans data/rappels.csv.
"""
import os
import time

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
    for essai in range(1, 4):
        try:
            # 30 s pour se connecter, 600 s d'attente entre deux blocs
            with requests.get(url, stream=True, timeout=(30, 600)) as reponse:
                reponse.raise_for_status()
                with open(temporaire, "wb") as sortie:
                    for bloc in reponse.iter_content(chunk_size=1 << 20):
                        sortie.write(bloc)
            break
        except requests.RequestException as erreur:
            print(f"Essai {essai}/3 échoué : {type(erreur).__name__}")
            if essai == 3:
                raise
            time.sleep(60)
    # Le fichier n'est remplacé que si le téléchargement est complet
    temporaire.replace(FICHIER_CSV)
    print(f"Fichier téléchargé : {FICHIER_CSV.stat().st_size / 1e6:.1f} Mo")
    return FICHIER_CSV