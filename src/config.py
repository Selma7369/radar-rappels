"""Paramètres du projet, lus dans le fichier .env ou dans l'environnement."""
import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine

RACINE = Path(__file__).resolve().parent.parent
load_dotenv(RACINE / ".env")

FICHIER_CSV = RACINE / "data" / "rappels.csv"
TABLE = "fiches"


def moteur():
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise SystemExit("DATABASE_URL manquante (voir .env.example)")
    # Indique à SQLAlchemy d'utiliser le pilote psycopg
    if url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+psycopg://", 1)
    return create_engine(url)
