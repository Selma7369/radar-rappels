"""Éléments communs à l'entraînement et à la prédiction."""
from src.config import RACINE

FICHIER_MODELE = RACINE / "models" / "modele.joblib"


def preparer_texte(fiches):
    """Texte donné au modèle : catégorie, sous-catégorie et motif."""
    return (fiches["categorie_produit"].fillna("") + " "
            + fiches["sous_categorie_produit"].fillna("") + " "
            + fiches["motif_rappel"].fillna(""))
