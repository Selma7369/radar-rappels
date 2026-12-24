"""Pipeline complet : collecte, nettoyage, chargement.

Lancement :  python -m src.pipeline
"""
from src.chargement import charger
from src.collecte import telecharger
from src.nettoyage import nettoyer


def main():
    chemin = telecharger()
    fiches = nettoyer(chemin)
    charger(fiches)


if __name__ == "__main__":
    main()
