"""Pipeline complet : collecte, nettoyage, chargement.

Lancement :  python -m src.pipeline
"""
from src.chargement import charger
from src.collecte import telecharger
from src.nettoyage import nettoyer
from src.prediction import predire
from src.qualite import controler


def main():
    chemin = telecharger()
    fiches = nettoyer(chemin)
    controler(fiches)
    charger(fiches)
    predire()


if __name__ == "__main__":
    main()
