"""Dashboard des rappels produits.

Lancement :  python -m streamlit run dashboard.py
Le dashboard lit la base et n'y écrit jamais.
"""
import os

import altair as alt
import joblib
import pandas as pd
import streamlit as st
from sqlalchemy import inspect

st.set_page_config(page_title="Radar des rappels produits", page_icon="📡",
                   layout="wide")

# En ligne, la chaîne de connexion vient des « secrets » de Streamlit
try:
    os.environ.setdefault("DATABASE_URL", st.secrets["DATABASE_URL"])
except (FileNotFoundError, KeyError):
    pass        # sur un ordinateur, elle vient du fichier .env

from src.clusters import TABLE_CLUSTERS  # noqa: E402
from src.config import TABLE, moteur  # noqa: E402
from src.embeddings import TABLE_EMBEDDINGS  # noqa: E402
from src.modele import FICHIER_MODELE  # noqa: E402
from src.similaires import chercher  # noqa: E402

BLEU = "#2a78d6"
UNE_HEURE = 3600


@st.cache_data(ttl=UNE_HEURE, show_spinner="Lecture de la base…")
def lire_table(nom):
    """Lit une table, ou renvoie None si elle n'existe pas encore."""
    with moteur().connect() as connexion:
        if not inspect(connexion).has_table(nom):
            return None
        # Les vecteurs sont lourds et inutiles à l'affichage
        colonnes = "numero_fiche" if nom == TABLE_EMBEDDINGS else "*"
        table = pd.read_sql(f"SELECT {colonnes} FROM {nom}", connexion)
    table["numero_fiche"] = table["numero_fiche"].astype(str)
    return table


@st.cache_data(ttl=UNE_HEURE)
def lire_fiches():
    fiches = lire_table(TABLE)
    if fiches is None:
        return None
    fiches["date"] = pd.to_datetime(fiches["date_publication"], utc=True,
                                    format="ISO8601").dt.tz_localize(None)
    return fiches


@st.cache_data
def classes_du_modele():
    if not FICHIER_MODELE.exists():
        return None
    return joblib.load(FICHIER_MODELE)["classes"]


@st.cache_data(ttl=UNE_HEURE, show_spinner="Recherche…")
def rechercher(texte, nombre):
    return chercher(texte, nombre)


def eclater(fiches):
    """Une ligne par couple fiche / risque (une fiche peut en avoir plusieurs)."""
    lignes = fiches.assign(risque=fiches["risques_encourus"].str.split("|"))
    lignes = lignes.explode("risque")
    # Nom court : « listeria monocytogenes (agent…) » -> « listeria monocytogenes »
    lignes["risque"] = (lignes["risque"].str.replace(r"\s*\(.*?\)", "", regex=True)
                        .str.strip())
    return lignes[lignes["risque"] != ""].drop_duplicates(
        ["numero_fiche", "risque"])


def barres(donnees, colonne, titre):
    """Barres horizontales, de la plus grande à la plus petite."""
    base = alt.Chart(donnees).encode(
        y=alt.Y(f"{colonne}:N", sort="-x", title=None,
                axis=alt.Axis(labelLimit=260, ticks=False, domain=False)),
        x=alt.X("rappels:Q", title=None, axis=None),
        tooltip=[alt.Tooltip(f"{colonne}:N", title=titre),
                 alt.Tooltip("rappels:Q", title="Rappels")])
    return (base.mark_bar(color=BLEU, cornerRadiusEnd=4, size=16)
            + base.mark_text(align="left", dx=5).encode(text="rappels:Q")
            ).properties(height=alt.Step(26))


def tableau(donnees, noms):
    """Affiche les colonnes de `noms` présentes dans les données."""
    colonnes = [c for c in noms if c in donnees.columns]
    st.dataframe(
        donnees[colonnes], hide_index=True, width="stretch",
        column_config={c: (st.column_config.LinkColumn(
                               noms[c], display_text="ouvrir")
                           if c == "lien_vers_la_fiche_rappel" else
                           st.column_config.DateColumn(
                               noms[c], format="DD/MM/YYYY")
                           if c == "date" else noms[c])
                       for c in colonnes})


FICHE = {"date": "Publié le", "categorie_produit": "Catégorie",
         "marque_produit": "Marque", "motif_rappel": "Motif",
         "risques_encourus": "Risques déclarés",
         "lien_vers_la_fiche_rappel": "Fiche"}


def page_ensemble(fiches):
    gauche, milieu, droite = st.columns(3)
    annees = sorted(fiches["date"].dt.year.unique(), reverse=True)
    annee = gauche.selectbox("Année", ["Toutes"] + [str(a) for a in annees])
    categorie = milieu.selectbox(
        "Catégorie", ["Toutes"] + sorted(fiches["categorie_produit"].dropna().unique()))
    risques = eclater(fiches)
    risque = droite.selectbox(
        "Risque", ["Tous"] + list(risques["risque"].value_counts().index))

    if annee != "Toutes":
        fiches = fiches[fiches["date"].dt.year == int(annee)]
    if categorie != "Toutes":
        fiches = fiches[fiches["categorie_produit"] == categorie]
    if risque != "Tous":
        avec = risques.loc[risques["risque"] == risque, "numero_fiche"]
        fiches = fiches[fiches["numero_fiche"].isin(avec)]
    if fiches.empty:
        st.info("Aucun rappel pour ces filtres.")
        return
    risques = eclater(fiches)

    a, b, c = st.columns(3)
    a.metric("Rappels", f"{len(fiches):,}".replace(",", " "))
    b.metric("Risque le plus fréquent",
             risques["risque"].value_counts().index[0][:40])
    c.metric("Dernier rappel publié", f"{fiches['date'].max():%d/%m/%Y}")

    st.subheader("Rappels par mois")
    mois = (fiches.set_index("date").resample("MS").size()
            .rename("rappels").reset_index())
    base = alt.Chart(mois).encode(
        x=alt.X("date:T", title=None, axis=alt.Axis(format="%m/%Y", grid=False)),
        y=alt.Y("rappels:Q", title=None),
        tooltip=[alt.Tooltip("date:T", title="Mois", format="%m/%Y"),
                 alt.Tooltip("rappels:Q", title="Rappels")])
    # Points transparents et larges : l'info-bulle s'affiche facilement
    st.altair_chart(base.mark_line(color=BLEU, strokeWidth=2)
                    + base.mark_point(size=250, opacity=0), width="stretch")
    st.caption("Le mois en cours est incomplet.")

    gauche, droite = st.columns(2)
    with gauche:
        st.subheader("Risques les plus fréquents")
        st.altair_chart(barres(
            risques["risque"].value_counts().head(10)
            .rename_axis("risque").reset_index(name="rappels"),
            "risque", "Risque"), width="stretch")
    with droite:
        st.subheader("Catégories les plus rappelées")
        st.altair_chart(barres(
            fiches["categorie_produit"].value_counts().head(10)
            .rename_axis("categorie").reset_index(name="rappels"),
            "categorie", "Catégorie"), width="stretch")

    st.subheader("Risques par catégorie")
    croise = (risques[
        risques["risque"].isin(risques["risque"].value_counts().head(8).index)
        & risques["categorie_produit"].isin(
            fiches["categorie_produit"].value_counts().head(8).index)]
        .groupby(["categorie_produit", "risque"]).size()
        .reset_index(name="rappels"))
    base = alt.Chart(croise).encode(
        x=alt.X("categorie_produit:N", title=None, axis=alt.Axis(
            labelAngle=-30, labelLimit=170, labelOverlap=False,
            ticks=False, domain=False)),
        y=alt.Y("risque:N", title=None, axis=alt.Axis(
            labelLimit=260, labelOverlap=False, ticks=False, domain=False)),
        tooltip=[alt.Tooltip("categorie_produit:N", title="Catégorie"),
                 alt.Tooltip("risque:N", title="Risque"),
                 alt.Tooltip("rappels:Q", title="Rappels")])
    maximum = int(croise["rappels"].max())
    st.altair_chart(
        (base.mark_rect(stroke="white", strokeWidth=2).encode(
            color=alt.Color("rappels:Q", legend=None, scale=alt.Scale(
                type="sqrt", range=["#e3eefb", "#0d366b"],
                domain=[0, maximum])))
         + base.mark_text().encode(
             text="rappels:Q",
             # Texte blanc sur les cases foncées
             color=alt.condition(f"datum.rappels > {maximum * 0.3}",
                                 alt.value("white"), alt.value("#1f2937")))
         ).properties(height=alt.Step(36)), width="stretch")
    st.caption("Une fiche qui déclare plusieurs risques compte dans chacun d'eux.")

    with st.expander("Voir les rappels"):
        tableau(fiches.sort_values("date", ascending=False).head(500), FICHE)
        st.caption("Les 500 plus récents au maximum.")


def page_nouveautes(fiches):
    nouveautes = lire_table("nouveautes")
    if nouveautes is None or nouveautes.empty:
        st.info("Le pipeline n'a pas encore détecté de nouveauté.")
        return
    nouveautes["detecte_le"] = pd.to_datetime(
        nouveautes["detecte_le"], utc=True, format="ISO8601").dt.tz_localize(None)
    recentes = nouveautes[nouveautes["detecte_le"] >= pd.Timestamp.now()
                          - pd.Timedelta(days=7)]
    a, b = st.columns(2)
    a.metric("Nouvelles fiches sur 7 jours",
             int((recentes["type"] == "nouvelle").sum()))
    b.metric("Fiches mises à jour sur 7 jours",
             int((recentes["type"] == "mise à jour").sum()))
    lignes = (nouveautes.sort_values("detecte_le", ascending=False)
              .drop_duplicates("numero_fiche").head(200)
              .merge(fiches, on="numero_fiche"))
    tableau(lignes, {"type": "Type"} | FICHE)


def page_predictions(fiches):
    predictions = lire_table("predictions")
    if predictions is None or predictions.empty:
        st.info("Aucune prédiction dans la base.")
        return
    lignes = (predictions.sort_values("predit_le", ascending=False)
              .drop_duplicates("numero_fiche")
              .merge(fiches, on="numero_fiche"))

    # Le modèle regroupe les risques peu fréquents dans « classe rare »
    classes = classes_du_modele()

    def en_ensemble(risques):
        noms = {r.strip() for r in (risques or "").split("|") if r.strip()}
        if classes:
            noms = {r if r in classes else "classe rare" for r in noms}
        return noms

    lignes["resultat"] = [
        "aucun risque prédit" if not en_ensemble(p) else
        "identique" if en_ensemble(p) == en_ensemble(d) else
        "en partie" if en_ensemble(p) & en_ensemble(d) else "différent"
        for p, d in zip(lignes["risques_predits"], lignes["risques_declares"])]

    # Une fiche publiée avant l'entraînement a pu servir à entraîner le modèle
    entraine_le = pd.to_datetime(lignes["modele_date"], utc=True,
                                 format="ISO8601").dt.tz_localize(None)
    inedites = lignes[lignes["date"] > entraine_le]
    a, b, c = st.columns(3)
    a.metric("Fiches prédites", len(lignes))
    b.metric("Publiées après l'entraînement", len(inedites))
    c.metric("Dont au moins un risque trouvé",
             f"{inedites['resultat'].isin(['identique', 'en partie']).mean():.0%}"
             if len(inedites) else "–")
    st.caption("Le pourcentage porte seulement sur les fiches publiées après "
               "l'entraînement : le modèle a pu apprendre les autres.")
    tableau(lignes.sort_values("date", ascending=False), {
        "date": "Publié le", "motif_rappel": "Motif",
        "risques_predits": "Risques prédits",
        "risques_declares": "Risques déclarés", "resultat": "Comparaison",
        "score_max": "Score", "lien_vers_la_fiche_rappel": "Fiche"})


def page_groupes(fiches):
    groupes = lire_table(TABLE_CLUSTERS)
    if groupes is None:
        st.info("Lancer d'abord : python -m src.clusters")
        return
    lignes = groupes.merge(fiches, on="numero_fiche",
                           suffixes=("", "_fiche"))
    # Le numéro distingue deux groupes qui auraient le même nom
    lignes["groupe"] = (lignes["cluster"].astype(str) + " · " + lignes["nom"])
    tailles = (lignes["groupe"].value_counts()
               .rename_axis("groupe").reset_index(name="rappels"))
    st.write("Rappels regroupés automatiquement selon le sens de leur motif. "
             "Le nom d'un groupe reprend ses mots les plus caractéristiques.")
    st.altair_chart(barres(tailles, "groupe", "Groupe"), width="stretch")
    choix = st.selectbox("Explorer un groupe", tailles["groupe"])
    tableau(lignes[lignes["groupe"] == choix]
            .sort_values("proximite", ascending=False).head(200),
            {"proximite": "Proximité du centre"} | FICHE)


def page_recherche(fiches):
    if lire_table(TABLE_EMBEDDINGS) is None:
        st.info("Lancer d'abord : python -m src.embeddings")
        return
    texte = st.text_input("Décrire un problème",
                          placeholder="morceaux de verre dans un bocal")
    nombre = st.slider("Nombre de résultats", 5, 30, 10)
    if not texte.strip():
        return
    trouves = rechercher(texte.strip(), nombre)
    details = [c for c in ("numero_fiche", "date", "marque_produit",
                           "lien_vers_la_fiche_rappel") if c in fiches]
    tableau(trouves.merge(fiches[details], on="numero_fiche", how="left"),
            {"similarite": "Similarité"} | FICHE)
    st.caption("Plus la similarité est proche de 1, plus le sens est proche. "
               "Un seul résultat par motif identique.")


def main():
    st.title("📡 Radar des rappels produits")
    fiches = lire_fiches()
    if fiches is None or fiches.empty:
        st.error("La base ne contient aucune fiche.")
        return
    st.caption("Source : RappelConso V2, produits ayant un code-barres.")
    pages = {"Vue d'ensemble": page_ensemble, "Nouveautés": page_nouveautes,
             "Prédictions": page_predictions, "Groupes": page_groupes,
             "Recherche": page_recherche}
    for onglet, page in zip(st.tabs(list(pages)), pages.values()):
        with onglet:
            page(fiches)


main()
