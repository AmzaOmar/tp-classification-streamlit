"""
TP Algorithmes de classification — déploiement Streamlit
Université Assane Seck de Ziguinchor — Master 2 Génie Logiciel — Machine Learning
Étudiant : Cheikhna Omar Ndiaye
"""
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="TP Classification — UASZ", page_icon="🩺", layout="wide")


# ---------------------------------------------------------------- modèles
@st.cache_resource
def modele_cancer():
    bc = load_breast_cancer(as_frame=True)
    X, y = bc.data, 1 - bc.target                     # 1 = maligne
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30,
                                              random_state=42, stratify=y)
    modele = make_pipeline(StandardScaler(), LogisticRegression())
    modele.fit(X_tr, y_tr)
    return modele, X, X_te, y_te


@st.cache_resource
def modele_vin():
    w = load_wine(as_frame=True)
    X, y = w.data, w.target
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30,
                                              random_state=42, stratify=y)
    modele = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))
    modele.fit(X_tr, y_tr)
    return modele, X, X_te, y_te, list(w.target_names)


def saisie(X, cle, colonnes_par_ligne=3, valeurs=None):
    """Champs numériques pour chaque variable, pré-remplis (médiane ou exemple choisi)."""
    valeurs = X.median() if valeurs is None else valeurs
    entree = {}
    cols = st.columns(colonnes_par_ligne)
    for i, nom in enumerate(X.columns):
        mini, maxi = float(X[nom].min()), float(X[nom].max())
        pas = (maxi - mini) / 100
        entree[nom] = cols[i % colonnes_par_ligne].number_input(
            nom, min_value=0.0, max_value=maxi * 2, value=float(valeurs[nom]),
            step=pas, format="%.4f", key=f"{cle}_{nom}")
    return pd.DataFrame([entree])


# ---------------------------------------------------------------- en-tête
st.title("TP — Algorithmes de classification")
st.caption("Université Assane Seck de Ziguinchor · Master 2 Génie Logiciel · Machine Learning · "
           "Cheikhna Omar Ndiaye")

onglet1, onglet2 = st.tabs(["🩺 Cancer du sein (étapes 0 à 9)", "🍷 Vins (étape 10)"])

# ================================================================ Onglet 1
with onglet1:
    modele, X, X_te, y_te = modele_cancer()
    st.subheader("Régression logistique standardisée — jeu Breast Cancer Wisconsin")
    st.info("Outil pédagogique : il ne remplace en aucun cas un diagnostic médical.")

    seuil = st.slider("Seuil de décision (probabilité à partir de laquelle on prédit « maligne »)",
                      0.05, 0.95, 0.30, 0.05)

    # Performances sur le test au seuil choisi
    proba_te = modele.predict_proba(X_te)[:, 1]
    p_te = (proba_te >= seuil).astype(int)
    vn, fp, fn, vp = confusion_matrix(y_te, p_te).ravel()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rappel", f"{recall_score(y_te, p_te):.3f}")
    c2.metric("Précision", f"{precision_score(y_te, p_te, zero_division=0):.3f}")
    c3.metric("Cancers ratés (FN)", int(fn))
    c4.metric("Fausses alertes (FP)", int(fp))
    with st.expander("Matrice de confusion sur le jeu de test (171 tumeurs)"):
        st.table(pd.DataFrame([[vn, fp], [fn, vp]],
                              index=["Vraie bénigne", "Vraie maligne"],
                              columns=["Prédit bénigne", "Prédit maligne"]))

    st.markdown("#### Prédire une tumeur")
    mode = st.radio("Valeurs de départ", ["Médiane du jeu de données", "Une tumeur du jeu de test"],
                    horizontal=True, key="mode_bc")
    valeurs = None
    if mode == "Une tumeur du jeu de test":
        idx = st.selectbox("Choisir une tumeur du test",
                           list(X_te.index),
                           format_func=lambda i: f"n° {i} — vraie classe : "
                                                 f"{'maligne' if y_te[i] == 1 else 'bénigne'}")
        valeurs = X_te.loc[idx]
    with st.expander("Les 30 mesures (modifiables)", expanded=False):
        entree = saisie(X, "bc", valeurs=valeurs)

    if st.button("Prédire", type="primary", key="btn_bc"):
        p = float(modele.predict_proba(entree)[0, 1])
        if p >= seuil:
            st.error(f"Prédiction : **MALIGNE** — probabilité {p:.1%} (seuil {seuil:.0%})")
        else:
            st.success(f"Prédiction : **BÉNIGNE** — probabilité d'être maligne {p:.1%} (seuil {seuil:.0%})")

# ================================================================ Onglet 2
with onglet2:
    modele_w, Xw, Xw_te, yw_te, noms = modele_vin()
    st.subheader("Régression logistique standardisée (C = 0,1) — jeu Wine")
    pw_te = modele_w.predict(Xw_te)
    c1, c2 = st.columns(2)
    c1.metric("F1 macro (test)", f"{f1_score(yw_te, pw_te, average='macro'):.3f}")
    c2.metric("Exactitude (test)", f"{accuracy_score(yw_te, pw_te):.3f}")
    with st.expander("Matrice de confusion sur le jeu de test (54 vins)"):
        st.table(pd.DataFrame(confusion_matrix(yw_te, pw_te),
                              index=[f"Vraie {n}" for n in noms],
                              columns=[f"Prédit {n}" for n in noms]))

    st.markdown("#### Prédire la classe d'un vin")
    mode_w = st.radio("Valeurs de départ", ["Médiane du jeu de données", "Un vin du jeu de test"],
                      horizontal=True, key="mode_w")
    valeurs_w = None
    if mode_w == "Un vin du jeu de test":
        idx = st.selectbox("Choisir un vin du test", list(Xw_te.index),
                           format_func=lambda i: f"n° {i} — vraie classe : {noms[yw_te[i]]}")
        valeurs_w = Xw_te.loc[idx]
    entree_w = saisie(Xw, "w", colonnes_par_ligne=4, valeurs=valeurs_w)

    if st.button("Prédire", type="primary", key="btn_w"):
        probas = modele_w.predict_proba(entree_w)[0]
        classe = int(np.argmax(probas))
        st.success(f"Classe prédite : **{noms[classe]}** ({probas[classe]:.1%})")
        st.bar_chart(pd.Series(probas, index=noms, name="Probabilité"))
