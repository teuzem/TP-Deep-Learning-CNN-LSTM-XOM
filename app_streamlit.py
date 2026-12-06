# -*- coding: utf-8 -*-
"""Page d'accueil du projet. Elle donne accès aux deux pages.

Lancement :
    streamlit run app_streamlit.py

Au départ, aucun modèle n'est chargé. Le CNN se charge seulement quand on
ouvre sa page. Pareil pour le LSTM. Comme ça, on ne charge pas TensorFlow
et PyTorch en même temps.

Les dossiers sont :
  CNN Pavament-cracks : Transfert Learning Pavament-cracks/app_streamlit.py
  cout d'action de Exxon Mobil LSTM : application_streamlit.py
"""
import importlib.util
import os
import sys

import streamlit as st

st.set_page_config(
    page_title="CNN fissures de chaussée et LSTM Exxon Mobil",
    layout="wide",
)

RACINE = os.path.dirname(os.path.abspath(__file__))
PAGE_CNN = os.path.join(RACINE, "CNN Pavament-cracks", "Transfert Learning Pavament-cracks", "app_streamlit.py")
PAGE_LSTM = os.path.join(RACINE, "cout d'action de Exxon Mobil LSTM", "application_streamlit.py")

NOM_CNN = "Fissures de chaussée (CNN)"
NOM_LSTM = "Cours d'Exxon Mobil (LSTM)"


def charger_page(nom_module, chemin_fichier):
    """Charge une page une seule fois, pour garder ses caches Streamlit."""
    if nom_module in sys.modules:
        return sys.modules[nom_module]
    spec = importlib.util.spec_from_file_location(nom_module, chemin_fichier)
    module = importlib.util.module_from_spec(spec)
    sys.modules[nom_module] = module
    spec.loader.exec_module(module)
    return module


st.markdown(
    """
    <style>
    .entete-projet {
        background: linear-gradient(135deg, #1d3557 0%, #2f6690 100%);
        color: #ffffff;
        padding: 22px 28px;
        border-radius: 14px;
        margin-bottom: 16px;
        box-shadow: 0 6px 18px rgba(29, 53, 87, 0.22);
    }
    .entete-projet h1 {
        margin: 0 0 8px 0;
        font-size: 1.65rem;
        line-height: 1.25;
        font-weight: 700;
        color: #ffffff;
    }
    .entete-projet p {
        margin: 0;
        font-size: 1rem;
        line-height: 1.5;
        color: #e8eef4;
    }
    .entete-projet .choix {
        margin-top: 10px;
        font-size: 0.95rem;
        color: #ffffff;
    }
    </style>
    <div class="entete-projet">
        <h1>Prévision du cours d'Exxon Mobil et détection de fissures de chaussée</h1>
        <p>Je prévois les prochaines séances du cours XOM avec un LSTM.
        Je cherche les fissures sur les photos de route avec un CNN.</p>
        <p class="choix">Choisissez la page à ouvrir.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

choix = st.radio(
    "Page à afficher",
    [NOM_CNN, NOM_LSTM],
    horizontal=True,
    help="Le modèle de l'autre page se chargera seulement si vous ouvrez cette page.",
)

if not os.path.exists(PAGE_CNN) or not os.path.exists(PAGE_LSTM):
    st.error("Page introuvable. Ce fichier doit rester à la racine du projet, "
             "à côté de CNN Pavament-cracks et de "
             "cout d'action de Exxon Mobil LSTM.")
    st.stop()

if choix == NOM_CNN:
    page_cnn = charger_page("page_cnn_pavement", PAGE_CNN)
    page_cnn.afficher_page()
else:
    page_lstm = charger_page("page_lstm_xom", PAGE_LSTM)
    page_lstm.afficher_page_lstm()
