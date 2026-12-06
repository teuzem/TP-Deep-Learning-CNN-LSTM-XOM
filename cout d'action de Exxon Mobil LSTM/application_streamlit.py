# -*- coding: utf-8 -*-
"""Page qui prévoit le cours d'Exxon Mobil (XOM) sur les 20 prochaines séances.

On peut l'ouvrir depuis l'application de la racine du projet, ou la lancer
seule :
    streamlit run application_streamlit.py

On choisit le framework dans la barre latérale. Le modèle est alors chargé
dans le format de ce framework :
  - Keras : outputs/modele_final/lstm_xom.keras + scaler.joblib
  - PyTorch : outputs/pytorch/model.safetensors (+ modele_pytorch.py du dossier)
Les 18 variables d'entrée sont préparées par lstm_xom.py. C'est le même
calcul pour les deux versions du modèle.

Si les fichiers du modèle sont absents, il faut relancer
finaliser_modeles.py dans ce dossier.
"""
import hashlib
import importlib.util
import io
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = os.path.dirname(os.path.abspath(__file__))
DOSSIER_DONNEES = os.path.join(BASE, "donnees")
DOSSIER_SORTIES = os.path.join(BASE, "outputs")
DOSSIER_KERAS = os.path.join(DOSSIER_SORTIES, "modele_final")
DOSSIER_TORCH = os.path.join(DOSSIER_SORTIES, "pytorch")

sys.path.insert(0, BASE)
import lstm_xom as m  # noqa: E402

FORMULES = {
    "ret_1": "rendement log 1 séance", "ret_5": "rendement log 5 séances",
    "ret_20": "rendement log 20 séances", "vol_20": "écart type des rendements sur 20 séances",
    "vol_60": "écart type des rendements sur 60 séances", "garch_vol": "volatilité conditionnelle GARCH(1,1)",
    "range_hl": "(High - Low) / Close", "ret_oc": "(Close - Open) / Open",
    "volume_z20": "z-score de log(1+Volume) sur 20 séances", "rsi_14": "RSI de Wilder, 14 séances",
    "macd_norm": "MACD / cours", "macd_signal": "signal MACD / cours",
    "bb_position": "position dans la bande de Bollinger sur 20 séances",
    "drawdown_252": "écart au plus haut de 252 séances", "wti_ret_1": "rendement du brut WTI, 1 séance",
    "wti_ret_5": "rendement du brut WTI, 5 séances", "spx_ret_1": "rendement du S&P 500, 1 séance",
    "vix_log": "log du VIX",
}


def lire_json(chemin):
    with open(chemin, encoding="utf-8") as f:
        return json.load(f)


def frameworks_disponibles():
    """Frameworks réellement installés. L'import du modèle reste paresseux."""
    dispo = []
    if importlib.util.find_spec("torch") is not None:
        dispo.append("PyTorch")
    if (importlib.util.find_spec("tensorflow") is not None
            and importlib.util.find_spec("keras") is not None):
        dispo.append("Keras / TensorFlow")
    return dispo


@st.cache_resource(show_spinner="Chargement du modèle Keras (.keras)...")
def charger_keras():
    from tensorflow import keras
    modele = keras.models.load_model(os.path.join(DOSSIER_KERAS, "lstm_xom.keras"), compile=False)
    scaler = joblib.load(os.path.join(DOSSIER_KERAS, "scaler.joblib"))
    return modele, scaler


@st.cache_resource(show_spinner="Chargement du modèle PyTorch (safetensors)...")
def charger_torch():
    import importlib.util
    import torch
    from safetensors.torch import load_file
    # chargement par chemin explicite, sous un nom unique : l'app CNN a aussi
    # un modele_pytorch.py, un `import modele_pytorch` classique les mélangerait.
    chemin_module = os.path.join(DOSSIER_TORCH, "modele_pytorch.py")
    spec = importlib.util.spec_from_file_location("modele_pytorch_xom", chemin_module)
    mp = importlib.util.module_from_spec(spec)
    sys.modules["modele_pytorch_xom"] = mp
    spec.loader.exec_module(mp)
    modele = mp.construire_modele() if hasattr(mp, "construire_modele") else mp.LSTMMultiSorties()
    modele.load_state_dict(load_file(os.path.join(DOSSIER_TORCH, "model.safetensors")))
    modele.eval()
    scaler = joblib.load(os.path.join(DOSSIER_KERAS, "scaler.joblib"))
    return modele, scaler


class PredicteurTorch:
    """Donne à lstm_xom.prevoir la même interface predict() que Keras."""

    def __init__(self, modele):
        self.modele = modele

    def predict(self, x, verbose=0):
        import torch
        self.modele.eval()
        with torch.no_grad():
            return self.modele(torch.from_numpy(np.asarray(x, dtype="float32"))).cpu().numpy()


def contexte_renomme(ctx_brut):
    return ctx_brut.rename(columns={"CL_F": "wti", "GSPC": "spx", "VIX": "vix"})


@st.cache_data(show_spinner="Préparation des 18 variables à partir des données du projet...", ttl=3600)
def df_depuis_local():
    statistiques = lire_json(os.path.join(DOSSIER_SORTIES, "statistiques.json"))
    xom = pd.read_csv(os.path.join(DOSSIER_DONNEES, "xom_ohlcv.csv"), index_col=0, parse_dates=True)
    ctx = contexte_renomme(m.lire_contextes(DOSSIER_DONNEES))
    df_inf = m.construire_variables_inference(xom, m.aligner_contextes(xom, ctx), statistiques)
    return df_inf, xom


@st.cache_data(show_spinner="Téléchargement Yahoo Finance (XOM + WTI, S&P 500, VIX)...", ttl=3600)
def df_depuis_yahoo():
    statistiques = lire_json(os.path.join(DOSSIER_SORTIES, "statistiques.json"))
    xom, _ = m.telecharger_yahoo("XOM")
    ctx_parts = {}
    for sym in m.TICKERS_CONTEXTE:
        d, _ = m.telecharger_yahoo(sym)
        ctx_parts[sym.replace("^", "").replace("=", "_")] = d["close"]
    ctx = contexte_renomme(pd.DataFrame(ctx_parts))
    df_inf = m.construire_variables_inference(xom, m.aligner_contextes(xom, ctx), statistiques)
    return df_inf, xom


@st.cache_data(show_spinner="Lecture du fichier CSV envoyé...", ttl=3600)
def df_depuis_csv(contenu):
    statistiques = lire_json(os.path.join(DOSSIER_SORTIES, "statistiques.json"))
    xom = pd.read_csv(io.BytesIO(contenu), index_col=0, parse_dates=True)
    manquantes = [c for c in ("open", "high", "low", "close", "volume") if c not in xom.columns]
    if manquantes:
        raise ValueError(f"colonnes manquantes dans le CSV : {manquantes} (attendu : date, open, high, low, close, volume)")
    xom = xom[["open", "high", "low", "close", "volume"]].sort_index()
    xom = xom[~xom.index.duplicated(keep="last")].dropna(subset=["open", "high", "low", "close"])
    # Le contexte (WTI, S&P 500, VIX) vient des données du projet. Pour les
    # séances après la fin de ces données, certaines variables n'ont pas de
    # valeur. On garde alors les dernières lignes qui peuvent être utilisées.
    ctx = contexte_renomme(m.lire_contextes(DOSSIER_DONNEES))
    df_inf = m.construire_variables_inference(xom, m.aligner_contextes(xom, ctx), statistiques)
    return df_inf, xom


def verdict_hors_champ(df_inf, ood):
    """Règle de outputs/ood_lstm.json, sur les variables brutes avant scaler/compare."""
    fen = df_inf[m.VARIABLES].tail(m.LOOKBACK)
    lignes = []
    nb_fort = 0
    for v in m.VARIABLES:
        bornes = ood["variables"][v]
        part = float(((fen[v] < bornes["q001"]) | (fen[v] > bornes["q999"])).mean())
        if part > ood["part_max"]:
            nb_fort += 1
        lignes.append({"variable": v, "part_hors_train": round(part, 3),
                       "min_fenetre": round(float(fen[v].min()), 5), "max_fenetre": round(float(fen[v].max()), 5),
                       "q001_train": bornes["q001"], "q999_train": bornes["q999"]})
    return nb_fort >= ood["nb_variables_min"], nb_fort, pd.DataFrame(lignes)


def sha256(chemin):
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for morceau in iter(lambda: f.read(1 << 20), b""):
            h.update(morceau)
    return h.hexdigest()


def afficher_page_lstm():
    st.markdown(
        """
        <style>
        .entete-page {
            background: linear-gradient(135deg, #1d3557 0%, #2f6690 100%);
            color: #ffffff;
            padding: 20px 26px;
            border-radius: 14px;
            margin-bottom: 16px;
            box-shadow: 0 6px 18px rgba(29, 53, 87, 0.22);
        }
        .entete-page h2 {
            margin: 0 0 8px 0;
            font-size: 1.45rem;
            line-height: 1.25;
            font-weight: 700;
            color: #ffffff;
        }
        .entete-page p {
            margin: 0;
            font-size: 0.98rem;
            line-height: 1.5;
            color: #e8eef4;
        }
        .entete-page .consigne {
            margin-top: 10px;
            font-size: 0.93rem;
            color: #ffffff;
        }
        </style>
        <div class="entete-page">
            <h2>Cours d'Exxon Mobil avec un LSTM</h2>
            <p>Je pars des 60 dernières séances. Je prévois les 20 séances qui suivent.
            Le modèle prend 18 variables en entrée.</p>
            <p class="consigne">Choisissez vos cours dans l'onglet Prévision sur 20 séances.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    frameworks = frameworks_disponibles()
    if not frameworks:
        st.error("Aucun framework installé. Ajoutez `torch` (ou `tensorflow-cpu` + `keras`) "
                 "dans requirements.txt, puis relancez l'application.")
        st.stop()
    framework = st.sidebar.radio("Version du modèle", frameworks)
    cle_fw = "Keras / TensorFlow" if framework.startswith("Keras") else "PyTorch"

    chemins_requis = [
        os.path.join(DOSSIER_KERAS, "scaler.joblib"),
        os.path.join(DOSSIER_KERAS, "config.json"),
        os.path.join(DOSSIER_SORTIES, "metriques.json"),
        os.path.join(DOSSIER_KERAS, "lstm_xom.keras") if cle_fw == "Keras / TensorFlow"
        else os.path.join(DOSSIER_TORCH, "model.safetensors"),
    ]
    manquants = [c for c in chemins_requis if not os.path.exists(c)]
    if manquants:
        st.error("Il manque des fichiers du modèle : "
                 + ", ".join(os.path.basename(c) for c in manquants)
                 + ". Lancez `python finaliser_modeles.py` dans le dossier Exxon Mobil.")
        st.stop()

    config = lire_json(os.path.join(DOSSIER_KERAS, "config.json"))
    metriques = lire_json(os.path.join(DOSSIER_SORTIES, "metriques.json"))
    echelle = np.array(config["echelle_cible"])

    if cle_fw == "Keras / TensorFlow":
        modele, scaler = charger_keras()
        modele_app = modele
        cle_met = "lstm"
        dossier_fw, dossier_fig = DOSSIER_KERAS, DOSSIER_SORTIES
    else:
        modele, scaler = charger_torch()
        modele_app = PredicteurTorch(modele)
        cle_met = "lstm_pytorch"
        dossier_fw, dossier_fig = DOSSIER_TORCH, DOSSIER_TORCH
    met_fw = metriques["test"][cle_met]
    dm_fw = metriques.get("diebold_mariano" if cle_fw == "Keras / TensorFlow" else "diebold_mariano_pytorch", {})

    with st.sidebar:
        st.subheader("Modèle chargé")
        st.write(f"**Dossier** : `{os.path.basename(dossier_fw)}`")
        st.write(f"**Architecture** : `{config['architecture'].get('variante', 'simple (PyTorch)')}`"
                 if cle_fw == "Keras / TensorFlow" else "**Architecture** : `simple`, LSTM 64")
        st.metric("MAE sur le test", f"{met_fw['mae_moyen']:.2f} $", f"RMSE : {met_fw['rmse_moyen']:.2f} $")
        st.metric("Direction à 20 séances", f"{met_fw['direction_20j']*100:.1f} %",
                  f"persistance : {metriques['test']['persistence']['direction_20j']*100:.1f} %")
        if "persistence" in dm_fw:
            st.write(f"**Test DM contre la persistance** : {dm_fw['persistence']['statistique']:+.2f}, "
                     f"p = {dm_fw['persistence']['p_value']:.4f}")
        st.caption("Test 2022 à 2026. Il n'a pas servi au choix. "
                   "Le choix a été fait en validation, 2019 à 2021.")

    onglet_prev, onglet_eval, onglet_stats, onglet_entr, onglet_fichiers = st.tabs(
        ["Prévision sur 20 séances", "Résultats sur le test", "Statistiques et données",
         "Entraînement", "Fichiers du modèle"])

    # ------------------------------------------------------------------ prévision
    with onglet_prev:
        source = st.radio("D'où viennent les cours ?",
                          ["Données du projet, au 30 novembre 2026",
                           "Cours Yahoo Finance",
                           "Mon fichier CSV"], horizontal=True)
        try:
            if source.startswith("Cours Yahoo"):
                df_inf, brut = df_depuis_yahoo()
            elif source.startswith("Mon fichier"):
                verse = st.file_uploader("Fichier CSV XOM : date, open, high, low, close, volume", type=["csv"])
                if verse is None:
                    st.info("Envoyez votre fichier CSV XOM.")
                    df_inf, brut = None, None
                else:
                    df_inf, brut = df_depuis_csv(verse.getvalue())
            else:
                df_inf, brut = df_depuis_local()
        except Exception as exc:
            st.error(f"Données inutilisables. {type(exc).__name__} : {exc}")
            df_inf, brut = None, None

        if df_inf is not None:
            if len(df_inf) < m.LOOKBACK:
                st.error(f"Il manque des séances. J'ai {len(df_inf)} séances. Il en faut {m.LOOKBACK}.")
            else:
                ood = lire_json(os.path.join(DOSSIER_SORTIES, "ood_lstm.json"))
                hors_champ, nb_fort, table_ood = verdict_hors_champ(df_inf, ood)
                date_origine = df_inf.index[-1]
                cours_origine = float(df_inf["close"].iloc[-1])
                vol_origine = float(df_inf[config["vol_reference"]].iloc[-1])

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Dernière séance", str(date_origine.date()))
                c2.metric("Cours de clôture", f"{cours_origine:.2f} $")
                c3.metric("Volatilité vol_20", f"{vol_origine:.4f}")
                c4.metric("Séances utilisées", f"{m.LOOKBACK}")
                if hors_champ:
                    st.error(f"**Les dernières données sortent de l'entraînement.** "
                             f"{nb_fort} variables sont en dehors de leurs bornes. "
                             f"Le seuil est à {ood['nb_variables_min']} variables. "
                             f"Je calcule quand même la prévision. Elle est moins fiable.")
                else:
                    st.success(f"Les dernières données restent dans les bornes de l'entraînement. "
                               f"{nb_fort} variable(s) en dehors, seuil à {ood['nb_variables_min']}.")

                pred = m.prevoir(df_inf, DOSSIER_KERAS, echelle, utiliser_residus=True,
                                 modele=modele_app, scaler=scaler, mode_cible=config["mode_cible"],
                                 vol_reference=config["vol_reference"])

                hist = brut["close"].tail(90)
                trace = pd.DataFrame(index=pd.DatetimeIndex(hist.index).union(pd.to_datetime(pred["date"])))
                trace["cours observé"] = hist
                trace.loc[pd.to_datetime(pred["date"]), "prévision"] = pred["prediction"].to_numpy()
                trace.loc[pd.to_datetime(pred["date"]), "borne basse 90 %"] = pred["borne_basse_90"].to_numpy()
                trace.loc[pd.to_datetime(pred["date"]), "borne haute 90 %"] = pred["borne_haute_90"].to_numpy()
                st.line_chart(trace)
                st.caption(f"Départ : {date_origine.date()}, avec {cle_fw}. "
                           "Les jours fériés de la Bourse ne sont pas retirés. "
                           "Le 25 décembre peut donc apparaître.")

                col_g, col_d = st.columns(2)
                with col_g:
                    st.metric("Dans 1 séance", f"{pred['prediction'].iloc[0]:.2f} $",
                              f"{pred['rendement_cumule'].iloc[0]*100:+.2f} %")
                    st.metric("Dans 20 séances", f"{pred['prediction'].iloc[-1]:.2f} $",
                              f"{pred['rendement_cumule'].iloc[-1]*100:+.2f} %")
                with col_d:
                    st.write(f"Bande 90 % à 20 séances : {pred['borne_basse_90'].iloc[-1]:.2f} $ "
                             f"à {pred['borne_haute_90'].iloc[-1]:.2f} $.")
                    st.write("Je l'ai calculée avec les erreurs de validation et de test.")
                pred_aff = pred.assign(date=pd.to_datetime(pred["date"]).dt.date)
                pred_aff = pred_aff[["jour", "date", "prediction", "borne_basse_90", "borne_haute_90", "rendement_cumule"]].copy()
                pred_aff["rendement_cumule"] = pred_aff["rendement_cumule"] * 100
                pred_aff = pred_aff.round(2)
                pred_aff = pred_aff.rename(columns={
                    "jour": "Jour", "date": "Date", "prediction": "Prévision $",
                    "borne_basse_90": "Borne basse 90 %", "borne_haute_90": "Borne haute 90 %",
                    "rendement_cumule": "Rendement cumulé %",
                })
                st.dataframe(pred_aff, hide_index=True, width="stretch")
                st.download_button("Télécharger le CSV", pred.to_csv(index=False).encode("utf-8"),
                                   file_name="prediction_20_jours.csv", mime="text/csv")

                with st.expander("Voir les variables hors bornes"):
                    table_ood_aff = table_ood.rename(columns={
                        "variable": "Variable", "part_hors_train": "Part hors entraînement",
                        "min_fenetre": "Minimum sur la fenêtre", "max_fenetre": "Maximum sur la fenêtre",
                        "q001_train": "Borne basse entraînement", "q999_train": "Borne haute entraînement",
                    })
                    st.dataframe(table_ood_aff, hide_index=True, width="stretch")

                chemin_fig_prev = os.path.join(dossier_fig, "figures", "07_prevision_20_jours.png") \
                    if cle_fw == "Keras / TensorFlow" else os.path.join(DOSSIER_TORCH, "figures", "05_prevision_20_jours.png")
                if os.path.exists(chemin_fig_prev):
                    with st.expander("Voir la figure de la prévision du projet"):
                        st.image(chemin_fig_prev, width="stretch")

        chemin_verif = os.path.join(DOSSIER_SORTIES, "verification_yahoo.csv")
        if os.path.exists(chemin_verif):
            st.subheader("Contrôle avec les cours Yahoo")
            st.caption("Je compare la prévision du projet, départ au 30 novembre 2026, "
                       "avec les clôtures Yahoo du 5 décembre 2026.")
            verif = pd.read_csv(chemin_verif)
            verif_aff = verif.rename(columns={
                "jour": "Jour", "date_seance_reelle": "Date réelle",
                "date_calendaire_prevue_bdate": "Date prévue",
                "reel_yahoo_close": "Cours réel $", "prediction_keras": "Prévision Keras $",
                "prediction_torch": "Prévision PyTorch $", "erreur_keras_usd": "Erreur Keras $",
                "erreur_torch_usd": "Erreur PyTorch $",
                "borne_basse_90_keras": "Borne basse Keras", "borne_haute_90_keras": "Borne haute Keras",
                "dans_bande_90_keras": "Dans la bande 90 %",
            })
            st.dataframe(verif_aff.round(2), hide_index=True, width="stretch")
            if len(verif):
                st.write(f"Erreur moyenne sur les séances déjà passées. "
                         f"Keras : {verif['erreur_keras_usd'].abs().mean():.2f} $. "
                         f"PyTorch : {verif['erreur_torch_usd'].abs().mean():.2f} $. "
                         f"Cours réel dans la bande Keras : {int(verif['dans_bande_90_keras'].sum())} sur {len(verif)}.")

    # ------------------------------------------------------------------ évaluation
    with onglet_eval:
        st.subheader(f"Test 2022 à 2026, avec {cle_fw}")
        st.caption("Je n'ai pas utilisé ce test pour régler le modèle.")
        lignes = []
        for nom, cle in [("Persistance", "persistence"),
                         ("Moyenne d'entraînement", "moyenne_entrainement"),
                         ("Ridge", "ridge"),
                         ("LSTM Keras", "lstm"), ("LSTM PyTorch", "lstm_pytorch")]:
            v = metriques["test"][cle]
            lignes.append({"Modèle": nom, "MAE $": round(v["mae_moyen"], 2), "RMSE $": round(v["rmse_moyen"], 2),
                           "MAPE %": round(v["mape_moyen"], 2), "Direction 20 jours %": round(v["direction_20j"] * 100, 1),
                           "Biais $": round(v["biais_moyen"], 2)})
        st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")
        st.caption("Les erreurs sont en dollars. "
                   "Le 5 décembre 2026, j'ai corrigé un calcul qui comptait les rendements deux fois. "
                   "Les anciens chiffres sont dans metriques_avant_correction_2026-12-05.json.")

        horizon = pd.DataFrame({"Séance": range(1, 21),
                                "RMSE du LSTM": met_fw["rmse_par_horizon"],
                                "RMSE de la persistance": metriques["test"]["persistence"]["rmse_par_horizon"],
                                "MAE du LSTM": met_fw["mae_par_horizon"]})
        st.line_chart(horizon.set_index("Séance")[["RMSE du LSTM", "RMSE de la persistance"]])
        with st.expander("Voir le tableau par séance"):
            st.dataframe(horizon.round(2), hide_index=True, width="stretch")

        if dm_fw:
            noms_dm = {"persistence": "Persistance", "moyenne_entrainement": "Moyenne d'entraînement", "ridge": "Ridge"}
            st.subheader("Comparaison avec les autres méthodes")
            st.dataframe(pd.DataFrame(
                [{"Comparée à": noms_dm.get(k, k), "Statistique DM": round(v["statistique"], 3),
                  "p-value": round(v["p_value"], 4)} for k, v in dm_fw.items()]),
                hide_index=True, width="stretch")
            st.caption("Les erreurs à 20 jours se recouvrent. La variance est corrigée pour ça. "
                       "Une petite p-value veut dire que l'écart est probablement réel.")
        regimes = metriques.get("par_regime" if cle_fw == "Keras / TensorFlow" else "par_regime_pytorch", {})
        if regimes:
            st.dataframe(pd.DataFrame(
                [{"Période": nom, "MAE $": round(v["mae_moyen"], 2), "RMSE $": round(v["rmse_moyen"], 2),
                  "Direction 20 jours %": round(v["direction_20j"] * 100, 1), "Biais $": round(v["biais_moyen"], 2)}
                 for nom, v in regimes.items()]), hide_index=True, width="stretch")
            st.caption(f"Période agitée : vol_20 au-dessus de "
                       f"{metriques.get('seuil_volatilité_turbulente', 0):.4f}. "
                       "C'est le 75e centile de l'entraînement.")
        chemin_fig_eval = os.path.join(DOSSIER_SORTIES, "figures", "05_evaluation_test.png") \
            if cle_fw == "Keras / TensorFlow" else os.path.join(DOSSIER_TORCH, "figures", "02_evaluation_test.png")
        if os.path.exists(chemin_fig_eval):
            st.image(chemin_fig_eval, caption="Résultats sur le jeu de test", width="stretch")
        chemin_fig_reg = os.path.join(DOSSIER_SORTIES, "figures", "06_erreurs_par_regime.png") \
            if cle_fw == "Keras / TensorFlow" else os.path.join(DOSSIER_TORCH, "figures", "03_regimes.png")
        if os.path.exists(chemin_fig_reg):
            st.image(chemin_fig_reg, caption="Erreurs par régime de volatilité", width="stretch")

    # ------------------------------------------------------------------ statistiques
    with onglet_stats:
        stats = lire_json(os.path.join(DOSSIER_SORTIES, "statistiques.json"))
        st.subheader("Statistiques sur le cours XOM")
        st.write(f"**Cours en logarithme.** Test ADF : {stats['adf_log_prix']['statistique']:.2f}, "
                 f"p = {stats['adf_log_prix']['p_value_approchee']:.3f}. "
                 "Je ne rejette pas la racine unitaire. Le cours n'est pas stationnaire.")
        st.write(f"**Rendements.** Test ADF : {stats['adf_rendements']['statistique']:.1f}. "
                 "Ils sont stationnaires.")
        st.write(f"**Rendements au carré.** Q de Ljung-Box : {stats['ljung_box_rendements_carre']['statistique_Q']:.0f}. "
                 "Les périodes calmes et agitées se suivent.")
        st.write(f"**Distribution.** Asymétrie : {stats['skew']:.2f}. Kurtosis : {stats['kurtosis']:.1f}. "
                 "Les gros écarts sont fréquents. J'ai pris la perte de Huber.")
        st.write(f"**Plus forte baisse.** {stats['drawdown_min']*100:.1f} % le {stats['drawdown_date']}.")
        g = stats["garch"]
        st.write(f"**GARCH(1,1), 2000 à 2018.** Alpha : {g['alpha']:.3f}. "
                 f"Bêta : {g['beta']:.3f}. Somme : {g['alpha'] + g['beta']:.3f}.")
        corr = stats.get("correlations_contexte", {}).get("xom", {})
        if corr:
            st.write(f"**Liens avec XOM.** WTI : {corr.get('wti', 0):.2f}. "
                     f"S&P 500 : {corr.get('spx', 0):.2f}. VIX : {corr.get('vix', 0):.2f}.")

        manifest = pd.read_csv(os.path.join(DOSSIER_SORTIES, "split_manifest.csv"))
        manifest = manifest.rename(columns={
            "periode": "Période", "debut": "Début", "fin": "Fin",
            "lignes": "Lignes", "fenetres": "Fenêtres",
        })
        st.dataframe(manifest, hide_index=True, width="stretch")
        st.caption("Je découpe par date. Je ne mélange pas les périodes. "
                   "Scaler et GARCH viennent de l'entraînement seulement.")
        st.dataframe(pd.DataFrame({"Variable": m.VARIABLES,
                                   "Calcul": [FORMULES[v] for v in m.VARIABLES]}),
                     hide_index=True, width="stretch")
        st.caption("Les 18 variables du modèle. "
                   "Chaque variable utilise les données jusqu'à sa date, pas après.")
        for nom_fichier, titre in [("01_prix_rendements_drawdown.png", "Prix, rendements, drawdown"),
                                   ("02_acf_rendements.png", "Autocorrélations des rendements"),
                                   ("03_contexte_petrole_vix.png", "Contexte : WTI, S&P 500, VIX")]:
            chemin_img = os.path.join(DOSSIER_SORTIES, "figures", nom_fichier)
            if os.path.exists(chemin_img):
                st.image(chemin_img, caption=titre, width="stretch")

    # ------------------------------------------------------------------ entraînement
    with onglet_entr:
        st.subheader("Perte pendant l'entraînement")
        chemin_journal = os.path.join(DOSSIER_SORTIES, "journal_entrainement.csv")
        if os.path.exists(chemin_journal):
            journal = pd.read_csv(chemin_journal)
            piv = journal.pivot(index="epoque", columns="variante", values="val_loss")
            st.line_chart(piv)
            st.caption("Perte de Huber en validation. "
                       "Version simple et version empilée, avec Keras.")
        chemin_hist_torch = os.path.join(DOSSIER_TORCH, "historique.csv")
        if os.path.exists(chemin_hist_torch):
            hist_t = pd.read_csv(chemin_hist_torch).set_index("epoque")
            st.line_chart(hist_t[["loss", "val_loss"]])
            st.caption("Perte de Huber avec PyTorch.")
        chemin_fig_entr = os.path.join(DOSSIER_SORTIES, "figures", "04_courbes_entrainement.png")
        if os.path.exists(chemin_fig_entr):
            st.image(chemin_fig_entr, caption="Courbes avec Keras", width="stretch")

        st.subheader("Validation par fenêtres qui avancent")
        st.write("La fenêtre avance dans le temps. "
                 "Je laisse 20 séances entre l'entraînement et le test de chaque pli.")
        for titre, cle in [("Keras", "validation_glissante"), ("PyTorch", "validation_glissante_pytorch")]:
            plis = metriques.get(cle, [])
            if plis:
                st.write(f"Résultats avec {titre}")
                plis_df = pd.DataFrame(plis).rename(columns={
                    "pli": "Pli", "debut": "Début", "fin": "Fin", "origines": "Origines",
                    "mae": "MAE $", "rmse": "RMSE $", "direction": "Direction %",
                    "meilleure_epoque": "Meilleure époque", "val_loss": "Perte en validation",
                })
                if "Direction %" in plis_df.columns:
                    plis_df["Direction %"] = (plis_df["Direction %"] * 100).round(1)
                st.dataframe(plis_df, hide_index=True, width="stretch")
                st.caption("Je regarde la moyenne. Je regarde aussi si les plis se ressemblent.")

        st.subheader("Quelles variables comptent le plus. Test avec PyTorch")
        chemin_occl = os.path.join(DOSSIER_TORCH, "occlusion_variables.csv")
        if os.path.exists(chemin_occl):
            occl = pd.read_csv(chemin_occl).rename(columns={"variable": "Variable", "importance": "Changement"})
            st.dataframe(occl, hide_index=True, width="stretch")
            st.caption("Je mets une variable à zéro. Je regarde la prévision. "
                       "Un gros changement veut dire que la variable compte ici. "
                       "Les variables sont liées. Ce n'est pas une cause.")
        chemin_fig_occl = os.path.join(DOSSIER_TORCH, "figures", "04_occlusion.png")
        if os.path.exists(chemin_fig_occl):
            st.image(chemin_fig_occl, caption="Résultat du test, variable par variable", width="stretch")

    # ------------------------------------------------------------------ fichiers
    with onglet_fichiers:
        st.subheader("Fichiers du modèle")
        st.write("Le modèle est sauvegardé en deux versions.")
        for titre, dossier in [("Keras / TensorFlow", DOSSIER_KERAS), ("PyTorch", DOSSIER_TORCH)]:
            st.write(f"**{titre}** : `{os.path.relpath(dossier, BASE)}`")
            fichiers = []
            for nom in sorted(os.listdir(dossier)):
                chemin = os.path.join(dossier, nom)
                if os.path.isfile(chemin):
                    fichiers.append({"Fichier": nom, "Octets": os.path.getsize(chemin)})
            st.dataframe(pd.DataFrame(fichiers), hide_index=True, width="stretch")
        meta_k = lire_json(os.path.join(DOSSIER_KERAS, "metadata.json"))
        onnx_k = "oui" if meta_k.get('export_onnx', {}).get('present') else "non"
        st.write(f"ONNX avec Keras : {onnx_k}. "
                 f"Écart maximal : {meta_k.get('export_onnx', {}).get('ecart_max_keras_onnx')}.")
        chemin_meta_t = os.path.join(DOSSIER_TORCH, "metadata.json")
        if os.path.exists(chemin_meta_t):
            meta_t = lire_json(chemin_meta_t)
            onnx_t = "oui" if meta_t.get('export_onnx', {}).get('present') else "non"
            st.write(f"ONNX avec PyTorch : {onnx_t}. "
                     f"Écart maximal : {meta_t.get('export_onnx', {}).get('ecart_max')}.")
        if st.button("Vérifier les empreintes SHA-256 des fichiers"):
            def verifier_empreintes(etiq, dossier, meta):
                for entree in meta.get("fichiers", []):
                    if entree["fichier"] == "metadata.json":
                        continue  # l'empreinte d'un fichier ne peut pas être calculée sur le fichier qui la contient
                    chemin = os.path.join(dossier, entree["fichier"])
                    if not os.path.exists(chemin):
                        st.write(f"ABSENT (non versionné) : {etiq}/{entree['fichier']}")
                    elif sha256(chemin) == entree["sha256"]:
                        st.write(f"OK : {etiq}/{entree['fichier']}")
                    else:
                        st.write(f"ÉCHEC : {etiq}/{entree['fichier']}")

            verifier_empreintes("Keras", DOSSIER_KERAS, meta_k)
            chemin_meta_t2 = os.path.join(DOSSIER_TORCH, "metadata.json")
            if os.path.exists(chemin_meta_t2):
                verifier_empreintes("PyTorch", DOSSIER_TORCH, lire_json(chemin_meta_t2))
        st.caption("Pour refaire les fichiers : `python finaliser_modeles.py`. "
                   "Pour les contrôler sans réentraîner : `python verifier_artefacts.py`. "
                   "Je garde les 18 variables dans l'ordre de config.json.")

    st.caption("Les données sont rangées par date. "
               "Scaler et GARCH viennent de l'entraînement seulement. "
               "Le test n'a servi qu'une fois, à la fin. "
               "Ce n'est pas un conseil d'achat.")


if __name__ == "__main__":
    st.set_page_config(page_title="Prévision du cours d'Exxon Mobil (LSTM)", layout="wide")
    afficher_page_lstm()
