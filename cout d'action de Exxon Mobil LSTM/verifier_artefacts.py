# -*- coding: utf-8 -*-
"""Vérification indépendante des artefacts LSTM XOM, après finaliser_modeles.py.

Ne réentraîne rien : recharge les paquets Keras et PyTorch depuis les seuls
fichiers sauvegardés, rejoue les deux prévisions à 20 jours, compare aux CSV
écrits, contrôle les ONNX, les empreintes et l'ordre de grandeur des métriques
corrigées (une MAE moyenne à ~39 $ ou une borne haute à 1 096 $ signalerait
que l'ancien double cumul est revenu). Sortie : lignes OK / ÉCHEC.

Lancement, depuis ce dossier :
    python verifier_artefacts.py
"""
import hashlib
import importlib.util
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BASE = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE)
sys.path.insert(0, BASE)

import joblib
import numpy as np
import pandas as pd

import lstm_xom as m

OK = True


def controle(nom, condition, detail=""):
    global OK
    if not condition:
        OK = False
    print(f"[{'OK  ' if condition else 'ÉCHEC'}] {nom} {detail}", flush=True)


def sha256(chemin):
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for morceau in iter(lambda: f.read(1 << 20), b""):
            h.update(morceau)
    return h.hexdigest()


attendus = [
    "donnees/xom_ohlcv.csv", "donnees/contextes_ohlcv.csv", "donnees/provenance.json",
    "donnees/xom_features.csv", "outputs/fenetres.npz", "outputs/config_cible.json",
    "outputs/statistiques.json", "outputs/metriques.json", "outputs/prediction_20_jours.csv",
    "outputs/rapport_prediction_20_jours.md", "outputs/residus_predictions.npz",
    "outputs/ood_lstm.json", "outputs/verification_yahoo.json", "outputs/verification_yahoo.csv",
    "outputs/journal_entrainement.csv", "outputs/validation_glissante.csv",
    "outputs/modele_final/lstm_xom.keras", "outputs/modele_final/lstm_xom.onnx",
    "outputs/modele_final/model.weights.h5", "outputs/modele_final/scaler.joblib",
    "outputs/modele_final/config.json", "outputs/modele_final/metadata.json",
    "outputs/pytorch/model.safetensors", "outputs/pytorch/model_state_dict.pt",
    "outputs/pytorch/lstm_xom_torch.onnx", "outputs/pytorch/config.json",
    "outputs/pytorch/metadata.json", "outputs/pytorch/modele_pytorch.py",
    "outputs/pytorch/README.md", "outputs/pytorch/prediction_20_jours.csv",
    "outputs/pytorch/validation_glissante.csv", "outputs/pytorch/historique.csv",
    "outputs/pytorch/occlusion_variables.csv",
    "outputs/figures/05_evaluation_test.png", "outputs/figures/07_prevision_20_jours.png",
    "outputs/pytorch/figures/05_prevision_20_jours.png",
    "application_streamlit.py", "application_exemple.py", "finaliser_modeles.py",
]
for chemin in attendus:
    controle(f"présence {chemin}", os.path.exists(chemin))

if not OK:
    print("\nDes fichiers manquent, vérification arrêtée.")
    sys.exit(1)

config = json.load(open("outputs/modele_final/config.json", encoding="utf-8"))
controle("18 variables, lookback 60, horizon 20",
         len(config["variables"]) == 18 and config["variables"] == m.VARIABLES
         and config["lookback"] == 60 and config["horizon"] == 20)

scaler = joblib.load("outputs/modele_final/scaler.joblib")
controle("scaler = config (centre/échelle)",
         np.abs(scaler.center_ - np.array(config["preprocessing"]["scaler"]["centre"])).max() < 1e-12
         and np.abs(scaler.scale_ - np.array(config["preprocessing"]["scaler"]["echelle"])).max() < 1e-12)

# empreintes déclarées (metadata.json ne peut pas contenir sa propre empreinte)
for etiq, dossier in (("Keras", "outputs/modele_final"), ("PyTorch", "outputs/pytorch")):
    meta = json.load(open(os.path.join(dossier, "metadata.json"), encoding="utf-8"))
    for entree in meta.get("fichiers", []):
        if entree["fichier"] == "metadata.json":
            continue
        chemin = os.path.join(dossier, entree["fichier"])
        controle(f"sha256 {etiq}/{entree['fichier']}",
                 os.path.exists(chemin) and sha256(chemin) == entree["sha256"])

# fenêtre d'inférence depuis les seuls CSV locaux
statistiques = json.load(open("outputs/statistiques.json", encoding="utf-8"))
xom = pd.read_csv("donnees/xom_ohlcv.csv", index_col=0, parse_dates=True)
df_inf = m.construire_variables_inference(xom, m.aligner_contextes(xom, m.lire_contextes("donnees")), statistiques)
echelle = np.array(config["echelle_cible"])
controle("fenêtre d'inférence construite", len(df_inf) >= 60,
         f"dernière séance {df_inf.index[-1].date()}, close {float(df_inf['close'].iloc[-1]):.2f} $")

# --- rejeu Keras depuis les fichiers seuls
pred_k = m.prevoir(df_inf, "outputs/modele_final", echelle, utiliser_residus=True,
                   mode_cible=config["mode_cible"], vol_reference=config["vol_reference"])
csv_k = pd.read_csv("outputs/prediction_20_jours.csv")
ecart = np.abs(pred_k["prediction"].to_numpy() - csv_k["prediction"].to_numpy()).max()
controle("prévision rejouée = CSV (Keras)", ecart < 1e-3, f"écart max {ecart:.2e} $")

# --- rejeu PyTorch depuis les seuls safetensors
import torch
from safetensors.torch import load_file
spec = importlib.util.spec_from_file_location("modele_pytorch_verif", "outputs/pytorch/modele_pytorch.py")
mp = importlib.util.module_from_spec(spec)
sys.modules["modele_pytorch_verif"] = mp
spec.loader.exec_module(mp)
modele_t = mp.LSTMMultiSorties()
cles = load_file("outputs/pytorch/model.safetensors")
controle("safetensors : clés lstm/dense/tete",
         all(any(k.startswith(p) for k in cles) for p in ("lstm.", "dense.", "tete.")),
         ", ".join(sorted(cles)))
modele_t.load_state_dict(cles)
modele_t.eval()


class PredicteurTorch:
    def predict(self, x, verbose=0):
        with torch.no_grad():
            return modele_t(torch.from_numpy(np.asarray(x, dtype="float32"))).cpu().numpy()


pred_t = m.prevoir(df_inf, "outputs/modele_final", echelle, utiliser_residus=True,
                   modele=PredicteurTorch(), scaler=scaler,
                   mode_cible=config["mode_cible"], vol_reference=config["vol_reference"])
csv_t = pd.read_csv("outputs/pytorch/prediction_20_jours.csv")
ecart_t = np.abs(pred_t["prediction"].to_numpy() - csv_t["prediction"].to_numpy()).max()
controle("prévision rejouée = CSV (PyTorch)", ecart_t < 1e-3, f"écart max {ecart_t:.2e} $")
controle("Keras et PyTorch restent proches (J20)",
         abs(float(pred_k["prediction"].iloc[-1]) - float(pred_t["prediction"].iloc[-1])) < 15,
         f"Keras {pred_k['prediction'].iloc[-1]:.2f} $ / PyTorch {pred_t['prediction'].iloc[-1]:.2f} $")

# --- bandes : ordre de grandeur (l'ancien bogue donnait 25 $ à 1 096 $)
largeur20 = float(csv_k["borne_haute_90"].iloc[-1] - csv_k["borne_basse_90"].iloc[-1])
controle("bande J20 ni absurde ni inversée",
         bool(((csv_k["borne_basse_90"] < csv_k["prediction"]) & (csv_k["prediction"] < csv_k["borne_haute_90"])).all())
         and largeur20 < 80,
         f"largeur J20 {largeur20:.1f} $")
residus = np.load("outputs/residus_predictions.npz")
controle("résidus : quantiles dans des unités vol plausibles",
         float(np.abs(residus["p95"]).max()) < 10 and float(np.abs(residus["p05"]).max()) < 10,
         f"p95 h20={residus['p95'][-1]:.2f}, p05 h20={residus['p05'][-1]:.2f}")

# --- parité ONNX des deux frameworks
import onnxruntime as ort
from tensorflow import keras
fenetre = m.dernier_fenetre(df_inf, scaler)
modele_k = keras.models.load_model("outputs/modele_final/lstm_xom.keras", compile=False)
sess_k = ort.InferenceSession("outputs/modele_final/lstm_xom.onnx", providers=["CPUExecutionProvider"])
ecart_onnx_k = float(np.max(np.abs(sess_k.run(None, {"fenetre": fenetre})[0] - modele_k.predict(fenetre, verbose=0))))
controle("parité ONNX/Keras", ecart_onnx_k < 1e-4, f"écart max {ecart_onnx_k:.2e}")
sess_t = ort.InferenceSession("outputs/pytorch/lstm_xom_torch.onnx", providers=["CPUExecutionProvider"])
nom_entree = sess_t.get_inputs()[0].name
ecart_onnx_t = float(np.max(np.abs(sess_t.run(None, {nom_entree: fenetre})[0] - PredicteurTorch().predict(fenetre))))
controle("parité ONNX/PyTorch", ecart_onnx_t < 1e-4, f"écart max {ecart_onnx_t:.2e} (entrée {nom_entree})")

# --- métriques : présence et ordre de grandeur corrigé
metriques = json.load(open("outputs/metriques.json", encoding="utf-8"))
for nom in ("persistence", "moyenne_entrainement", "ridge", "lstm", "lstm_pytorch"):
    controle(f"métriques test présentes : {nom}", nom in metriques.get("test", {}))
for cle in ("lstm", "lstm_pytorch"):
    v = metriques["test"][cle]
    controle(f"{cle} : MAE moyenne corrigée plausible",
             v["mae_moyen"] < 15 and v["rmse_par_horizon"][-1] < 30 and v["mape_moyen"] < 20,
             f"MAE {v['mae_moyen']:.2f} $, RMSE h20 {v['rmse_par_horizon'][-1]:.2f} $, MAPE {v['mape_moyen']:.2f} %")
controle("test de Diebold-Mariano présent (Keras et PyTorch)",
         bool(metriques.get("diebold_mariano")) and bool(metriques.get("diebold_mariano_pytorch")))
controle("plis glissants présents (Keras et PyTorch)",
         len(metriques.get("validation_glissante", [])) == 2 and len(metriques.get("validation_glissante_pytorch", [])) == 2)

# --- Yahoo : confrontation écrite à la finalisation
verif = json.load(open("outputs/verification_yahoo.json", encoding="utf-8"))
yj = verif.get("yahoo_frais", {})
controle("Yahoo : recouvrement local/frais sans écart de clôture",
         yj.get("ecart_close_max_usd", 1) < 0.005 and yj.get("nb_ecarts_close_superieurs_a_0_005_usd", 9) == 0,
         f"écart close max {yj.get('ecart_close_max_usd')}, {yj.get('dates_communes')} dates communes")
jours = verif.get("jours_deja_passes", {})
controle("Yahoo : jours de la prévision déjà passés confrontés au réel",
         jours.get("nb_seances_concernees", 0) >= 1,
         f"{jours.get('nb_seances_concernees')} séance(s), MAE Keras {jours.get('mae_keras_usd')}, "
         f"MAE PyTorch {jours.get('mae_torch_usd')}, MAE persistance {jours.get('mae_persistance_usd')}")

ood = json.load(open("outputs/ood_lstm.json", encoding="utf-8"))
controle("seuils hors champ : 18 variables", len(ood.get("variables", {})) == 18)

print("\nPrévision à 20 jours (Keras, modèle final) :")
print(csv_k[["jour", "date", "prediction", "borne_basse_90", "borne_haute_90"]].round(2).to_string(index=False))
print("\nRésultat global :", "TOUT EST OK" if OK else "ÉCHECS À CORRIGER")
sys.exit(0 if OK else 1)
