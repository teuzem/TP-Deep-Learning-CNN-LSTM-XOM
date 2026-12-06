# -*- coding: utf-8 -*-
"""Finalisation du LSTM XOM : réentraînement propre Keras + PyTorch, sauvegarde
native de chaque framework, métriques corrigées, vérification Yahoo du 2026-12-05.

Pourquoi ce script existe : le 2026-12-05, en revérifiant le projet, on a
trouvé deux trous.
  1. La reconstruction des prix cumulait deux fois les rendements
     (la cible est déjà « cumulée depuis t » par horizon). Toutes les
     métriques en dollars et les bandes étaient gonflées. Corrigé dans
     lstm_xom.py (trajectoires_prix, quantiles_residus, prevoir).
  2. Le notebook PyTorch s'arrêtait avant la sauvegarde : outputs/pytorch/
     ne contenait ni poids, ni ONNX, ni metadata. On refait les deux
     entraînements avec le même protocole que les notebooks 02 et 03
     (choix sur la validation, test mesuré une fois, modèle final
     réentraîné sur tout avec le nombre d'époques retenu), et on sauvegarde
     au format natif de chaque framework, puis on recharge pour contrôler.

Lancement, depuis ce dossier :
    python finaliser_modeles.py
"""
import copy
import hashlib
import json
import os
import shutil
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

sys.path.insert(0, os.getcwd())
import lstm_xom as m

T0 = time.time()


def horloge(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def sha256(chemin):
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for morceau in iter(lambda: f.read(1 << 20), b""):
            h.update(morceau)
    return h.hexdigest()


DOSSIER_DONNEES = "donnees"
DOSSIER_SORTIES = "outputs"
DOSSIER_KERAS = os.path.join(DOSSIER_SORTIES, "modele_final")
DOSSIER_TORCH = os.path.join(DOSSIER_SORTIES, "pytorch")
os.makedirs(os.path.join(DOSSIER_SORTIES, "checkpoints"), exist_ok=True)
os.makedirs(os.path.join(DOSSIER_TORCH, "figures"), exist_ok=True)
os.makedirs(os.path.join(DOSSIER_SORTIES, "figures"), exist_ok=True)

# --- anciennes sorties fautives gardées en trace, pas écrasées sans souvenir
for ancien, copie in [
    ("outputs/prediction_20_jours.csv", "outputs/prediction_20_jours_avant_correction_2026-12-05.csv"),
    ("outputs/metriques.json", "outputs/metriques_avant_correction_2026-12-05.json"),
    ("outputs/pytorch/prediction_20_jours.csv", "outputs/pytorch/prediction_20_jours_avant_correction_2026-12-05.csv"),
    ("outputs/residus_predictions.npz", "outputs/residus_predictions_avant_correction_2026-12-05.npz"),
]:
    if os.path.exists(ancien) and not os.path.exists(copie):
        shutil.copyfile(ancien, copie)
        horloge(f"copie de l'ancien {ancien} -> {copie}")

# --- données déjà préparées par le notebook 01 (inchangées)
z = np.load(os.path.join(DOSSIER_SORTIES, "fenetres.npz"))
config_cible = json.load(open(os.path.join(DOSSIER_SORTIES, "config_cible.json"), encoding="utf-8"))
lots = {nom: {"X": z[f"X_{nom}"], "y": z[f"y_{nom}"], "dates": z[f"dates_{nom}"], "sigma": z[f"sigma_{nom}"]}
        for nom in m.BORNES}
echelle = np.array(config_cible["echelle_cible"])
mode_cible = config_cible["mode"]
vol_reference = config_cible["vol_reference"]
statistiques = json.load(open(os.path.join(DOSSIER_SORTIES, "statistiques.json"), encoding="utf-8"))
provenance = json.load(open(os.path.join(DOSSIER_DONNEES, "provenance.json"), encoding="utf-8"))
df = pd.read_csv(os.path.join(DOSSIER_DONNEES, "xom_features.csv"), index_col=0, parse_dates=True)
X_train, y_train = lots["entrainement"]["X"], lots["entrainement"]["y"]
X_val, y_val = lots["validation"]["X"], lots["validation"]["y"]
X_test, y_test = lots["test"]["X"], lots["test"]["y"]
horloge(f"fenêtres : train {X_train.shape} val {X_val.shape} test {X_test.shape}")

# scaler reconstruit depuis statistiques.json (même méthode que le notebook 02)
scaler = RobustScaler().fit(np.zeros((2, len(m.VARIABLES))))
scaler.center_ = np.array(statistiques["scaler"]["centre"], dtype="float64")
scaler.scale_ = np.array(statistiques["scaler"]["echelle"], dtype="float64")

sigma_test = lots["test"]["sigma"]
dates_test = pd.to_datetime(lots["test"]["dates"])
cours_depart_test = df.loc[dates_test, "close"].to_numpy()
Y_test_brut = m.inverser_sortie(y_test, sigma_test, echelle, mode_cible)
Y_train_brut = m.inverser_sortie(y_train, lots["entrainement"]["sigma"], echelle, mode_cible)
bases = m.construire_bases(X_test.reshape(len(X_test), -1), X_train.reshape(len(X_train), -1),
                           y_train, Y_train_brut, sigma_test, echelle, mode_cible)
vol_train = df.loc[pd.to_datetime(lots["entrainement"]["dates"]), "vol_20"]
seuil_turbulent = float(vol_train.quantile(0.75))
masque_turbulent = df.loc[dates_test, "vol_20"].to_numpy() > seuil_turbulent
prix_reels_test = m.trajectoires_prix(cours_depart_test, Y_test_brut)


def tableau(metriques_dict, cle):
    return {nom: {"mae_moyen": round(v["mae_moyen"], 3), "rmse_moyen": round(v["rmse_moyen"], 3),
                  "mape_moyen": round(v["mape_moyen"], 2),
                  "direction_20j": round(v["direction_20j"] * 100, 1)}
            for nom, v in metriques_dict.items()}


def regimes_de(Y_pred_brut):
    prix = m.trajectoires_prix(cours_depart_test, Y_pred_brut)
    out = {}
    for nom, masque in (("calme", ~masque_turbulent), ("turbulent", masque_turbulent)):
        out[nom] = m.metriques_horizon(prix_reels_test[masque], prix[masque], cours_depart_test[masque])
    return out


def dm_depuis(Y_pred_brut, cle_predictions):
    prix_pred = m.trajectoires_prix(cours_depart_test, Y_pred_brut)
    err_lstm = prix_pred[:, -1] - prix_reels_test[:, -1]
    out = {}
    for adversaire in ("persistence", "ridge"):
        prix_adv = m.trajectoires_prix(cours_depart_test, cle_predictions[adversaire])
        out[adversaire] = m.diebold_mariano(err_lstm, prix_adv[:, -1] - prix_reels_test[:, -1], m.HORIZON)
    return out


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"figure.figsize": (12, 5), "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 110})

# ======================================================================
# 1. Keras : sélection sur validation, test, plis glissants, final, sauvegarde
# ======================================================================
from tensorflow import keras

horloge("Keras : entraînement simple + empilée (choix sur val_loss)")
historiques = {}
for variante in ("simple", "empilee"):
    modele_v = m.construire_modele(m.LOOKBACK, len(m.VARIABLES), m.HORIZON, variante)
    chemin = os.path.join(DOSSIER_SORTIES, "checkpoints", f"meilleur_{variante}.weights.h5")
    hist = modele_v.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=45, batch_size=64,
                        shuffle=False, callbacks=m.callbacks_entrainement(chemin, patience=10), verbose=0)
    meilleure = int(np.argmin(hist.history["val_loss"])) + 1
    historiques[variante] = {"historique": hist.history, "modele": modele_v, "meilleure_epoque": meilleure}
    horloge(f"  {variante}: meilleure époque {meilleure}, val_loss {hist.history['val_loss'][meilleure-1]:.4f}, "
            f"{len(hist.history['loss'])} époques jouées")

lignes_journal = []
for variante, paquet in historiques.items():
    h = paquet["historique"]
    for e in range(len(h["loss"])):
        lignes_journal.append({"variante": variante, "epoque": e + 1, "loss": h["loss"][e],
                               "val_loss": h["val_loss"][e], "mae": h["mae"][e], "val_mae": h["val_mae"][e]})
pd.DataFrame(lignes_journal).to_csv(os.path.join(DOSSIER_SORTIES, "journal_entrainement.csv"), index=False)

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for variante, paquet in historiques.items():
    h = paquet["historique"]
    ax[0].plot(h["loss"], label=variante + " train"); ax[0].plot(h["val_loss"], "--", label=variante + " val")
    ax[1].plot(h["mae"], label=variante + " train"); ax[1].plot(h["val_mae"], "--", label=variante + " val")
ax[0].set_title("Perte Huber Keras, cible normalisée"); ax[1].set_title("Erreur absolue moyenne")
for a in ax:
    a.set_xlabel("époque"); a.legend(fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(DOSSIER_SORTIES, "figures", "04_courbes_entrainement.png")); plt.close(fig)

variante_choisie = min(historiques, key=lambda v: min(historiques[v]["historique"]["val_loss"]))
meilleure_epoque_keras = historiques[variante_choisie]["meilleure_epoque"]
modele_keras_sel = historiques[variante_choisie]["modele"]
horloge(f"Keras retenu : {variante_choisie}, époque {meilleure_epoque_keras}")

Y_pred_test_ech = modele_keras_sel.predict(X_test, verbose=0)
Y_pred_test_brut = m.inverser_sortie(Y_pred_test_ech, sigma_test, echelle, mode_cible)
comparaison_keras = m.comparer_bases(Y_test_brut, {**bases, "lstm": Y_pred_test_brut}, cours_depart_test)
regimes_keras = regimes_de(Y_pred_test_brut)
dm_keras = dm_depuis(Y_pred_test_brut, bases)
horloge("Keras test (corrigé) : " + str(tableau(comparaison_keras, "lstm")))

horloge("Keras : plis glissants (variante simple, évaluation corrigée)")
X_comb = np.concatenate([X_val, X_test], axis=0)
y_comb = np.concatenate([y_val, y_test], axis=0)
sigma_comb = np.concatenate([lots["validation"]["sigma"], sigma_test])
dates_comb = np.concatenate([lots["validation"]["dates"], lots["test"]["dates"]])
folds_keras = []
for k, fraction in enumerate((1 / 3, 2 / 3), start=1):
    fin_train = int(len(X_comb) * fraction)
    debut_test = min(fin_train + m.HORIZON, len(X_comb) - 1)
    fin_test = min(debut_test + 220, len(X_comb))
    Xf = np.concatenate([X_train, X_comb[:fin_train]], axis=0)
    yf = np.concatenate([y_train, y_comb[:fin_train]], axis=0)
    Xg, yg, sg = X_comb[debut_test:fin_test], y_comb[debut_test:fin_test], sigma_comb[debut_test:fin_test]
    modele_fold = m.construire_modele(m.LOOKBACK, len(m.VARIABLES), m.HORIZON, "simple")
    modele_fold.fit(Xf, yf, validation_data=(Xg, yg), epochs=35, batch_size=128, shuffle=False, verbose=0,
                    callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=6,
                                                             restore_best_weights=True, verbose=0)])
    yp = modele_fold.predict(Xg, verbose=0)
    dep = df.loc[pd.to_datetime(dates_comb[debut_test:fin_test]), "close"].to_numpy()
    met = m.metriques_horizon(
        m.trajectoires_prix(dep, m.inverser_sortie(yg, sg, echelle, mode_cible)),
        m.trajectoires_prix(dep, m.inverser_sortie(yp, sg, echelle, mode_cible)), dep)
    folds_keras.append({"pli": k, "debut": str(pd.to_datetime(dates_comb[debut_test]).date()),
                        "fin": str(pd.to_datetime(dates_comb[fin_test - 1]).date()), "origines": int(len(Xg)),
                        "mae": met["mae_moyen"], "rmse": met["rmse_moyen"], "direction": met["direction_20j"]})
    horloge(f"  pli {k}: MAE {met['mae_moyen']:.2f} $ RMSE {met['rmse_moyen']:.2f} $ direction {met['direction_20j']*100:.1f} %")
pd.DataFrame(folds_keras).to_csv(os.path.join(DOSSIER_SORTIES, "validation_glissante.csv"), index=False)

# résidus (bandes) : erreurs par horizon, rendements/vol, val+test du modèle de sélection
Y_val_pred_ech = modele_keras_sel.predict(X_val, verbose=0)
quantiles = m.quantiles_residus(np.vstack([y_val, y_test]) * echelle,
                                np.vstack([Y_val_pred_ech, Y_pred_test_ech]) * echelle)
np.savez(os.path.join(DOSSIER_SORTIES, "residus_predictions.npz"),
         p05=quantiles["p05"], p50=quantiles["p50"], p95=quantiles["p95"],
         nb_origines=np.array([quantiles["nb_origines"]]))
horloge(f"bandes : quantiles sur {quantiles['nb_origines']} origines, p95 h20={quantiles['p95'][-1]:.2f} (unités vol)")

horloge("Keras : modèle final réentraîné sur toutes les fenêtres + sauvegarde native")
X_tout = np.concatenate([X_train, X_val, X_test], axis=0)
y_tout = np.concatenate([y_train, y_val, y_test], axis=0)
modele_final_keras = m.construire_modele(m.LOOKBACK, len(m.VARIABLES), m.HORIZON, variante_choisie)
modele_final_keras.fit(X_tout, y_tout, epochs=meilleure_epoque_keras, batch_size=64, shuffle=False, verbose=0)

config_keras = {
    "modele": "lstm_xom_20j", "ticker": m.TICKER, "lookback": m.LOOKBACK, "horizon": m.HORIZON,
    "pas": "1 séance de bourse", "variables": list(m.VARIABLES), "echelle_cible": echelle.tolist(),
    "mode_cible": mode_cible, "vol_reference": vol_reference,
    "debut_sequence": "premier exemple après 252 séances d'historique, sans padding gauche",
    "architecture": {
        "variante": variante_choisie,
        "couches": ["Input(60,18)", "LSTM(64)", "Dropout(0.10)"]
                   + (["LSTM(32)"] if variante_choisie == "empilee" else [])
                   + ["Dense(64, relu)", "Dropout(0.05)", "Dense(20)"],
        "perte": "Huber(delta=1) sur cible normalisée par vol_20",
        "optimiseur": "Adam(lr=1e-3, clipnorm=1.0)",
    },
    "hyperparametres": {"graine": m.GRAINE, "epoque_retenue": meilleure_epoque_keras, "lots": 64,
                        "patience": 10, "reduction_lr_patience": 6,
                        "formation": "directe multi-sorties, sans boucle autoregressive"},
    "preprocessing": {"scaler": statistiques["scaler"],
                      "cible": "rendements log t+1..t+20 / vol_20[t] / echelle_cible",
                      "garch": statistiques["garch"], "exogenes": ["CL=F", "^GSPC", "^VIX"],
                      "alerte": "l'application doit calculer les 18 variables dans cet ordre, appliquer le scaler, puis multiplier la sortie par vol_20 du dernier jour et par echelle_cible"},
    "periodes": {nom: [str(df.index[idx].min().date()), str(df.index[idx].max().date())]
                 for nom, idx in {n: m.indices_periode(df, *b) for n, b in m.BORNES.items()}.items()},
    "correction_2026-12-05": "chaque sortie h est le rendement cumulé t->t+h ; prix = P0*exp(sortie_h remise en unités), sans cumul supplémentaire",
}
metadata_keras = m.sauvegarder_modele(
    modele_final_keras, DOSSIER_KERAS, scaler, config_keras,
    {"test": comparaison_keras, "par_regime": regimes_keras, "validation_glissante": folds_keras,
     "diebold_mariano": dm_keras}, provenance)
horloge(f"Keras sauvegardé (ONNX présent={metadata_keras['export_onnx']['present']}, "
        f"écart={metadata_keras['export_onnx']['ecart_max_keras_onnx']})")

xom_brut = pd.read_csv(os.path.join(DOSSIER_DONNEES, "xom_ohlcv.csv"), index_col=0, parse_dates=True)
ctx_brut = m.lire_contextes(DOSSIER_DONNEES)
df_inference = m.construire_variables_inference(xom_brut, m.aligner_contextes(xom_brut, ctx_brut), statistiques)
prediction_keras = m.prevoir(df_inference, DOSSIER_KERAS, echelle, utiliser_residus=True,
                             modele=modele_final_keras, scaler=scaler,
                             mode_cible=mode_cible, vol_reference=vol_reference)
prediction_keras.to_csv(os.path.join(DOSSIER_SORTIES, "prediction_20_jours.csv"), index=False)
horloge(f"prévision Keras : origine {df_inference.index[-1].date()} close {float(df_inference['close'].iloc[-1]):.2f} | "
        f"J1 {prediction_keras['prediction'].iloc[0]:.2f} | J20 {prediction_keras['prediction'].iloc[-1]:.2f} "
        f"[{prediction_keras['borne_basse_90'].iloc[-1]:.2f} ; {prediction_keras['borne_haute_90'].iloc[-1]:.2f}]")

# ======================================================================
# 2. PyTorch : même protocole, sauvegarde native (safetensors + ONNX)
# ======================================================================
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from safetensors.torch import save_file as safetensors_save

horloge("PyTorch : entraînement de sélection (variante simple)")
torch.manual_seed(m.GRAINE); np.random.seed(m.GRAINE)


class LSTMMultiSorties(nn.Module):
    def __init__(self, entrees=18, cache=64, sorties=20, dropout=0.10):
        super().__init__()
        self.lstm = nn.LSTM(input_size=entrees, hidden_size=cache, batch_first=True)
        self.dropout_1 = nn.Dropout(dropout)
        self.dense = nn.Linear(cache, 64)
        self.relu = nn.ReLU()
        self.dropout_2 = nn.Dropout(dropout / 2)
        self.tete = nn.Linear(64, sorties)

    def forward(self, x):
        etats, _ = self.lstm(x)
        h = self.dropout_1(etats[:, -1, :])
        h = self.dropout_2(self.relu(self.dense(h)))
        return self.tete(h)


def tenseurs(X):
    return torch.from_numpy(np.asarray(X, dtype="float32"))


def entrainer_torch(modele, chargeur_train, X_val_t, y_val_t, epochs=45, patience=10, lr=1e-3):
    critere = nn.HuberLoss(delta=1.0)
    optimiseur = torch.optim.Adam(modele.parameters(), lr=lr)
    planificateur = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiseur, mode="min", factor=0.5, patience=6)
    historique = {"loss": [], "val_loss": []}
    meilleure_perte = float("inf"); meilleur_etat = copy.deepcopy(modele.state_dict())
    attente = 0
    for e in range(epochs):
        modele.train(); total, comptes = 0.0, 0
        for xb, yb in chargeur_train:
            optimiseur.zero_grad(set_to_none=True)
            perte = critere(modele(xb), yb)
            perte.backward(); torch.nn.utils.clip_grad_norm_(modele.parameters(), 1.0)
            optimiseur.step(); total += perte.item() * len(xb); comptes += len(xb)
        modele.eval()
        with torch.no_grad():
            val_perte = critere(modele(X_val_t), y_val_t).item()
        historique["loss"].append(total / comptes); historique["val_loss"].append(val_perte)
        planificateur.step(val_perte)
        if val_perte < meilleure_perte - 1e-6:
            meilleure_perte = val_perte; meilleur_etat = copy.deepcopy(modele.state_dict()); attente = 0
        else:
            attente += 1
            if attente >= patience:
                break
    modele.load_state_dict(meilleur_etat)
    historique["meilleure_epoque"] = int(np.argmin(historique["val_loss"])) + 1
    historique["epoques_jouees"] = len(historique["loss"])
    historique["modele"] = modele
    return historique


def predict_torch(modele, X):
    modele.eval()
    with torch.no_grad():
        return modele(tenseurs(X)).cpu().numpy()


Xtr_t, ytr_t = tenseurs(X_train), tenseurs(y_train)
Xva_t, yva_t = tenseurs(X_val), tenseurs(y_val)
chargeur_train = DataLoader(TensorDataset(Xtr_t, ytr_t), batch_size=64, shuffle=False)
histoire_torch = entrainer_torch(LSTMMultiSorties(), chargeur_train, Xva_t, yva_t)
modele_torch_sel = histoire_torch["modele"]
meilleure_epoque_torch = histoire_torch["meilleure_epoque"]
horloge(f"PyTorch sélection : meilleure époque {meilleure_epoque_torch}, "
        f"val_loss {histoire_torch['val_loss'][meilleure_epoque_torch-1]:.4f}, {histoire_torch['epoques_jouees']} époques")

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].plot(histoire_torch["loss"], label="train"); ax[0].plot(histoire_torch["val_loss"], "--", label="validation")
ax[0].set_title("Perte Huber PyTorch"); ax[0].legend()
ax[1].plot(histoire_torch["val_loss"], color="#c44e52")
ax[1].axvline(meilleure_epoque_torch - 1, color="black", ls="--", lw=1)
ax[1].set_title("Point retenu par l'arrêt anticipé")
for a in ax: a.set_xlabel("époque")
plt.tight_layout(); plt.savefig(os.path.join(DOSSIER_TORCH, "figures", "01_entrainement_pytorch.png")); plt.close(fig)
pd.DataFrame({"epoque": range(1, len(histoire_torch["loss"]) + 1),
              "loss": histoire_torch["loss"], "val_loss": histoire_torch["val_loss"]}
             ).to_csv(os.path.join(DOSSIER_TORCH, "historique.csv"), index=False)

Yp_test_torch = predict_torch(modele_torch_sel, X_test)
Y_pred_torch_brut = m.inverser_sortie(Yp_test_torch, sigma_test, echelle, mode_cible)
comparaison_torch = m.comparer_bases(Y_test_brut, {**{k: v for k, v in bases.items()}, "lstm_torch": Y_pred_torch_brut},
                                     cours_depart_test)
comparaison_torch = {k: v for k, v in comparaison_torch.items() if k != "lstm"}
regimes_torch = regimes_de(Y_pred_torch_brut)
dm_torch = dm_depuis(Y_pred_torch_brut, bases)
horloge("PyTorch test (corrigé) : " + str(tableau(comparaison_torch, "lstm_torch")))

# occlusion sur la dernière fenêtre d'inférence
fenetre_np = m.dernier_fenetre(df_inference, scaler)
fenetre_t = torch.from_numpy(fenetre_np)
modele_torch_sel.eval()
with torch.no_grad():
    base_occl = float(modele_torch_sel(fenetre_t).sum().item())
imp_var = np.zeros(len(m.VARIABLES)); imp_temps = np.zeros(m.LOOKBACK)
for j in range(len(m.VARIABLES)):
    pert = fenetre_t.clone(); pert[:, :, j] = 0.0
    with torch.no_grad():
        imp_var[j] = abs(base_occl - float(modele_torch_sel(pert).sum().item()))
for kk in range(m.LOOKBACK):
    pert = fenetre_t.clone(); pert[:, kk, :] = 0.0
    with torch.no_grad():
        imp_temps[kk] = abs(base_occl - float(modele_torch_sel(pert).sum().item()))
pd.DataFrame({"variable": m.VARIABLES, "importance": imp_var}).sort_values("importance", ascending=False) \
    .to_csv(os.path.join(DOSSIER_TORCH, "occlusion_variables.csv"), index=False)
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
ordre = np.argsort(imp_var)[::-1]
ax[0].barh([m.VARIABLES[j] for j in ordre[::-1]], imp_var[ordre[::-1]], color="#4c72b0")
ax[0].set_title("Sensibilité par variable (occlusion)")
ax[1].plot(np.arange(m.LOOKBACK), imp_temps, color="#c44e52")
ax[1].set_title("Sensibilité par séance de la fenêtre"); ax[1].set_xlabel("position dans la fenêtre")
plt.tight_layout(); plt.savefig(os.path.join(DOSSIER_TORCH, "figures", "04_occlusion.png")); plt.close(fig)
horloge("PyTorch : occlusion calculée (variables + séances)")

horloge("PyTorch : plis glissants")
X_comb_t = torch.cat([Xva_t, tenseurs(X_test)], dim=0)
y_comb_t = torch.cat([yva_t, tenseurs(y_test)], dim=0)
dates_comb_t = np.concatenate([lots["validation"]["dates"].astype("datetime64[D]"),
                               lots["test"]["dates"].astype("datetime64[D]")])
folds_torch = []
for k, fraction in enumerate((1 / 3, 2 / 3), start=1):
    fin_train = int(len(X_comb_t) * fraction)
    debut = min(fin_train + m.HORIZON, len(X_comb_t) - 1)
    fin = min(debut + 220, len(X_comb_t))
    Xf = torch.cat([Xtr_t, X_comb_t[:fin_train]], dim=0)
    yf = torch.cat([ytr_t, y_comb_t[:fin_train]], dim=0)
    chargeur_f = DataLoader(TensorDataset(Xf, yf), batch_size=128, shuffle=False)
    h_fold = entrainer_torch(LSTMMultiSorties(), chargeur_f, X_comb_t[debut:fin], y_comb_t[debut:fin],
                             epochs=35, patience=6)
    yp = predict_torch(h_fold["modele"], X_comb_t[debut:fin].numpy())
    dep = df.loc[pd.DatetimeIndex(pd.to_datetime(dates_comb_t[debut:fin])), "close"].to_numpy()
    sg = sigma_comb[debut:fin]
    met_fold = m.metriques_horizon(
        m.trajectoires_prix(dep, m.inverser_sortie(y_comb_t[debut:fin].numpy(), sg, echelle, mode_cible)),
        m.trajectoires_prix(dep, m.inverser_sortie(yp, sg, echelle, mode_cible)), dep)
    folds_torch.append({"pli": k, "debut": str(pd.to_datetime(dates_comb_t[debut]).date()),
                        "fin": str(pd.to_datetime(dates_comb_t[fin - 1]).date()), "origines": int(fin - debut),
                        "mae": met_fold["mae_moyen"], "rmse": met_fold["rmse_moyen"],
                        "direction": met_fold["direction_20j"],
                        "meilleure_epoque": h_fold["meilleure_epoque"],
                        "val_loss": h_fold["val_loss"][h_fold["meilleure_epoque"] - 1]})
    horloge(f"  pli {k}: MAE {met_fold['mae_moyen']:.2f} $ RMSE {met_fold['rmse_moyen']:.2f} $")
pd.DataFrame(folds_torch).to_csv(os.path.join(DOSSIER_TORCH, "validation_glissante.csv"), index=False)

horloge("PyTorch : modèle final sur toutes les fenêtres + sauvegarde native")
X_tout_t = torch.cat([Xtr_t, Xva_t, tenseurs(X_test)], dim=0)
y_tout_t = torch.cat([ytr_t, yva_t, tenseurs(y_test)], dim=0)
chargeur_tout = DataLoader(TensorDataset(X_tout_t, y_tout_t), batch_size=64, shuffle=False)
modele_final_torch = LSTMMultiSorties()
entrainer_torch(modele_final_torch, chargeur_tout, Xva_t, yva_t, epochs=meilleure_epoque_torch, patience=10)
modele_final_torch.eval()

# classe du modèle livrée dans le paquet (même patron que le CNN : modele_pytorch.py)
with open(os.path.join(DOSSIER_TORCH, "modele_pytorch.py"), "w", encoding="utf-8") as f:
    f.write('"""Architecture LSTM XOM PyTorch (variante simple), livrée avec les poids."""\n')
    f.write("import torch.nn as nn\n\n\n")
    f.write("class LSTMMultiSorties(nn.Module):\n")
    f.write("    def __init__(self, entrees=18, cache=64, sorties=20, dropout=0.10):\n")
    f.write("        super().__init__()\n")
    f.write("        self.lstm = nn.LSTM(input_size=entrees, hidden_size=cache, batch_first=True)\n")
    f.write("        self.dropout_1 = nn.Dropout(dropout)\n")
    f.write("        self.dense = nn.Linear(cache, 64)\n")
    f.write("        self.relu = nn.ReLU()\n")
    f.write("        self.dropout_2 = nn.Dropout(dropout / 2)\n")
    f.write("        self.tete = nn.Linear(64, sorties)\n\n")
    f.write("    def forward(self, x):\n")
    f.write("        etats, _ = self.lstm(x)\n")
    f.write("        h = self.dropout_1(etats[:, -1, :])\n")
    f.write("        h = self.dropout_2(self.relu(self.dense(h)))\n")
    f.write("        return self.tete(h)\n")

etat = modele_final_torch.state_dict()
safetensors_save({k: v.detach().contiguous() for k, v in etat.items()},
                 os.path.join(DOSSIER_TORCH, "model.safetensors"))
torch.save({"state_dict": etat,
            "architecture": {"entrees": 18, "cache": 64, "sorties": 20, "dropout": 0.10},
            "epoque": meilleure_epoque_torch},
           os.path.join(DOSSIER_TORCH, "model_state_dict.pt"))

ecart_onnx_torch = None
try:
    entree_fictive = torch.zeros(1, m.LOOKBACK, len(m.VARIABLES), dtype=torch.float32)
    chemin_onnx = os.path.join(DOSSIER_TORCH, "lstm_xom_torch.onnx")
    try:
        torch.onnx.export(modele_final_torch, entree_fictive, chemin_onnx,
                          input_names=["fenetre"], output_names=["sortie"],
                          dynamic_axes={"fenetre": {0: "batch"}, "sortie": {0: "batch"}},
                          opset_version=17, do_constant_folding=True, dynamo=False)
    except TypeError:
        torch.onnx.export(modele_final_torch, entree_fictive, chemin_onnx,
                          input_names=["fenetre"], output_names=["sortie"],
                          dynamic_axes={"fenetre": {0: "batch"}, "sortie": {0: "batch"}},
                          opset_version=17, do_constant_folding=True)
    import onnxruntime as ort
    session = ort.InferenceSession(chemin_onnx, providers=["CPUExecutionProvider"])
    sortie_onnx = session.run(None, {"fenetre": fenetre_np})[0]
    sortie_torch = predict_torch(modele_final_torch, fenetre_np)
    ecart_onnx_torch = float(np.max(np.abs(sortie_onnx - sortie_torch)))
    horloge(f"PyTorch ONNX écrit, écart max {ecart_onnx_torch:.3e}")
except Exception as exc:
    horloge(f"Export ONNX PyTorch ignoré : {type(exc).__name__} : {exc}")


class PredicteurTorch:
    def __init__(self, modele):
        self.modele = modele

    def predict(self, x, verbose=0):
        return predict_torch(self.modele, np.asarray(x, dtype="float32"))


prediction_torch = m.prevoir(df_inference, DOSSIER_KERAS, echelle, utiliser_residus=True,
                             modele=PredicteurTorch(modele_final_torch), scaler=scaler,
                             mode_cible=mode_cible, vol_reference=vol_reference)
prediction_torch.to_csv(os.path.join(DOSSIER_TORCH, "prediction_20_jours.csv"), index=False)
ecart_kt = prediction_keras["prediction"].to_numpy() - prediction_torch["prediction"].to_numpy()
horloge(f"prévision PyTorch : J1 {prediction_torch['prediction'].iloc[0]:.2f} | "
        f"J20 {prediction_torch['prediction'].iloc[-1]:.2f} | écart Keras/PyTorch moyen {np.abs(ecart_kt).mean():.2f} $ max {np.abs(ecart_kt).max():.2f} $")

config_torch = copy.deepcopy(config_keras)
config_torch["framework"] = "pytorch"
config_torch["architecture"] = {
    "classe": "LSTMMultiSorties (modele_pytorch.py)",
    "couches": ["LSTM(18,64,batch_first)", "Dropout(0.10)", "Linear(64,64)", "ReLU",
                "Dropout(0.05)", "Linear(64,20)"],
    "perte": "HuberLoss(delta=1) sur cible normalisée par vol_20",
    "optimiseur": "Adam(lr=1e-3) + clip_grad_norm_(1.0) + ReduceLROnPlateau",
}
config_torch["hyperparametres"] = {"graine": m.GRAINE, "epoque_retenue": meilleure_epoque_torch, "lots": 64,
                                   "patience": 10, "reduction_lr_patience": 6,
                                   "formation": "directe multi-sorties, sans boucle autoregressive"}
with open(os.path.join(DOSSIER_TORCH, "config.json"), "w", encoding="utf-8") as f:
    json.dump(config_torch, f, ensure_ascii=False, indent=2)

with open(os.path.join(DOSSIER_TORCH, "README.md"), "w", encoding="utf-8") as f:
    f.write("# LSTM XOM PyTorch\n\n")
    f.write("Charger les poids avec `safetensors.torch.load_file`, instancier "
            "`LSTMMultiSorties(18, 64, 20, 0.10)` depuis `modele_pytorch.py`, puis `load_state_dict`.\n")
    f.write("Le preprocessing est identique au paquet Keras : voir `config.json`.\n")
    f.write("Sortie : 20 rendements cumulés t->t+h normalisés ; prix h = P0 * exp(sortie_h * vol_20 * echelle_cible[h]).\n")

metadata_torch = {
    "nom": "lstm_xom_20j_pytorch",
    "versions": {"python": sys.version.split()[0], "torch": torch.__version__},
    "entree": {"forme": [None, 60, 18], "dtype": "float32"},
    "sortie": {"forme": [None, 20], "unite": "rendements log cumulés, divisés par vol_20 et echelle_cible"},
    "metriques_test": comparaison_torch,
    "par_regime": regimes_torch,
    "validation_glissante": folds_torch,
    "diebold_mariano": dm_torch,
    "export_onnx": {"present": ecart_onnx_torch is not None, "ecart_max": ecart_onnx_torch},
    "sauvegarde": "model.safetensors (poids) + model_state_dict.pt (reprise) + lstm_xom_torch.onnx",
    "fichiers": [],
    "horodatage": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
    "correction_2026-12-05": "reconstruction sans double cumul (voir lstm_xom.py)",
}
metadata_torch["fichiers"] = [
    {"fichier": n, "octets": os.path.getsize(os.path.join(DOSSIER_TORCH, n)),
     "sha256": sha256(os.path.join(DOSSIER_TORCH, n))}
    for n in sorted(os.listdir(DOSSIER_TORCH))
    if os.path.isfile(os.path.join(DOSSIER_TORCH, n)) and n != "metadata.json"
]
with open(os.path.join(DOSSIER_TORCH, "metadata.json"), "w", encoding="utf-8") as f:
    json.dump(metadata_torch, f, ensure_ascii=False, indent=2)
horloge("PyTorch sauvegardé : safetensors, state_dict.pt, ONNX, config, metadata, modele_pytorch.py")

# rapport PyTorch
lignes = ["# Rapport PyTorch : prévision XOM à 20 séances", "",
          "Même protocole que le notebook Keras, même cible normalisée par la volatilité courante.",
          "Origine : %s, cours %.2f USD." % (df_inference.index[-1].date(), float(df_inference["close"].iloc[-1])), "",
          "| Jour | Date | Prévision USD | Borne basse | Borne haute |", "|---:|---|---:|---:|---:|"]
for _, row in prediction_torch.iterrows():
    lignes.append("| %d | %s | %.2f | %.2f | %.2f |" % (row["jour"], str(pd.Timestamp(row["date"]).date()),
                                                        row["prediction"], row["borne_basse_90"], row["borne_haute_90"]))
with open(os.path.join(DOSSIER_TORCH, "rapport_prediction_20_jours.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lignes) + "\n")

# ======================================================================
# 3. Figures corrigées + métriques globales + seuils hors champ
# ======================================================================
prix_pred_keras_test = m.trajectoires_prix(cours_depart_test, Y_pred_test_brut)
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
ax[0].plot(dates_test, prix_reels_test[:, -1], lw=0.8, label="réel à t+20", color="#1f4e79")
ax[0].plot(dates_test, prix_pred_keras_test[:, -1], lw=0.8, label="LSTM Keras à t+20", color="#c44e52", alpha=0.8)
ax[0].plot(dates_test, m.trajectoires_prix(cours_depart_test, Y_pred_torch_brut)[:, -1], lw=0.8,
           label="LSTM PyTorch à t+20", color="#8172b3", alpha=0.8)
ax[0].set_title("Cours à 20 séances : réel et prédits"); ax[0].legend(fontsize=8)
ax[1].plot(np.arange(1, 21), comparaison_keras["lstm"]["rmse_par_horizon"], marker="o", label="Keras", color="#55a868")
ax[1].plot(np.arange(1, 21), comparaison_torch["lstm_torch"]["rmse_par_horizon"], marker="s", label="PyTorch", color="#8172b3")
ax[1].plot(np.arange(1, 21), comparaison_keras["persistence"]["rmse_par_horizon"], marker="x", label="persistance", color="black")
ax[1].set_title("RMSE par horizon"); ax[1].set_xlabel("séances"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(DOSSIER_SORTIES, "figures", "05_evaluation_test.png")); plt.close(fig)

prix_pred_torch_test = m.trajectoires_prix(cours_depart_test, Y_pred_torch_brut)
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
ax[0].plot(dates_test, prix_reels_test[:, -1], lw=0.8, color="#1f4e79", label="réel à t+20")
ax[0].plot(dates_test, prix_pred_torch_test[:, -1], lw=0.8, color="#8172b3", label="PyTorch à t+20")
ax[0].set_title("Cours à 20 séances (PyTorch)"); ax[0].legend(fontsize=8)
ax[1].plot(np.arange(1, 21), comparaison_torch["lstm_torch"]["rmse_par_horizon"], marker="o", color="#55a868")
ax[1].set_title("RMSE par horizon (PyTorch)"); ax[1].set_xlabel("séances")
plt.tight_layout(); plt.savefig(os.path.join(DOSSIER_TORCH, "figures", "02_evaluation_test.png")); plt.close(fig)

import seaborn as sns
erreur20 = np.abs(prix_pred_keras_test[:, -1] - prix_reels_test[:, -1])
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
sns.boxplot(x=masque_turbulent.astype(int), y=erreur20, ax=ax[0])
ax[0].set_xticklabels(["calme", "turbulent"]); ax[0].set_title("Erreur absolue à 20 jours par régime (Keras)")
ax[0].set_ylabel("USD")
vol_test_vals = df.loc[dates_test, "vol_20"].to_numpy()
ax[1].scatter(vol_test_vals * 100, erreur20, s=8, alpha=0.4, color="#8172b3")
ax[1].axvline(seuil_turbulent * 100, color="red", ls="--", lw=1)
ax[1].set_xlabel("volatilité 20 séances (%)"); ax[1].set_ylabel("erreur absolue (USD)")
ax[1].set_title("Erreur vs régime de volatilité")
plt.tight_layout(); plt.savefig(os.path.join(DOSSIER_SORTIES, "figures", "06_erreurs_par_regime.png")); plt.close(fig)

erreur20_t = np.abs(prix_pred_torch_test[:, -1] - prix_reels_test[:, -1])
fig, ax = plt.subplots(figsize=(11, 4))
sns.boxplot(x=masque_turbulent.astype(int), y=erreur20_t, ax=ax)
ax.set_xticklabels(["calme", "turbulent"]); ax.set_ylabel("erreur à 20 jours (USD)")
ax.set_title("Stabilité par régime, modèle PyTorch")
plt.tight_layout(); plt.savefig(os.path.join(DOSSIER_TORCH, "figures", "03_regimes.png")); plt.close(fig)

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(xom_brut["close"].iloc[-90:].index, xom_brut["close"].iloc[-90:], color="#1f4e79", lw=1.6, label="cours observé")
ax.plot(pd.to_datetime(prediction_keras["date"]), prediction_keras["prediction"], color="#c44e52", lw=2,
        marker="o", ms=3, label="prévision Keras")
ax.fill_between(pd.to_datetime(prediction_keras["date"]), prediction_keras["borne_basse_90"],
                prediction_keras["borne_haute_90"], color="#c44e52", alpha=0.18, label="bande empirique 90 %")
ax.axvline(df_inference.index[-1], color="black", ls="--", lw=1)
ax.set_title(f"XOM : 90 dernières séances et prévision sur 20 séances (origine {df_inference.index[-1].date()})")
ax.set_ylabel("USD"); ax.legend(loc="upper left", fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(DOSSIER_SORTIES, "figures", "07_prevision_20_jours.png")); plt.close(fig)

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(xom_brut["close"].iloc[-90:].index, xom_brut["close"].iloc[-90:], color="#1f4e79", lw=1.6, label="cours observé")
ax.plot(pd.to_datetime(prediction_torch["date"]), prediction_torch["prediction"], color="#8172b3", lw=2,
        marker="o", ms=3, label="prévision PyTorch")
ax.fill_between(pd.to_datetime(prediction_torch["date"]), prediction_torch["borne_basse_90"],
                prediction_torch["borne_haute_90"], color="#8172b3", alpha=0.18, label="bande empirique 90 %")
ax.plot(pd.to_datetime(prediction_keras["date"]), prediction_keras["prediction"], color="#c44e52", lw=1.2,
        ls="--", label="prévision Keras")
ax.set_title("XOM : prévision à 20 séances, Keras et PyTorch")
ax.set_ylabel("USD"); ax.legend(loc="upper left", fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(DOSSIER_TORCH, "figures", "05_prevision_20_jours.png")); plt.close(fig)

fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(prediction_keras["jour"], prediction_keras["prediction"], marker="o", label="Keras", color="#c44e52")
ax.plot(prediction_torch["jour"], prediction_torch["prediction"], marker="s", label="PyTorch", color="#8172b3")
ax.fill_between(prediction_keras["jour"], prediction_keras["borne_basse_90"], prediction_keras["borne_haute_90"],
                color="#c44e52", alpha=0.15)
ax.set_xlabel("séances"); ax.set_ylabel("cours prédit (USD)")
ax.set_title("Trajectoires à 20 jours, deux frameworks"); ax.legend()
plt.tight_layout(); plt.savefig(os.path.join(DOSSIER_SORTIES, "figures", "08_comparaison_frameworks.png")); plt.close(fig)
horloge("figures 05/06/07/08 + PyTorch 02/03/05 régénérées (reconstruction corrigée)")

metriques_globales = {
    "test": {**comparaison_keras, "lstm_pytorch": comparaison_torch["lstm_torch"]},
    "par_regime": regimes_keras,
    "par_regime_pytorch": regimes_torch,
    "validation_glissante": folds_keras,
    "validation_glissante_pytorch": folds_torch,
    "diebold_mariano": dm_keras,
    "diebold_mariano_pytorch": dm_torch,
    "seuil_volatilité_turbulente": seuil_turbulent,
    "correction_reconstruction_2026-12-05": (
        "L'ancienne reconstruction recumulait les rendements (déjà cumulés par horizon) "
        "avant exp(). trajectoires_prix / quantiles_residus / prevoir corrigés dans lstm_xom.py ; "
        "toutes les métriques ci-dessus sont recalculées sur les mêmes fenêtres et les mêmes poids "
        "de sélection (sauf les plis et les modèles finaux, réentraînés proprement)."),
    "variante_keras_retenue": variante_choisie,
    "epoque_retenue_keras": meilleure_epoque_keras,
    "epoque_retenue_pytorch": meilleure_epoque_torch,
}
# comparaison_torch contient aussi persistence/ridge (valeurs identiques à Keras) : on ne garde que lstm_torch
with open(os.path.join(DOSSIER_SORTIES, "metriques.json"), "w", encoding="utf-8") as f:
    json.dump(metriques_globales, f, ensure_ascii=False, indent=2)

# --- seuils hors champ (OOD fenêtres) depuis les variables brutes d'entraînement
train_brut = df.loc[df.index <= "2018-12-31", m.VARIABLES]
seuils_var = {}
for v in m.VARIABLES:
    serie = train_brut[v].dropna()
    seuils_var[v] = {"q001": float(serie.quantile(0.001)), "q999": float(serie.quantile(0.999)),
                     "mediane": float(serie.median()), "q25": float(serie.quantile(0.25)),
                     "q75": float(serie.quantile(0.75))}
ood_lstm = {
    "description": ("Fenêtre hors champ si au moins `nb_variables_min` variables ont plus de "
                    "`part_max` de leurs 60 valeurs hors [q001, q999] de l'entraînement (2000-2018). "
                    "Le calcul se fait sur les variables brutes, avant scaler et avant écrêtage à ±8."),
    "variables": seuils_var,
    "part_max": 0.10,
    "nb_variables_min": 3,
    "vol_20_q99_train": float(train_brut["vol_20"].quantile(0.99)),
    "periode_reference": "2000-01-01 au 2018-12-31 (entraînement)",
}
with open(os.path.join(DOSSIER_SORTIES, "ood_lstm.json"), "w", encoding="utf-8") as f:
    json.dump(ood_lstm, f, ensure_ascii=False, indent=2)
horloge("seuils hors champ écrits (outputs/ood_lstm.json)")

# ======================================================================
# 4. Vérification Yahoo du jour : données locales, jours déjà passés
# ======================================================================
horloge("Yahoo : téléchargement frais et confrontation")
verification = {"recupere_le": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")}
try:
    frais, meta_frais = m.telecharger_yahoo("XOM")
    local = xom_brut
    commun = local.index.intersection(frais.index)
    ecart_close = (local.loc[commun, "close"] - frais.loc[commun, "close"]).abs()
    nouvelles = frais.index[frais.index > local.index.max()]
    verification["yahoo_frais"] = {
        "derniere_seance_fraiche": str(frais.index.max().date()),
        "derniere_seance_locale": str(local.index.max().date()),
        "dates_communes": int(len(commun)),
        "ecart_close_max_usd": float(ecart_close.max()),
        "nb_ecarts_close_superieurs_a_0_005_usd": int((ecart_close > 0.005).sum()),
        "seances_nouvelles": [str(d.date()) for d in nouvelles],
    }
    lignes_verif = []
    origine = df_inference.index[-1]
    sessions_apres = [d for d in frais.index if d > origine]
    for rang, d in enumerate(sessions_apres, start=1):
        reel = float(frais.loc[d, "close"])
        pk = float(prediction_keras["prediction"].iloc[rang - 1]); bk = float(prediction_keras["borne_basse_90"].iloc[rang - 1]); hk = float(prediction_keras["borne_haute_90"].iloc[rang - 1])
        pt = float(prediction_torch["prediction"].iloc[rang - 1])
        lignes_verif.append({"jour": rang, "date_seance_reelle": str(d.date()),
                             "date_calendaire_prevue_bdate": str(pd.Timestamp(prediction_keras["date"].iloc[rang - 1]).date()),
                             "reel_yahoo_close": reel, "prediction_keras": pk, "prediction_torch": pt,
                             "erreur_keras_usd": pk - reel, "erreur_torch_usd": pt - reel,
                             "borne_basse_90_keras": bk, "borne_haute_90_keras": hk,
                             "dans_bande_90_keras": bool(bk <= reel <= hk)})
    df_verif = pd.DataFrame(lignes_verif)
    df_verif.to_csv(os.path.join(DOSSIER_SORTIES, "verification_yahoo.csv"), index=False)
    if len(df_verif):
        verification["jours_deja_passes"] = {
            "nb_seances_concernees": int(len(df_verif)),
            "mae_keras_usd": float(df_verif["erreur_keras_usd"].abs().mean()),
            "mae_torch_usd": float(df_verif["erreur_torch_usd"].abs().mean()),
            "mae_persistance_usd": float((df_verif["prediction_keras"] * 0 + float(df_inference["close"].iloc[-1]) - df_verif["reel_yahoo_close"]).abs().mean()),
            "nb_dans_bande_90_keras": int(df_verif["dans_bande_90_keras"].sum()),
            "detail": lignes_verif,
        }
    with open(os.path.join(DOSSIER_SORTIES, "verification_yahoo.json"), "w", encoding="utf-8") as f:
        json.dump(verification, f, ensure_ascii=False, indent=2)
    horloge(f"Yahoo : recouvrement close max {ecart_close.max():.2e} $, nouvelles séances {[str(d.date()) for d in nouvelles]}")
    if len(df_verif):
        horloge(df_verif[["jour", "date_seance_reelle", "reel_yahoo_close", "prediction_keras", "prediction_torch",
                          "erreur_keras_usd", "erreur_torch_usd"]].round(2).to_string(index=False))
except Exception as exc:
    verification["erreur"] = f"{type(exc).__name__} : {exc}"
    with open(os.path.join(DOSSIER_SORTIES, "verification_yahoo.json"), "w", encoding="utf-8") as f:
        json.dump(verification, f, ensure_ascii=False, indent=2)
    horloge(f"Yahoo indisponible pendant la finalisation : {exc}")

# rapport Keras régénéré avec les chiffres corrigés
lignes_rapport = [
    "# Rapport de prévision : XOM sur 20 séances", "",
    "Données Yahoo Finance, cours de clôture affiché, NYSE, USD.",
    "Prévision établie le 2026-12-05 à partir de la séance du %s, cours de départ %.2f USD."
    % (str(df_inference.index[-1].date()), float(df_inference["close"].iloc[-1])),
    "Volatilité 20 séances à l'origine : %.4f. La cible du réseau est divisée par cette grandeur."
    % float(df_inference[vol_reference].iloc[-1]),
    "", "## Trajectoire (modèle final Keras, réentraîné sur toute l'histoire)", "",
    "| Jour | Date | Prévision USD | Borne basse 90 % | Borne haute 90 % | Rendement cumulé |",
    "|---:|---|---:|---:|---:|---:|",
]
for _, row in prediction_keras.iterrows():
    lignes_rapport.append("| %d | %s | %.2f | %.2f | %.2f | %+.2f %% |" %
                          (row["jour"], str(pd.Timestamp(row["date"]).date()), row["prediction"],
                           row["borne_basse_90"], row["borne_haute_90"], row["rendement_cumule"] * 100))
lignes_rapport += ["", "## Résultat hors échantillon, modèles réglés sur la validation puis mesurés sur le test (2022-2026)", "",
                   "| Modèle | MAE USD | RMSE USD | MAPE % | Direction à 20 jours |", "|---|---:|---:|---:|---:|"]
for nom in ("persistence", "moyenne_entrainement", "ridge", "lstm", "lstm_pytorch"):
    met = metriques_globales["test"][nom]
    lignes_rapport.append("| %s | %.2f | %.2f | %.2f | %.1f %% |" %
                          (nom, met["mae_moyen"], met["rmse_moyen"], met["mape_moyen"], met["direction_20j"] * 100))
lignes_rapport += ["",
                   "Correction du 2026-12-05 : l'ancienne reconstruction cumulait deux fois les rendements. "
                   "Les chiffres ci-dessus sont recalculés sans ce double cumul ; les anciennes valeurs "
                   "(MAE ~39 $, bornes jusqu'à 1 096 $) sont gardées en trace dans "
                   "`metriques_avant_correction_2026-12-05.json`.",
                   "",
                   "## Limites", "",
                   "- Un cours est approximativement une marche aléatoire. Prévoir le niveau à 20 jours reste incertain.",
                   "- Aucune donnée de news, de résultats trimestriels ou de positionnement n'entre dans le modèle.",
                   "- `CL=F` roule chaque mois, ce qui ajoute du bruit au signal pétrolier.",
                   "- Le modèle ne dit pas quoi acheter. Il n'y a ici ni coût de transaction, ni spread, ni taille de position.",
                   "- Les dates sont des jours ouvrés calculés, pas le calendrier exact de la NYSE (25 décembre inclus, à tort).",
                   "- Ce rapport est un travail de prévision statistique, pas un conseil en investissement.",
                   ""]
with open(os.path.join(DOSSIER_SORTIES, "rapport_prediction_20_jours.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lignes_rapport))

print("\n=== RÉCAP FINALISATION ===")
print("Keras test :", json.dumps(tableau(comparaison_keras, ""), ensure_ascii=False))
print("PyTorch test :", json.dumps(tableau(comparaison_torch, ""), ensure_ascii=False))
print("DM Keras :", {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in dm_keras.items()})
print("DM PyTorch :", {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in dm_torch.items()})
print("Plis Keras :", folds_keras)
print("Plis PyTorch :", folds_torch)
print(f"Durée totale : {time.time() - T0:.0f} s")
horloge("terminé")
