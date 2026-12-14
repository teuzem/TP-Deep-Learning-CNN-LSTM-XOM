import os

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.models import mobilenet_v2, resnet18

BASE = os.path.dirname(os.path.abspath(__file__))
torch.set_num_threads(4)

st.set_page_config(page_title="TP NGOUMTSOP TEUZEM Yeiayel", layout="wide")
st.title("Fissures de chaussée et cours XOM")
st.write("Trois modèles PyTorch : un CNN baseline entraîné de zéro sur les images Kaggle, un modèle de transfert learning (MobileNetV2, le meilleur des deux testés), un LSTM sur le cours ExxonMobil.")

seuil = st.sidebar.slider("Seuil de décision pour les images", 0.05, 0.95, 0.5, 0.05)
st.sidebar.write("La probabilité calculée ne change pas : seul le verdict fissure ou pas de fissure dépend de ce seuil.")


def letterbox_image(image, taille=128):
    im = image.convert("RGB")
    cote = max(im.width, im.height)
    im = im.resize((round(im.width * taille / cote), round(im.height * taille / cote)), Image.Resampling.LANCZOS)
    x = np.asarray(im)
    h, larg = x.shape[:2]
    return np.pad(x, (((taille - h) // 2, taille - h - (taille - h) // 2),
                      ((taille - larg) // 2, taille - larg - (taille - larg) // 2), (0, 0)),
                  mode="reflect").astype(np.uint8)


class ModeleCNN(nn.Module):
    def __init__(self, moyenne, ecart):
        super().__init__()
        self.register_buffer("moyenne", torch.tensor(moyenne).view(1, 3, 1, 1))
        self.register_buffer("ecart", torch.tensor(ecart).view(1, 3, 1, 1))
        self.blocs = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout(0.1),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout(0.1),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout(0.1))
        self.tete = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1))

    def forward(self, x):
        x = (x - self.moyenne) / self.ecart
        return self.tete(self.blocs(x))


class ModeleTL(nn.Module):
    def __init__(self, backbone, nb_features):
        super().__init__()
        self.register_buffer("moyenne", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("ecart", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.backbone = backbone
        self.tete = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(nb_features, 1))

    def forward(self, x):
        x = (x - self.moyenne) / self.ecart
        return self.tete(self.backbone(x))


def creer_modele_transfert(nom):
    # poids None : les poids ImageNet sont déjà dans le fichier sauvegardé
    if nom == "MobileNetV2":
        return ModeleTL(mobilenet_v2(weights=None).features, 1280)
    reseau = resnet18(weights=None)
    return ModeleTL(nn.Sequential(*list(reseau.children())[:-2]), 512)


class ModeleLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(18, 64, batch_first=True)
        self.dropout = nn.Dropout(0.1)
        self.dense = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.05))
        self.tete = nn.Linear(64, 20)

    def forward(self, x):
        etats, _ = self.lstm(x)
        return self.tete(self.dense(self.dropout(etats[:, -1, :])))


def charger_infos(chemin):
    if not os.path.exists(chemin):
        raise FileNotFoundError("fichier absent : " + chemin)
    return torch.load(chemin, map_location="cpu", weights_only=True)


@st.cache_resource
def charger_cnn():
    infos = charger_infos(os.path.join(BASE, "modeles", "cnn", "modele.pt"))
    modele = ModeleCNN(infos["moyenne"], infos["ecart"])
    modele.load_state_dict(infos["etat"])
    modele.eval()
    return modele, infos


@st.cache_resource
def charger_transfert():
    infos = charger_infos(os.path.join(BASE, "modeles", "transfert", "modele_final.pt"))
    modele = creer_modele_transfert(infos["architecture"])
    modele.load_state_dict(infos["etat"])
    modele.eval()
    return modele, infos


@st.cache_resource
def charger_lstm():
    infos = charger_infos(os.path.join(BASE, "modeles", "lstm", "modele.pt"))
    modele = ModeleLSTM()
    modele.load_state_dict(infos["etat"])
    modele.eval()
    return modele, infos


@st.cache_resource
def charger_ood(dossier):
    chemin = os.path.join(BASE, "modeles", dossier, "ood_stats.npz")
    if not os.path.exists(chemin):
        return None
    z = np.load(chemin)
    return {cle: z[cle] for cle in z.files}


def details_modele(titre, chargeur, fichier, dossier_stats, architecture):
    with st.sidebar.expander(titre):
        try:
            modele, infos = chargeur()
        except Exception:
            st.write("modèle non chargé (fichier absent)")
            return
        st.write("architecture : " + architecture)
        if "architecture" in infos:
            st.write("backbone ImageNet : " + infos["architecture"])
        if "auc_validation_des_deux" in infos:
            st.write("modèle retenu après comparaison dans le notebook 2 : " + infos["architecture"])
            for nom, score in infos["auc_validation_des_deux"].items():
                st.write(f"AUC validation {nom} : {score:.4f}")
        total = sum(p.numel() for p in modele.parameters())
        entraines = sum(p.numel() for p in modele.parameters() if p.requires_grad)
        st.write(f"paramètres : {total} dont {entraines} entraînés")
        chemin = os.path.join(BASE, fichier)
        if os.path.exists(chemin):
            st.write(f"fichier : {fichier} ({os.path.getsize(chemin) // 1024} Ko)")
        if "classes" in infos:
            st.write("classes : " + ", ".join(infos["classes"]))
        if "variables" in infos:
            st.write(f"entrée : {infos['lookback']} séances x {len(infos['variables'])} variables")
            st.write("variables : " + ", ".join(infos["variables"]))
        elif "taille" in infos:
            st.write(f"entrée : image {infos['taille']}x{infos['taille']}")
        if "metriques" in infos:
            st.write("métriques du notebook :")
            st.dataframe(pd.DataFrame(infos["metriques"]).T.round(4))
        stats = charger_ood(dossier_stats) if dossier_stats else None
        if stats is not None:
            st.write(f"hors domaine : distance maximum {float(stats['seuil_distance']):.3f}, "
                     f"confiance minimum {float(stats['seuil_confiance']):.3f} (validation)")


details_modele("CNN Baseline Scratch fissure", charger_cnn, "modeles/cnn/modele.pt", "cnn",
               "CNN de zéro : 3 blocs Conv 3x3 (16, 32, 64 filtres), BatchNorm, ReLU, MaxPool, Dropout, pooling global, tête dense vers 1 sortie.")
details_modele("Transfert Learning fissures", charger_transfert, "modeles/transfert/modele_final.pt", "transfert",
               "réseau pré-entraîné ImageNet figé, pooling global, Dropout 0.3, tête linéaire vers 1 sortie.")
details_modele("LSTM ExxonMobil", charger_lstm, "modeles/lstm/modele.pt", "",
               "LSTM 64, Dropout 0.1, dense 64 avec ReLU, Dropout 0.05, tête linéaire vers 20 sorties.")


def vecteurs(modele, kind, lot):
    # vecteur avant la tête, pour la distance hors domaine
    with torch.no_grad():
        x = (lot - modele.moyenne) / modele.ecart
        if kind == "cnn":
            v = modele.tete[0](modele.blocs(x))
        else:
            v = modele.tete[0](modele.backbone(x))
    return v.flatten(1).numpy()


def distance_hors_domaine(vecteur, proba, stats):
    if stats is None:
        return None, None
    ecart = np.maximum(stats["ecart"], 1e-6)
    distances = []
    for centre in [stats["centre_sain"], stats["centre_fissure"]]:
        distances.append(float(np.sqrt(np.mean(((vecteur - centre) / ecart) ** 2))))
    distance = min(distances)
    confiance = max(proba, 1 - proba)
    hors = distance > float(stats["seuil_distance"]) or confiance < float(stats["seuil_confiance"])
    return distance, hors


def predire_lot(modele, kind, images, noms, stats, taille=128):
    lot = torch.stack([torch.from_numpy(
        letterbox_image(im, taille).transpose(2, 0, 1).astype(np.float32) / 255) for im in images])
    with torch.no_grad():
        probas = torch.sigmoid(modele(lot).squeeze(1)).numpy()
    vec = vecteurs(modele, kind, lot)
    lignes = []
    for nom, proba, v in zip(noms, probas, vec):
        distance, hors = distance_hors_domaine(v, float(proba), stats)
        lignes.append({"fichier": nom, "probabilité": round(float(proba), 4),
                       "verdict": "fissure" if proba >= seuil else "pas de fissure",
                       "distance": None if distance is None else round(distance, 3),
                       "hors domaine": "non calibré" if hors is None else ("oui" if hors else "non")})
    return lignes


def grad_cam(modele, couche, image, taille=128):
    lot = torch.from_numpy(letterbox_image(image, taille).transpose(2, 0, 1).astype(np.float32) / 255)[None]
    lot.requires_grad_(True)
    garde = {}

    def avant(module, entrees, sortie):
        garde["carte"] = sortie.detach()

    def arriere(module, entrees, sortie):
        garde["grad"] = sortie[0].detach()

    h1 = couche.register_forward_hook(avant)
    h2 = couche.register_full_backward_hook(arriere)
    modele.eval(); modele.zero_grad()
    modele(lot)[0, 0].backward()
    h1.remove(); h2.remove()
    poids = garde["grad"].mean(dim=(2, 3), keepdim=True)
    chaleur = F.relu((poids * garde["carte"]).sum(dim=1, keepdim=True))
    chaleur = F.interpolate(chaleur, (taille, taille), mode="bilinear", align_corners=False)
    chaleur = chaleur[0, 0].detach().numpy()
    chaleur = (chaleur - chaleur.min()) / (chaleur.max() - chaleur.min() + 1e-8)
    base = letterbox_image(image, taille).astype(np.float32)
    rouge = np.dstack([chaleur * 255, chaleur * 70, np.zeros_like(chaleur)])
    return Image.fromarray(np.clip(base * 0.55 + rouge * 0.45, 0, 255).astype(np.uint8))


def exemples_externe():
    choix = []
    for dossier, etiquette in [("Positive", "externe fissure"), ("Negative", "externe saine")]:
        chemin = os.path.join(BASE, "external-test", dossier)
        if os.path.isdir(chemin):
            fichiers = sorted(os.listdir(chemin))
            if fichiers:
                choix.append((etiquette, os.path.join(chemin, fichiers[0])))
    return choix


def exemples_hors_domaine():
    chemin = os.path.join(BASE, "exemples", "hors-domaine")
    if not os.path.isdir(chemin):
        return []
    return [("hors domaine : " + nom, os.path.join(chemin, nom)) for nom in sorted(os.listdir(chemin))]


def ajouter_historique(lignes, modele_nom):
    historique = st.session_state.setdefault("historique", [])
    for ligne in lignes:
        historique.append({"modèle": modele_nom, "fichier": ligne["fichier"],
                           "probabilité": ligne.get("probabilité", ""),
                           "verdict": ligne["verdict"],
                           "hors domaine": ligne.get("hors domaine", "")})


def onglet_image(titre, aide, chargeur, kind, dossier_modele):
    st.header(titre)
    st.write(aide)
    modele = infos = None
    try:
        modele, infos = chargeur()
    except Exception as erreur:
        st.error("Modèle introuvable : " + str(erreur))
    if infos is not None and "architecture" in infos:
        scores = infos.get("auc_validation_des_deux", {})
        detail = ", ".join(f"{nom} {score:.4f}" for nom, score in scores.items())
        st.info(f"Meilleur modèle du notebook 2 : {infos['architecture']}. "
                f"AUC en validation : {detail}. C'est ce modèle qui est chargé ici.")
    if modele is not None and "metriques" in infos:
        with st.expander("Résultats du notebook"):
            st.dataframe(pd.DataFrame(infos["metriques"]).T.round(4))
    source = st.radio("D'où vient la photo ?", ["Ma photo", "Un exemple externe", "Un exemple hors domaine"],
                      horizontal=True, key=kind)
    images, noms = [], []
    if source == "Ma photo":
        fichiers = st.file_uploader("Images de chaussée (jpg ou png), plusieurs à la fois",
                                    type=["jpg", "jpeg", "png"], accept_multiple_files=True, key=kind + "_up")
        for f in fichiers or []:
            images.append(Image.open(f)); noms.append(f.name)
    else:
        choix = exemples_externe() if source == "Un exemple externe" else exemples_hors_domaine()
        if choix:
            nom, chemin = st.selectbox("Exemple", choix, format_func=lambda x: x[0], key=kind + "_ex")
            images.append(Image.open(chemin)); noms.append(os.path.basename(chemin))
    cle = "resultats_" + kind
    if st.button("Prédire", key=kind + "_btn", disabled=modele is None or not images):
        try:
            stats = charger_ood(dossier_modele)
            lignes = predire_lot(modele, kind, images, noms, stats, infos.get("taille", 128))
            st.session_state[cle] = (lignes, images, tuple(noms))
            ajouter_historique(lignes, titre)
        except Exception as erreur:
            st.error("La prédiction a échoué : " + str(erreur))
    if cle not in st.session_state or st.session_state[cle][2] != tuple(noms):
        return
    lignes, images_gardees, _ = st.session_state[cle]
    st.download_button("Télécharger les prédictions (csv)",
                       pd.DataFrame(lignes).to_csv(index=False).encode("utf-8"),
                       file_name="predictions_" + kind + ".csv", key=kind + "_dl")
    st.write("Une ligne par image : photo, probabilité, verdict et Grad-CAM.")
    stats = charger_ood(dossier_modele)
    for i, ligne in enumerate(lignes):
        st.divider()
        image_col, resultat_col = st.columns([1, 3])
        image_col.image(Image.fromarray(letterbox_image(images_gardees[i], infos.get("taille", 128))),
                        caption=ligne["fichier"])
        with resultat_col:
            st.metric("probabilité de fissure", f"{ligne['probabilité']:.3f}")
            st.progress(ligne["probabilité"])
            st.write("**" + ligne["verdict"] + "**")
            if ligne["hors domaine"] == "oui":
                if stats is not None:
                    st.warning(f"Image hors domaine : distance {ligne['distance']:.3f}, "
                               f"seuil {float(stats['seuil_distance']):.3f}. "
                               "La probabilité affichée est celle du modèle, sans correction, "
                               "mais il ne faut pas l'utiliser pour décider.")
                else:
                    st.warning("Image hors domaine : la probabilité affichée est celle du modèle, "
                               "sans correction, mais il ne faut pas l'utiliser pour décider.")
            if st.button("Afficher le Grad-CAM", key=f"{kind}_cam_{i}"):
                try:
                    couche = modele.blocs[10] if kind == "cnn" else modele.backbone[-1]
                    carte = grad_cam(modele, couche, images_gardees[i], infos.get("taille", 128))
                    resultat_col.image(carte, caption="Grad-CAM du score de fissure : les zones en rouge le font monter")
                except Exception as erreur:
                    st.error("Le Grad-CAM a échoué : " + str(erreur))


onglet_cnn, onglet_transfert, onglet_lstm = st.tabs(
    ["CNN Baseline Scratch fissure", "Transfert Learning fissures", "LSTM ExxonMobil"])

with onglet_cnn:
    onglet_image("CNN Baseline Scratch fissure",
                 "CNN baseline entraîné de zéro, sans modèle pré-entraîné : trois blocs de convolution, entraîné sur les images Kaggle du notebook 1.",
                 charger_cnn, "cnn", "cnn")

with onglet_transfert:
    onglet_image("Transfert Learning fissures",
                 "Modèle pré-entraîné sur ImageNet, réseau figé. MobileNetV2 et ResNet18 ont été comparés dans le notebook 2 : seul le meilleur est utilisé ici.",
                 charger_transfert, "transfert", "transfert")

with onglet_lstm:
    st.header("LSTM sur le cours ExxonMobil")
    st.write("Le modèle lit les 60 dernières séances de `donnees/xom_features.csv` et prédit les cours des 20 prochaines séances.")
    try:
        _, infos_lstm = charger_lstm()
        if "metriques" in infos_lstm:
            with st.expander("Résultats du notebook"):
                st.dataframe(pd.DataFrame(infos_lstm["metriques"]).T.round(4))
    except Exception as erreur:
        st.error("Modèle introuvable : " + str(erreur))
    if st.button("Prédire les 20 prochaines séances"):
        try:
            modele, infos = charger_lstm()
            df = pd.read_csv(os.path.join(BASE, "donnees", "xom_features.csv"),
                             index_col=0, parse_dates=True)
            fenetre = df[infos["variables"]].tail(infos["lookback"]).to_numpy(dtype="float64")
            fenetre = (fenetre - np.array(infos["centre_scaler"])) / np.array(infos["echelle_scaler"])
            fenetre = np.clip(fenetre, -8, 8).astype("float32")
            with torch.no_grad():
                sortie = modele(torch.from_numpy(fenetre)[None]).numpy()[0]
            dernier_cours = float(df["close"].iloc[-1])
            dernier_vol = float(df["vol_20"].iloc[-1])
            rendements = sortie * dernier_vol * np.array(infos["echelle_cible"])
            prix = dernier_cours * np.exp(rendements)
            dates = pd.bdate_range(start=df.index[-1], periods=infos["horizon"] + 1)[1:]
            prevision = pd.DataFrame({"date": dates, "cours_prédit": prix,
                                      "variation_%": (prix / dernier_cours - 1) * 100})
            st.session_state["prevision_lstm"] = prevision
            ajouter_historique([{"fichier": "xom_features.csv", "probabilité": "",
                                 "verdict": "cours à 20 séances : " + f"{prix[-1]:.2f} USD",
                                 "hors domaine": ""}], "LSTM ExxonMobil")
            st.write("dernier cours connu :", round(dernier_cours, 2), "USD, le", df.index[-1].date())
            st.metric("cours prédit à 20 séances", f"{prix[-1]:.2f} USD")
        except Exception as erreur:
            st.error("La prévision n'a pas pu être calculée : " + str(erreur))
    if "prevision_lstm" in st.session_state:
        prevision = st.session_state["prevision_lstm"]
        st.dataframe(prevision.round(2))
        st.download_button("Télécharger la prévision (csv)",
                           prevision.to_csv(index=False).encode("utf-8"),
                           file_name="prevision_lstm.csv", key="lstm_dl")
        df = pd.read_csv(os.path.join(BASE, "donnees", "xom_features.csv"),
                         index_col=0, parse_dates=True)
        observé = pd.Series(df["close"].tail(90).to_numpy(), index=df.index[-90:], name="cours observé")
        prévu = pd.Series(prevision["cours_prédit"].to_numpy(), index=pd.DatetimeIndex(prevision["date"]), name="cours prédit")
        st.line_chart(pd.concat([observé, prévu]).to_frame().sort_index())
        st.caption("Les dates des 20 séances sont des jours ouvrés, sans les jours fériés de la NYSE.")

st.header("Historique des prédictions de cette session")
historique = st.session_state.get("historique", [])
if historique:
    st.dataframe(pd.DataFrame(historique))
    st.download_button("Télécharger l'historique (csv)",
                       pd.DataFrame(historique).to_csv(index=False).encode("utf-8"),
                       file_name="historique_predictions.csv", key="hist_dl")
else:
    st.write("Aucune prédiction pour le moment.")
