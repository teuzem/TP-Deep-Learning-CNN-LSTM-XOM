"""Application qui cherche des fissures sur des photos de chaussée.

On choisit le framework dans la barre latérale. Le modèle est alors chargé
dans le format de ce framework :
  - PyTorch : outputs/transfer_learning/pytorch/modele_pytorch.py + model.safetensors
  - Keras   : outputs/transfer_learning/tensorflow/model.keras

À partir des informations du fichier metadata.json, l'application corrige
ensuite la probabilité du modèle avec la température calculée en validation.
Elle refuse aussi les images trop différentes de celles utilisées pour
l'entraînement. Pour cela, elle utilise la distance de Mahalanobis et la
confiance du modèle.

Lancement :
    streamlit run app_streamlit.py

On peut aussi passer par l'application de la racine du projet :
    streamlit run ../../app_streamlit.py
Dans ce cas, c'est la fonction afficher_page() ci-dessous qui est appelée.
Le réglage de la page (set_page_config) a déjà été fait par l'application
de la racine.
"""
import importlib.util
import io
import json
import os
import sys

import cv2
import numpy as np
import streamlit as st
from PIL import Image

ICI = os.path.dirname(os.path.abspath(__file__))
CNN_RACINE = os.path.dirname(ICI)
DST_TL = os.path.join(ICI, "outputs", "transfer_learning")
TAILLE = 128
EPS = 1e-6

# Le réglage de la page se fait dans le bloc __main__ à la fin du fichier.
# Quand on passe par l'application de la racine, elle l'a déjà fait une fois.


# ------------------------------------------------------------------ chemins / metadata
def frameworks_disponibles():
    """Frameworks réellement installés. L'import du modèle reste paresseux."""
    dispo = []
    if importlib.util.find_spec("torch") is not None:
        dispo.append("PyTorch")
    if (importlib.util.find_spec("tensorflow") is not None
            and importlib.util.find_spec("keras") is not None):
        dispo.append("Keras / TensorFlow")
    return dispo


def chemins(framework):
    dossier = os.path.join(DST_TL, "tensorflow" if framework == "Keras / TensorFlow" else "pytorch")
    return dossier, os.path.join(dossier, "metadata.json"), os.path.join(dossier, "ood_params.npz")


@st.cache_resource(show_spinner="Chargement des paramètres pour les images hors domaine...")
def charger_ood(chemin_npz):
    z = np.load(chemin_npz)
    return dict(
        centroides=z["centroides"].astype(np.float64),
        precision=z["precision"].astype(np.float64),
        seuil_maha=float(z["seuil_distance_mahalanobis"]),
        seuil_conf=float(z["seuil_confiance"]),
        temperature=float(z["temperature"]),
    )


def charger_metadata(chemin_json):
    with open(chemin_json, encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------------ preprocessing (identique au baseline)
def letterbox(image_pil):
    """Image PIL quelconque -> uint8 128x128x3 letterbox + reflexion (contrat du baseline)."""
    im = np.asarray(image_pil.convert("RGB"))
    h, l = im.shape[:2]
    e = min(TAILLE / l, TAILLE / h)
    nl, nh = max(1, round(l * e)), max(1, round(h * e))
    interpolation = cv2.INTER_AREA if e < 1 else cv2.INTER_CUBIC
    im = cv2.resize(im, (nl, nh), interpolation=interpolation)
    haut, gauche = (TAILLE - nh) // 2, (TAILLE - nl) // 2
    im = np.pad(im, ((haut, TAILLE - nh - haut), (gauche, TAILLE - nl - gauche), (0, 0)), mode="reflect")
    return im.astype(np.uint8)


# ------------------------------------------------------------------ chargement du modèle choisi
@st.cache_resource(show_spinner="Chargement du modèle Keras (.keras)...")
def charger_keras(dossier):
    import keras
    modele = keras.models.load_model(os.path.join(dossier, "model.keras"))
    # Je cherche mobilenetv2_ et pas mobilenet. Sinon je tombe sur preprocess_mobilenetv2.
    # Les sorties intermediaires sont obtenues en appliquant les couches chargees en eager
    # (reconstruire des Model fonctionnels depuis un modele charge est fragile : les appels
    # successifs peuvent deconnecter les sorties du graphe). Meme chemin que modele.predict.
    couches = {l.name: l for l in modele.layers}
    nom_backbone = next(n for n in couches if n.startswith("mobilenetv2_"))
    poids_dense = couches["tete_dense"].get_weights()
    poids_sortie = couches["probabilite"].get_weights()
    return dict(modele=modele, couches=couches, nom_backbone=nom_backbone,
                poids_dense=poids_dense, poids_sortie=poids_sortie)


@st.cache_resource(show_spinner="Chargement du modèle PyTorch (safetensors)...")
def charger_pytorch(dossier):
    import torch
    from safetensors.torch import load_file
    sys.path.insert(0, dossier)
    import modele_pytorch as mp
    modele = mp.construire_modele()
    modele.load_state_dict(load_file(os.path.join(dossier, "model.safetensors")))
    modele.eval()
    return dict(modele=modele)


def _cartes_keras(pack, img_uint8):
    """Cartes de features du backbone (1,4,4,1280) via les couches chargees, en eager."""
    import tensorflow as tf
    L = pack["couches"]
    x = tf.constant((img_uint8.astype(np.float32) / 255.0)[None])
    xc = L["preprocess_mobilenetv2"](x, training=False)
    return L[pack["nom_backbone"]](xc, training=False), L


def inference_keras(pack, img_uint8):
    cartes, L = _cartes_keras(pack, img_uint8)
    emb_tf = L["pooling_global"](cartes)
    emb = emb_tf.numpy().ravel().astype(np.float64)
    # tete sequentielle : identique a modele.predict (verifie ecart nul a l'entrainement)
    xp = L["tete_drop"](L["tete_dense"](emb_tf), training=False)
    p_brute = float(L["probabilite"](xp).numpy().ravel()[0])
    return p_brute, emb


def inference_pytorch(pack, img_uint8):
    import torch
    x = torch.from_numpy(np.ascontiguousarray(img_uint8.transpose(2, 0, 1)).astype(np.float32) / 255.0)[None]
    modele = pack["modele"]
    with torch.no_grad():
        logit = float(modele(x)[0, 0])
        emb = modele.embedding(x)[0].numpy().astype(np.float64)
    return float(1.0 / (1.0 + np.exp(-logit))), emb


def grad_cam_keras(pack, img_uint8):
    """Grad-CAM analytique exact pour GAP -> Dense(32,relu) -> Dense(1,sigmoid) :
    d(score)/d(cartes) est proportionnel (facteur scalaire commun > 0, sans effet apres
    normalisation) a W1 @ (masque_relu * W2) par canal. Verifie contre un ruban de gradient
    sur les operations simples de la tete (ecart max ~3e-6). Le ruban a travers le modele
    charge renvoie None avec Keras 3.15 : d'ou cette forme fermee, pas un contournement."""
    cartes_tf, _ = _cartes_keras(pack, img_uint8)
    cartes = cartes_tf.numpy()[0]                      # (4,4,1280)
    emb = cartes.mean(axis=(0, 1))
    W1, b1 = pack["poids_dense"]
    W2 = pack["poids_sortie"][0]
    coeff = W1 @ (((emb @ W1 + b1) > 0) * W2.ravel())   # (1280,)
    chaleur = np.maximum(cartes @ coeff, 0)
    chaleur = chaleur / (chaleur.max() + 1e-8)
    return cv2.resize(chaleur.astype(np.float32), (TAILLE, TAILLE))


def grad_cam_pytorch(pack, img_uint8):
    import torch
    import torch.nn.functional as F
    modele = pack["modele"]
    garde = {}

    def crochet(module, entree, sortie):
        sortie.retain_grad()
        garde["carte"] = sortie

    h = modele.backbone[-1].register_forward_hook(crochet)
    try:
        modele.zero_grad()
        xb = torch.from_numpy(np.ascontiguousarray(img_uint8.transpose(2, 0, 1)).astype(np.float32) / 255.0)[None]
        xb.requires_grad_(True)
        modele(xb).squeeze().backward()
        poids = garde["carte"].grad.mean(dim=(2, 3), keepdim=True)
        chaleur = F.relu((poids * garde["carte"]).sum(dim=1, keepdim=True))
        chaleur = F.interpolate(chaleur, (TAILLE, TAILLE), mode="bilinear", align_corners=False)[0, 0]
        chaleur = chaleur.detach().numpy()
        return (chaleur - chaleur.min()) / (chaleur.max() - chaleur.min() + 1e-8)
    finally:
        h.remove()


# ------------------------------------------------------------------ calculs calibration / OOD
def probabilite_calibree(p_brute, temperature):
    p = min(max(p_brute, EPS), 1 - EPS)
    z = np.log(p / (1 - p))
    return float(1.0 / (1.0 + np.exp(-z / temperature)))


def scores_ood(emb, p_cal, ood):
    distances = []
    for centre in ood["centroides"]:
        diff = emb - centre
        distances.append(float(np.sqrt(max(diff @ ood["precision"] @ diff, 0.0))))
    d_min = min(distances)
    confiance = max(p_cal, 1 - p_cal)
    rejet_maha = d_min > ood["seuil_maha"]
    rejet_conf = confiance < ood["seuil_conf"]
    return dict(distance_mahalanobis=d_min, confiance=confiance,
                rejet_mahalanobis=bool(rejet_maha), rejet_confiance=bool(rejet_conf),
                hors_domaine=bool(rejet_maha or rejet_conf))


def exemples_images():
    """Exemples fournis avec le projet : une fissure, une route saine et des images hors domaine."""
    ex = []
    for etiquette, sous in [("Test externe : fissure", "Positive"), ("Test externe : route saine", "Negative")]:
        dossier = os.path.join(CNN_RACINE, "external-test", sous)
        if os.path.isdir(dossier):
            fichiers = sorted(f for f in os.listdir(dossier) if f.lower().endswith((".jpg", ".png")))
            if fichiers:
                ex.append((f"{etiquette} ({fichiers[0][:28]}...)", os.path.join(dossier, fichiers[0])))
    dossier_ood = os.path.join(CNN_RACINE, "hors-domaine")
    if os.path.isdir(dossier_ood):
        for nom in sorted(os.listdir(dossier_ood)):
            if nom.lower().endswith((".jpg", ".png")):
                ex.append((f"Hors domaine : {nom}", os.path.join(dossier_ood, nom)))
    return ex



def afficher_page():
    """Page CNN. Elle marche seule ou depuis l'application de la racine."""
    # ------------------------------------------------------------------ interface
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
            <h2>Fissures de chaussée avec un CNN</h2>
            <p>J'utilise MobileNetV2. Il était déjà entraîné sur ImageNet.
            J'ai entraîné seulement la fin du réseau sur mes photos de route.</p>
            <p class="consigne">Envoyez une photo dans l'onglet Prédiction pour tester le modèle.</p>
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
    dossier, chemin_meta, chemin_ood = chemins(cle_fw)

    if not (os.path.exists(chemin_meta) and os.path.exists(chemin_ood)):
        st.error(f"Je ne trouve pas les fichiers de {cle_fw}. "
                 "Lancez d'abord entrainement_final.py.")
        st.stop()

    meta = charger_metadata(chemin_meta)
    ood = charger_ood(chemin_ood)
    temperature = float(meta["calibration"]["temperature"])
    seuil_youden = float(meta.get("seuils", {}).get("seuil_youden_validation", 0.5))

    pack = charger_keras(dossier) if cle_fw == "Keras / TensorFlow" else charger_pytorch(dossier)
    inference = inference_keras if cle_fw == "Keras / TensorFlow" else inference_pytorch

    with st.sidebar:
        st.subheader("Modèle chargé")
        st.write(f"**Dossier** : `{os.path.basename(dossier)}`")
        st.write(f"**Température T** : {temperature:.4f}")
        st.write("**Seuil** : 0.5")
        st.write(f"**Seuil de Youden** : {seuil_youden:.4f}")
        m_val = meta["metriques"]["validation"]
        m_ext = meta["metriques"]["test_externe"]
        st.metric("Exactitude en validation", f"{m_val['accuracy']:.3f}", f"AUC {m_val['auc']:.3f}")
        st.metric("Exactitude sur le test externe", f"{m_ext['accuracy']:.3f}", f"F1 {m_ext['f1']:.3f} et AUC {m_ext['auc']:.3f}")
        st.metric("ECE test externe corrigée", f"{meta['calibration']['ece_test_externe_calibree']:.3f}",
                  f"avant : {meta['calibration']['ece_test_externe_brute']:.3f}")
        st.caption("La probabilité brute du modèle est corrigée avant d'appliquer le seuil.")

    onglet_pred, onglet_perf, onglet_ood = st.tabs(["Prédiction", "Résultats", "Images hors domaine"])

    with onglet_pred:
        st.subheader("Photo à analyser")
        source = st.radio("D'où vient la photo ?", ["Ma photo", "Un exemple du projet"], horizontal=True)
        image_pil = None
        if source == "Ma photo":
            verse = st.file_uploader("Photo JPG ou PNG", type=["jpg", "jpeg", "png"])
            if verse is not None:
                image_pil = Image.open(io.BytesIO(verse.getvalue()))
        else:
            ex = exemples_images()
            choix = st.selectbox("Exemple du projet", [nom for nom, _ in ex])
            chemin_ex = dict(ex)[choix]
            image_pil = Image.open(chemin_ex)

        if image_pil is not None:
            img128 = letterbox(image_pil)
            p_brute, emb = inference(pack, img128)
            p_cal = probabilite_calibree(p_brute, temperature)
            sc = scores_ood(emb, p_cal, ood)

            c1, c2 = st.columns(2)
            with c1:
                st.image(image_pil, caption="Photo de départ", width="stretch")
            with c2:
                st.image(img128, caption="Photo en 128x128 pour le modèle", width=256)

            if sc["hors_domaine"]:
                st.error("**Photo hors domaine. Pas de résultat.** "
                         "Elle ne ressemble pas aux photos utilisées pour entraîner le modèle. "
                         f"Distance de Mahalanobis : {sc['distance_mahalanobis']:.2f}. "
                         f"Seuil : {ood['seuil_maha']:.2f}. "
                         f"Confiance : {sc['confiance']:.3f}. Seuil : {ood['seuil_conf']:.3f}.")
            elif p_cal >= 0.5:
                st.error(f"**Fissure.** Probabilité corrigée : {p_cal:.1%}. "
                         f"Probabilité brute : {p_brute:.1%}.")
            else:
                st.success(f"**Pas de fissure.** Probabilité corrigée : {p_cal:.1%}. "
                           f"Probabilité brute : {p_brute:.1%}.")

            col_a, col_b, col_c = st.columns(3)
            col_a.metric("Probabilité corrigée", f"{p_cal:.3f}")
            col_b.metric("Probabilité brute", f"{p_brute:.3f}")
            col_c.metric("Confiance", f"{sc['confiance']:.3f}", f"seuil : {ood['seuil_conf']:.3f}")
            st.progress(min(p_cal, 1.0), text=f"Probabilité de fissure : {p_cal:.1%}")
            if not sc["hors_domaine"]:
                st.caption(f"Seuil de Youden en validation : {seuil_youden:.2f}. "
                           f"Avec ce seuil, le résultat serait : {'fissure' if p_cal >= seuil_youden else 'route saine'}.")
            ratio_maha = sc["distance_mahalanobis"] / ood["seuil_maha"] if ood["seuil_maha"] else 0.0
            st.progress(min(ratio_maha, 1.0),
                        text=f"Distance de Mahalanobis : {sc['distance_mahalanobis']:.2f}")

            with st.expander("Voir le détail"):
                st.write(f"Température : **T = {temperature:.4f}**, calculée en validation.")
                st.write(f"Distance de Mahalanobis : {'rejetée' if sc['rejet_mahalanobis'] else 'acceptée'}. "
                         f"Valeur : {sc['distance_mahalanobis']:.2f}. Seuil : {ood['seuil_maha']:.2f}.")
                st.write(f"Confiance : {'rejetée' if sc['rejet_confiance'] else 'acceptée'}. "
                         f"Valeur : {sc['confiance']:.3f}. Seuil : {ood['seuil_conf']:.3f}.")
                st.write("Un seul contrôle qui échoue suffit pour refuser la photo.")
                st.write("Les seuils viennent de la validation. Le test externe n'a pas servi à les choisir.")

            if st.button("Afficher la carte Grad-CAM"):
                try:
                    chaleur = grad_cam_keras(pack, img128) if cle_fw == "Keras / TensorFlow" else grad_cam_pytorch(pack, img128)
                    superpose = np.clip(0.55 * img128 + 0.45 * cv2.applyColorMap((chaleur * 255).astype(np.uint8),
                                                                          cv2.COLORMAP_JET)[:, :, ::-1],
                                        0, 255).astype(np.uint8)
                    cc1, cc2 = st.columns(2)
                    cc1.image(img128, caption="Photo en 128x128", width=256)
                    cc2.image(superpose, caption="Zones en rouge : elles ont compté pour le résultat.", width=256)
                except Exception as e:
                    st.error(f"Grad-CAM a planté pour cette photo. {type(e).__name__} : {e}")
        else:
            st.info("Envoyez une photo ou prenez un exemple du projet.")

    with onglet_perf:
        st.subheader(f"Résultats avec {cle_fw}")
        met = meta["metriques"]
        st.dataframe({
            "jeu de données": ["Validation, seuil 0.5", "Test externe, seuil 0.5", "Test externe, seuil de Youden"],
            "exactitude": [round(met["validation"]["accuracy"], 4), round(met["test_externe"]["accuracy"], 4),
                         round(met["test_externe_seuil_youden_validation"]["accuracy"], 4)],
            "précision": [round(met["validation"]["precision"], 4), round(met["test_externe"]["precision"], 4),
                          round(met["test_externe_seuil_youden_validation"]["precision"], 4)],
            "rappel": [round(met["validation"]["recall"], 4), round(met["test_externe"]["recall"], 4),
                       round(met["test_externe_seuil_youden_validation"]["recall"], 4)],
            "F1": [round(met["validation"]["f1"], 4), round(met["test_externe"]["f1"], 4),
                   round(met["test_externe_seuil_youden_validation"]["f1"], 4)],
            "AUC": [round(met["validation"]["auc"], 4), round(met["test_externe"]["auc"], 4),
                    round(met["test_externe_seuil_youden_validation"]["auc"], 4)],
        }, hide_index=True, width="stretch")
        st.write("Matrice de confusion en validation, dans l'ordre TN, FP, FN, TP :")
        st.write(f"`{met['validation'].get('matrice_confusion')}`")
        st.write("Matrice de confusion sur le test externe, seuil 0.5 :")
        st.write(f"`{met['test_externe'].get('matrice_confusion')}`")
        st.caption("Le test externe est un autre jeu de données. "
                   "Il n'a pas servi à choisir les seuils.")

        corr = meta["metriques"].get("robustesse_corruptions_validation", {})
        if corr:
            st.subheader("Photos modifiées")
            st.write("Je reprends des photos de validation. Je les modifie. "
                     "Le modèle ne les avait pas vues pendant l'entraînement.")
            noms_modifs = {
                "propre_sous_echantillon_val": "Photo normale",
                "luminosite_x0.70": "Luminosité réduite",
                "luminosite_x1.35": "Luminosité augmentée",
                "contraste_x0.70": "Contraste réduit",
                "contraste_x1.35": "Contraste augmenté",
                "bruit_gaussien_s15": "Bruit ajouté",
                "flou_gaussien_5x5": "Photo floue",
                "niveaux_de_gris": "Niveaux de gris",
            }
            st.dataframe({
                "modification": [noms_modifs.get(k, k.replace("_", " ")) for k in corr.keys()],
                "exactitude": [round(float(v["accuracy"]), 4) for v in corr.values()],
                "F1": [round(float(v["f1"]), 4) for v in corr.values()],
                "AUC": [round(float(v["auc"]), 4) for v in corr.values()],
            }, hide_index=True, width="stretch")

        cal = meta["calibration"]
        st.subheader("Probabilités corrigées")
        st.write(f"Température : **T = {cal['temperature']:.4f}**, calculée en validation.")
        st.write(f"ECE en validation : {cal['ece_validation_avant']:.4f} avant. "
                 f"{cal['ece_validation_apres']:.4f} après.")
        st.write(f"ECE sur le test externe : {cal['ece_test_externe_brute']:.4f} avant. "
                 f"{cal['ece_test_externe_calibree']:.4f} après.")

        for nom_fichier, titre in [("courbes_entrainement_roc.png", "Courbes d'entraînement et courbe ROC"),
                                   ("matrices_confusion.png", "Matrices de confusion"),
                                   ("robustesse_corruptions_val.png", "Photos modifiées pour tester la robustesse"),
                                   ("gradcam.png", "Cartes Grad-CAM sur le test externe")]:
            chemin_img = os.path.join(dossier, nom_fichier)
            if os.path.exists(chemin_img):
                st.image(chemin_img, caption=titre, width="stretch")

    with onglet_ood:
        st.subheader("Quand la photo est refusée")
        st.write("Je calcule deux choses sur la photo. "
                 "La distance de Mahalanobis doit rester sous "
                 f"{ood['seuil_maha']:.2f}. La confiance doit rester au-dessus de {ood['seuil_conf']:.3f}. "
                 "Les seuils viennent de la validation. "
                 "Si un contrôle échoue, je n'affiche pas de résultat.")
        acc = meta.get("ood", {}).get("acceptation", {})
        if acc:
            st.dataframe({
                "jeu de données": ["Validation", "Test externe"],
                "distance acceptée": [round(acc["validation"]["mahalanobis"], 3), round(acc["test_externe"]["mahalanobis"], 3)],
                "confiance acceptée": [round(acc["validation"]["confiance"], 3), round(acc["test_externe"]["confiance"], 3)],
                "les deux acceptés": [round(acc["validation"]["combine"], 3), round(acc["test_externe"]["combine"], 3)],
            }, hide_index=True, width="stretch")
        st.caption("En validation, 90 % des photos passent les deux contrôles. "
                   "Chaque seuil accepte 95 % des photos de validation. "
                   "Sur le test externe, le taux baisse. "
                   "Des photos réelles sont refusées au lieu d'être mal classées.")
        imgs = meta.get("ood", {}).get("images_hors_domaine", [])
        if imgs:
            st.subheader("Les 5 images de test fournies")
            colonnes = st.columns(len(imgs))
            for col, info in zip(colonnes, imgs):
                chemin_img = os.path.join(CNN_RACINE, "hors-domaine", info["fichier"])
                with col:
                    if os.path.exists(chemin_img):
                        st.image(chemin_img, caption=f"{info['fichier']}\n{info['verdict']}", width="stretch")
                    st.write(f"Probabilité : {info['proba_calibree']:.3f}. "
                             f"Distance : {info['distance_mahalanobis']:.1f}. "
                             f"{'Rejetée' if info['rejet_mahalanobis'] else 'Acceptée'}. "
                             f"Confiance {'rejetée' if info['rejet_confiance'] else 'acceptée'}.")
        st.info("Testez ces images dans l'onglet Prédiction avec Un exemple du projet. "
                "Ce sont 5 images fabriquées. Je ne tire pas de statistique de 5 images.")

    st.caption("Seule la tête de MobileNetV2 a été entraînée. "
               "Le reste n'a pas bougé. "
               "Code : entrainement_final.py.")



if __name__ == "__main__":
    st.set_page_config(page_title="Détection de fissures de chaussée (CNN)", layout="wide")
    afficher_page()
