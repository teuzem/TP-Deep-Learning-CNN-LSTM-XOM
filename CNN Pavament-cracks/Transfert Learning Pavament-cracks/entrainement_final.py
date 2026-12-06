"""Transfert learning final MobileNetV2 (backbone fige) - Keras ou PyTorch.

Protocole (identique les deux frameworks, aucun choix fait sur le test externe) :
  1. Tenseurs + split du baseline (GroupShuffleSplit, letterbox 128x128 [0,1]).
  2. Embeddings GAP 1280 du backbone ImageNet fige, calcules une fois :
     - copie propre du train,
     - copie augmentee du train (photometrie + geometrie legere, domaine jamais
       vu ~= eclairages/camera differents).
  3. Tete Dense(32)+Dropout(0.20)+Dense(1) entrainee sur les embeddings
     (EarlyStopping sur AUC validation), exactement l'architecture du baseline.
  4. Temperature de calibration ajustee sur la validation uniquement.
  5. Robustesse : corruptions appliquees a un sous-echantillon de VALIDATION.
  6. Test externe evalue une seule fois, apres toutes les decisions.
  7. Hors domaine : distance de Mahalanobis (centroides de classes + precision
     reticisee) sur les embeddings du train + seuil au quantile 95 de la
     validation, combine a la confiance calibree (quantile 5 validation).
     NB : l'ancienne regle "energie -T*log(1+exp(z/T)) < quantile5" etait
     fausse pour un logit unique (elle n'aurait rejete que les fissures
     ultra-confidentes ; chien/bruit etaient acceptes). Voir LISEZ_MOI.md.
  8. Sauvegarde native propre a chaque framework + ONNX verifie par parite.

Usage :
  python entrainement_final.py --framework keras
  python entrainement_final.py --framework pytorch
  python entrainement_final.py --framework pytorch --quick   (test de bout en bout reduit)
"""
import argparse, copy, glob, hashlib, json, os, platform, shutil, sys, time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np

for _flux in (sys.stdout, sys.stderr):  # console Windows cp1252 : certains logs torch contiennent des emoji
    try:
        _flux.reconfigure(encoding="utf-8")
    except Exception:
        pass

ICI = os.path.dirname(os.path.abspath(__file__))
CNN_RACINE = os.path.dirname(ICI)
BASE = os.path.join(CNN_RACINE, "Pavament-cracks Baseline CNN", "outputs", "from_scratch")
DOSSIER_OOD = os.path.join(CNN_RACINE, "hors-domaine")
DST_TL = os.path.join(ICI, "outputs", "transfer_learning")
GRAINE = 42
TAILLE = 128
CLASSES = ["Negatif - pas de fissure", "Positif - fissure"]


def horloge(debut):
    return f"{time.time() - debut:7.1f}s"


def sha256(chemin):
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for morceau in iter(lambda: f.read(1 << 20), b""):
            h.update(morceau)
    return h.hexdigest()


def charger(prefixe):
    d = os.path.join(BASE, "tensors")
    X = np.concatenate([np.load(f) for f in sorted(glob.glob(os.path.join(d, prefixe + "_[0-9][0-9].npy")))])
    y = np.concatenate([np.load(f) for f in sorted(glob.glob(os.path.join(d, prefixe + "_y_[0-9][0-9].npy")))])
    return X, y.astype(np.float32).ravel()


# ---------------------------------------------------------------- augmentation
def augmenter_lot(lot_uint8, rng):
    """Copie augmentee d'un lot uint8 NHWC. rng partage => memes pixels dans
    les deux frameworks tant que l'ordre des lots est le meme."""
    import cv2
    x = lot_uint8.astype(np.float32)
    n = len(x)
    # geometrie : flips H/V et transposition (rotations 90 deg), par image
    m = rng.random(n) < 0.5; x[m] = x[m][:, :, ::-1]
    m = rng.random(n) < 0.5; x[m] = x[m][:, ::-1, :]
    m = rng.random(n) < 0.3; x[m] = x[m].transpose(0, 2, 1, 3)
    # luminosite multiplicative + additive
    lum = rng.uniform(0.75, 1.30, (n, 1, 1, 1)).astype(np.float32)
    add = rng.uniform(-10, 10, (n, 1, 1, 1)).astype(np.float32)
    x = x * lum + add
    # contraste autour de la moyenne par image/canal
    moy = x.mean(axis=(1, 2), keepdims=True)
    con = rng.uniform(0.75, 1.25, (n, 1, 1, 1)).astype(np.float32)
    x = (x - moy) * con + moy
    # gamma
    gam = rng.uniform(0.80, 1.25, (n, 1, 1, 1)).astype(np.float32)
    x = 255.0 * np.power(np.clip(x, 0, 255) / 255.0, gam)
    # saturation : melange avec le gris
    gris = x.mean(axis=3, keepdims=True)
    sat = rng.uniform(0.60, 1.40, (n, 1, 1, 1)).astype(np.float32)
    x = gris + (x - gris) * sat
    # bruit gaussien sur une partie
    m = rng.random(n) < 0.30
    if m.any():
        sigma = rng.uniform(3, 12, (m.sum(), 1, 1, 1)).astype(np.float32)
        x[m] += rng.normal(0, 1, x[m].shape).astype(np.float32) * sigma
    x = np.clip(x, 0, 255).astype(np.uint8)
    # flou gaussien leger sur une partie
    idx = np.where(rng.random(n) < 0.20)[0]
    for i in idx:
        x[i] = cv2.GaussianBlur(x[i], (3, 3), 0)
    return x


# ---------------------------------------------------------------- mesures
def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def appliquer_temperature(proba, T):
    return 1.0 / (1.0 + np.exp(-logit(proba) / T))


def ajuster_temperature(proba_val, y_val):
    from scipy.optimize import minimize_scalar
    def nll(T):
        p = np.clip(appliquer_temperature(proba_val, T), 1e-6, 1 - 1e-6)
        return -np.mean(y_val * np.log(p) + (1 - y_val) * np.log(1 - p))
    return float(minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)


def ece(proba, y, n_bins=10):
    bornes = np.linspace(0, 1, n_bins + 1); total = 0.0
    for i in range(n_bins):
        m = (proba >= bornes[i]) & (proba < bornes[i + 1] if i < n_bins - 1 else proba <= bornes[i + 1])
        if m.sum():
            total += m.sum() / len(proba) * abs(proba[m].mean() - y[m].mean())
    return float(total)


def mesures(y, proba, seuil=0.5):
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
    pred = (proba >= seuil).astype(int)
    return dict(
        accuracy=float(accuracy_score(y, pred)),
        precision=float(precision_score(y, pred, zero_division=0)),
        recall=float(recall_score(y, pred, zero_division=0)),
        f1=float(f1_score(y, pred, zero_division=0)),
        auc=float(roc_auc_score(y, proba)),
        seuil=float(seuil),
        matrice_confusion=confusion_matrix(y, pred).tolist(),  # [[TN,FP],[FN,TP]]
    )


def letterbox_depuis_fichier(chemin):
    import cv2
    from PIL import Image
    im = np.asarray(Image.open(chemin).convert("RGB"))
    h, w = im.shape[:2]
    e = min(TAILLE / w, TAILLE / h)
    nl, nh = max(1, round(w * e)), max(1, round(h * e))
    im = cv2.resize(im, (nl, nh), cv2.INTER_AREA if e < 1 else cv2.INTER_CUBIC)
    haut, gauche = (TAILLE - nh) // 2, (TAILLE - nl) // 2
    return np.pad(im, ((haut, TAILLE - nh - haut), (gauche, TAILLE - nl - gauche), (0, 0)),
                  mode="reflect").astype(np.uint8)


def mahalanobis_params(emb_train, y_train):
    """Centroides de classes + precision reticisee (covariance intra-classe)."""
    emb = emb_train.astype(np.float64)
    c0 = emb[y_train == 0].mean(axis=0); c1 = emb[y_train == 1].mean(axis=0)
    centre = np.where(y_train[:, None] == 1, c1, c0)
    Xc = emb - centre
    cov = (Xc.T @ Xc) / (len(emb) - 2)
    d = cov.shape[0]
    alpha = 0.10  # retrecissement vers (trace/d) I
    cov_r = (1 - alpha) * cov + alpha * (np.trace(cov) / d) * np.eye(d)
    precision = np.linalg.inv(cov_r)
    return c0, c1, precision


def distances_mahalanobis(emb, c0, c1, precision):
    emb = emb.astype(np.float64)
    def d_a(centre):
        diff = emb - centre
        return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", diff, precision, diff), 0.0))
    return np.minimum(d_a(c0), d_a(c1))


CONSIGNES_CORRUPTION = {}


def corrompre(X, nom, rng):
    import cv2
    x = X.astype(np.float32)
    if nom == "luminosite_x0.70":
        x = x * 0.70
    elif nom == "luminosite_x1.35":
        x = x * 1.35
    elif nom == "contraste_x0.70":
        moy = x.mean(axis=(1, 2), keepdims=True); x = (x - moy) * 0.70 + moy
    elif nom == "bruit_gaussien_s15":
        x = x + rng.normal(0, 15, x.shape).astype(np.float32)
    elif nom == "flou_gaussien_5x5":
        xu = np.clip(x, 0, 255).astype(np.uint8)
        for i in range(len(xu)):
            xu[i] = cv2.GaussianBlur(xu[i], (5, 5), 0)
        return xu
    elif nom == "niveaux_de_gris":
        g = x.mean(axis=3, keepdims=True); return np.repeat(g, 3, axis=3).clip(0, 255).astype(np.uint8)
    else:
        raise ValueError(nom)
    return np.clip(x, 0, 255).astype(np.uint8)


def figures_communes(DST, y_val, p_val, y_test, p_test, hist_loss, hist_auc, titre_hist):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, confusion_matrix
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].plot(hist_loss, label="train"); ax[0].plot(np.nan_to_num(hist_auc), label="val AUC")
    ax[0].set_title(titre_hist); ax[0].legend(); ax[0].grid(alpha=.3)
    for yy, pp, lab in [(y_val, p_val, "validation"), (y_test, p_test, "test externe")]:
        fpr, tpr, _ = roc_curve(yy, pp); ax[1].plot(fpr, tpr, label=lab)
    ax[1].plot([0, 1], [0, 1], "--", color="grey"); ax[1].set_xlabel("FPR"); ax[1].set_ylabel("TPR")
    ax[1].set_title("ROC"); ax[1].legend(); ax[1].grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(DST, "courbes_entrainement_roc.png"), dpi=130); plt.close()
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.4))
    for a, (yy, pp) in zip(ax, [(y_val, p_val), (y_test, p_test)]):
        cm = confusion_matrix(yy, (pp >= 0.5).astype(int))
        a.imshow(cm, cmap="Blues"); a.set_title("validation" if a is ax[0] else "test externe")
        a.set_xlabel("prediction"); a.set_ylabel("verite")
        for i in range(2):
            for j in range(2):
                a.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.tight_layout(); plt.savefig(os.path.join(DST, "matrices_confusion.png"), dpi=130); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--framework", choices=["keras", "pytorch"], required=True)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    fw = args.framework
    t0 = time.time()
    DST = os.path.join(DST_TL, "tensorflow" if fw == "keras" else "pytorch")
    if os.path.isdir(DST):  # repartir propre (l'ancien Keras est backuppe a part)
        shutil.rmtree(DST)
    os.makedirs(DST, exist_ok=True)
    print(f"[{horloge(t0)}] framework={fw} quick={args.quick} DST={DST}", flush=True)

    infos = json.load(open(os.path.join(BASE, "stats_preparation.json"), encoding="utf-8"))
    X_train, y_train = charger("train")
    X_val, y_val = charger("val")
    X_test, y_test = charger("externe")
    print(f"[{horloge(t0)}] train {X_train.shape} val {X_val.shape} externe {X_test.shape}", flush=True)

    epochs_max = 3 if args.quick else 40

    def sous_ensemble_stratifie(y, n):
        """Les tenseurs sont groupes par classe : un prefixe ne contient qu'une classe."""
        if n >= len(y):
            return np.arange(len(y))
        rng_ss = np.random.default_rng(GRAINE)
        n1 = int(round(n * float(y.mean())))
        i1 = rng_ss.choice(np.where(y == 1)[0], size=n1, replace=False)
        i0 = rng_ss.choice(np.where(y == 0)[0], size=n - n1, replace=False)
        return np.sort(np.concatenate([i0, i1]))

    idx_tr = sous_ensemble_stratifie(y_train, 1024 if args.quick else len(y_train))
    idx_va = sous_ensemble_stratifie(y_val, 512 if args.quick else len(y_val))
    Xtr, ytr = X_train[idx_tr], y_train[idx_tr]
    Xva, yva = X_val[idx_va], y_val[idx_va]

    # -------------------------------------------------------- backbone + embeddings
    if fw == "keras":
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        import tensorflow as tf, keras
        tf.keras.utils.set_random_seed(GRAINE)
        backbone = keras.applications.MobileNetV2(weights="imagenet", include_top=False,
                                                   input_shape=(TAILLE, TAILLE, 3))
        backbone.trainable = False
        entree = keras.Input((TAILLE, TAILLE, 3), name="image")
        x = keras.layers.Rescaling(2.0, offset=-1.0, name="preprocess_mobilenetv2")(entree)
        feats = backbone(x, training=False)
        emb_model = keras.Model(entree, keras.layers.GlobalAveragePooling2D(name="pooling_global")(feats))
        print(f"[{horloge(t0)}] Keras backbone fige: trainables={len(backbone.trainable_weights)}", flush=True)

        def embeddings(X, etiquette):
            sorties = []
            for d in range(0, len(X), 256):
                lot = X[d:d + 256].astype(np.float32) / 255.0
                sorties.append(emb_model.predict(lot, batch_size=256, verbose=0))
                if (d // 256) % 20 == 0:
                    print(f"[{horloge(t0)}] embeddings {etiquette}: {min(d + 256, len(X))}/{len(X)}", flush=True)
            return np.concatenate(sorties).astype(np.float32)
    else:
        import torch
        import torch.nn as nn
        from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
        torch.manual_seed(GRAINE); torch.set_num_threads(4)

        class CrackCNNTransfert(nn.Module):
            def __init__(self, backbone_feats):
                super().__init__()
                self.backbone = backbone_feats
                self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
                self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
                self.pooling = nn.AdaptiveAvgPool2d(1)
                self.tete = nn.Sequential(nn.Linear(1280, 32), nn.ReLU(), nn.Dropout(0.20), nn.Linear(32, 1))
            def embedding(self, image):
                x = (image - self.img_mean) / self.img_std
                return self.pooling(self.backbone(x)).flatten(1)
            def forward(self, image):
                return self.tete(self.embedding(image))

        modele_t = CrackCNNTransfert(mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1).features)
        for p in modele_t.backbone.parameters():
            p.requires_grad = False
        modele_t.eval()

        def embeddings(X, etiquette):
            sorties = []
            with torch.no_grad():
                for d in range(0, len(X), 256):
                    lot = torch.from_numpy(np.ascontiguousarray(
                        X[d:d + 256].transpose(0, 3, 1, 2)).astype(np.float32) / 255.0)
                    sorties.append(modele_t.embedding(lot).numpy())
                    if (d // 256) % 20 == 0:
                        print(f"[{horloge(t0)}] embeddings {etiquette}: {min(d + 256, len(X))}/{len(X)}", flush=True)
            return np.concatenate(sorties).astype(np.float32)

    emb_tr_propre = embeddings(Xtr, "train propre")
    rng_aug = np.random.default_rng(1234)
    morceaux = []
    for d in range(0, len(Xtr), 1024):
        morceaux.append(augmenter_lot(Xtr[d:d + 1024], rng_aug))
    Xtr_aug = np.concatenate(morceaux)
    print(f"[{horloge(t0)}] copie augmentee generee", flush=True)
    emb_tr_aug = embeddings(Xtr_aug, "train augmente")
    del Xtr_aug, morceaux
    emb_va = embeddings(Xva, "validation")
    emb_te = embeddings(X_test, "test externe")
    print(f"[{horloge(t0)}] embeddings ok: train_propre={emb_tr_propre.shape} aug={emb_tr_aug.shape} "
          f"val={emb_va.shape} test={emb_te.shape}", flush=True)
    np.savez_compressed(os.path.join(DST, "embeddings_cache.npz"),
                        train_propre=emb_tr_propre, train_augmente=emb_tr_aug, val=emb_va, test_ext=emb_te)

    emb_entrainement = np.concatenate([emb_tr_propre, emb_tr_aug])
    y_entrainement = np.concatenate([ytr, ytr])

    # -------------------------------------------------------- tete sur embeddings
    if fw == "keras":
        import tensorflow as tf, keras
        ent_tete = keras.Input((1280,), name="embedding")
        h = keras.layers.Dense(32, activation="relu", name="tete_dense")(ent_tete)
        h = keras.layers.Dropout(0.20, name="tete_drop")(h)
        sor_tete = keras.layers.Dense(1, activation="sigmoid", name="probabilite")(h)
        tete_model = keras.Model(ent_tete, sor_tete, name="tete")
        tete_model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
                           metrics=[keras.metrics.AUC(name="auc")])
        callbacks = [
            keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=6,
                                          restore_best_weights=True, verbose=1),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6, verbose=1),
        ]
        hist = tete_model.fit(emb_entrainement, y_entrainement, batch_size=256, epochs=epochs_max,
                              validation_data=(emb_va, yva), callbacks=callbacks, verbose=2)
        hist_loss = hist.history["loss"]; hist_val_loss = hist.history["val_loss"]
        hist_auc = hist.history.get("auc", []); hist_val_auc = hist.history["val_auc"]
        p_val_brute = tete_model.predict(emb_va, verbose=0).ravel()
        w_dense = tete_model.get_layer("tete_dense").get_weights()
        w_sortie = tete_model.get_layer("probabilite").get_weights()
        # modele complet + injection des poids de la tete
        entree = keras.Input((TAILLE, TAILLE, 3), name="image")
        x = keras.layers.Rescaling(2.0, offset=-1.0, name="preprocess_mobilenetv2")(entree)
        f2 = backbone(x, training=False)
        x = keras.layers.GlobalAveragePooling2D(name="pooling_global")(f2)
        x = keras.layers.Dense(32, activation="relu", name="tete_dense")(x)
        x = keras.layers.Dropout(0.20, name="tete_drop")(x)
        sortie = keras.layers.Dense(1, activation="sigmoid", name="probabilite")(x)
        modele = keras.Model(entree, sortie, name="crack_cnn_mobilenetv2_keras")
        modele.get_layer("tete_dense").set_weights(w_dense)
        modele.get_layer("probabilite").set_weights(w_sortie)
        backbone_ref = backbone

        def probas_brutes(X, etiquette=""):
            sorties = []
            for d in range(0, len(X), 256):
                sorties.append(modele.predict(X[d:d + 256].astype(np.float32) / 255.0,
                                              batch_size=256, verbose=0).ravel())
            return np.concatenate(sorties)

        def embedding_depuis_uint8(X):
            return emb_model.predict(X.astype(np.float32) / 255.0, batch_size=256, verbose=0).astype(np.float32)

    else:
        import torch
        import torch.nn as nn
        from sklearn.metrics import roc_auc_score
        tete = nn.Sequential(nn.Linear(1280, 32), nn.ReLU(), nn.Dropout(0.20), nn.Linear(32, 1))
        opt = torch.optim.Adam(tete.parameters(), lr=1e-3)
        perte = nn.BCEWithLogitsLoss()
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.3, patience=2, min_lr=1e-6)
        Xt_emb = torch.from_numpy(emb_entrainement); yt_emb = torch.from_numpy(y_entrainement)
        Xv_emb = torch.from_numpy(emb_va)
        rng_t = np.random.default_rng(GRAINE)
        hist_loss, hist_val_loss, hist_auc, hist_val_auc = [], [], [], []
        meilleur_auc, sans_progres, patience = -1.0, 0, 6
        meilleur_etat = copy.deepcopy(tete.state_dict())
        for epoch in range(epochs_max):
            tete.train()
            ordre = rng_t.permutation(len(Xt_emb))
            total, n = 0.0, 0
            for d in range(0, len(ordre), 256):
                idx = ordre[d:d + 256]
                xb, yb = Xt_emb[idx], yt_emb[idx]
                opt.zero_grad()
                l = perte(tete(xb).squeeze(1), yb)
                l.backward(); opt.step()
                total += float(l.detach()) * len(yb); n += len(yb)
            tete.eval()
            with torch.no_grad():
                pv = torch.sigmoid(tete(Xv_emb).squeeze(1)).numpy()
                vl = float(perte(tete(Xv_emb).squeeze(1), torch.from_numpy(yva)))
            auc_va = float(roc_auc_score(yva, pv))
            sched.step(vl)
            hist_loss.append(total / n); hist_val_loss.append(vl)
            hist_auc.append(0.0); hist_val_auc.append(auc_va)
            print(f"[{horloge(t0)}] tete epoch {epoch + 1} loss={total / n:.4f} val_loss={vl:.4f} val_auc={auc_va:.4f}", flush=True)
            if auc_va > meilleur_auc:
                meilleur_auc, sans_progres = auc_va, 0
                meilleur_etat = copy.deepcopy(tete.state_dict())
            else:
                sans_progres += 1
                if sans_progres >= patience:
                    print("arret anticipe tete", flush=True); break
        tete.load_state_dict(meilleur_etat)
        modele_t.tete.load_state_dict(tete.state_dict())
        modele_t.eval()
        for p in modele_t.parameters():
            p.requires_grad = False
        modele = modele_t
        with torch.no_grad():
            p_val_brute = torch.sigmoid(tete(Xv_emb).squeeze(1)).numpy()

        def probas_brutes(X, etiquette=""):
            sorties = []
            with torch.no_grad():
                for d in range(0, len(X), 256):
                    lot = torch.from_numpy(np.ascontiguousarray(
                        X[d:d + 256].transpose(0, 3, 1, 2)).astype(np.float32) / 255.0)
                    sorties.append(torch.sigmoid(modele(lot).squeeze(1)).numpy())
            return np.concatenate(sorties)

        def embedding_depuis_uint8(X):
            sorties = []
            with torch.no_grad():
                for d in range(0, len(X), 256):
                    lot = torch.from_numpy(np.ascontiguousarray(
                        X[d:d + 256].transpose(0, 3, 1, 2)).astype(np.float32) / 255.0)
                    sorties.append(modele.embedding(lot).numpy())
            return np.concatenate(sorties).astype(np.float32)

    # parite tete(embedding) vs modele complet sur 300 images de validation
    p_complet_300 = probas_brutes(Xva[:300])
    ecart_parite = float(np.max(np.abs(p_complet_300 - p_val_brute[:300])))
    print(f"[{horloge(t0)}] parite tete vs modele complet (300 val): ecart max={ecart_parite:.2e}", flush=True)
    assert ecart_parite < 1e-4, "parite tete/modele complet insuffisante"

    # -------------------------------------------------------- calibration + seuils (validation)
    p_val_brute = probas_brutes(Xva, "val")
    T = ajuster_temperature(p_val_brute, yva)
    p_val = appliquer_temperature(p_val_brute, T)
    ece_avant, ece_apres = ece(p_val_brute, yva), ece(p_val, yva)
    from sklearn.metrics import roc_curve
    _fpr, _tpr, _seuils = roc_curve(yva, p_val)
    _j = np.argmax(_tpr - _fpr)
    seuil_val = float(_seuils[_j]); youden_val = float(_tpr[_j] - _fpr[_j])
    print(f"[{horloge(t0)}] T={T:.4f} ECE val avant={ece_avant:.4f} apres={ece_apres:.4f} "
          f"seuil_Youden(val)={seuil_val:.4f} J={youden_val:.4f}", flush=True)

    # -------------------------------------------------------- robustesse (corruptions, validation)
    rng_sub = np.random.default_rng(GRAINE)
    n_par_classe = 100 if args.quick else 600
    idx_pos = rng_sub.choice(np.where(yva == 1)[0], size=min(n_par_classe, (yva == 1).sum()), replace=False)
    idx_neg = rng_sub.choice(np.where(yva == 0)[0], size=min(n_par_classe, (yva == 0).sum()), replace=False)
    idx_sub = np.sort(np.concatenate([idx_pos, idx_neg]))
    Xsub, ysub = Xva[idx_sub], yva[idx_sub]
    p_sub_propre = appliquer_temperature(probas_brutes(Xsub), T)
    corruptions = {}
    noms_corr = ["luminosite_x0.70", "luminosite_x1.35", "contraste_x0.70",
                 "bruit_gaussien_s15", "flou_gaussien_5x5", "niveaux_de_gris"]
    if args.quick:
        noms_corr = noms_corr[:3]
    rng_corr = np.random.default_rng(777)
    base_sub = mesures(ysub, p_sub_propre)
    corruptions["propre_sous_echantillon_val"] = base_sub
    for nom in noms_corr:
        Xc = corrompre(Xsub, nom, rng_corr)
        pc = appliquer_temperature(probas_brutes(Xc), T)
        corruptions[nom] = mesures(ysub, pc)
        print(f"[{horloge(t0)}] corruption {nom}: acc={corruptions[nom]['accuracy']:.4f} "
              f"f1={corruptions[nom]['f1']:.4f} auc={corruptions[nom]['auc']:.4f}", flush=True)

    # -------------------------------------------------------- OOD (seuils sur validation)
    # Reference = distribution d'entrainement complete (propre + augmentee) :
    # les centroides/covariance doivent couvrir les variantes photometriques
    # vues a l'entrainement ; le seuil reste fixe sur la validation seule.
    c0, c1, precision = mahalanobis_params(emb_entrainement, y_entrainement)
    d_val = distances_mahalanobis(emb_va, c0, c1, precision)
    d_test = distances_mahalanobis(emb_te, c0, c1, precision)
    thr_maha = float(np.quantile(d_val, 0.95))
    conf_val = np.maximum(p_val, 1 - p_val)
    thr_conf = float(np.quantile(conf_val, 0.05))

    def verdicts(emb, proba_cal):
        dmin = distances_mahalanobis(emb, c0, c1, precision)
        conf = np.maximum(proba_cal, 1 - proba_cal)
        return dict(distance_mahalanobis=dmin, confiance=conf,
                    rejet_maha=(dmin > thr_maha), rejet_conf=(conf < thr_conf),
                    rejet_combine=(dmin > thr_maha) | (conf < thr_conf))

    v_val = verdicts(emb_va, p_val)
    print(f"[{horloge(t0)}] OOD seuils: maha={thr_maha:.3f} conf={thr_conf:.4f} | "
          f"acceptation val: maha={1 - v_val['rejet_maha'].mean():.3f} conf={1 - v_val['rejet_conf'].mean():.3f} "
          f"combine={1 - v_val['rejet_combine'].mean():.3f}", flush=True)

    ood_images = []
    if os.path.isdir(DOSSIER_OOD):
        for nom in sorted(os.listdir(DOSSIER_OOD)):
            if not nom.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            img = letterbox_depuis_fichier(os.path.join(DOSSIER_OOD, nom))
            emb_i = embedding_depuis_uint8(img[None])
            p_brute_i = float(probas_brutes(img[None])[0])
            p_cal_i = float(appliquer_temperature(np.array([p_brute_i]), T)[0])
            v = verdicts(emb_i, np.array([p_cal_i]))
            ood_images.append(dict(
                fichier=nom, proba_brute=p_brute_i, proba_calibree=p_cal_i,
                confiance=float(v["confiance"][0]), distance_mahalanobis=float(v["distance_mahalanobis"][0]),
                rejet_mahalanobis=bool(v["rejet_maha"][0]), rejet_confiance=bool(v["rejet_conf"][0]),
                verdict="hors domaine" if bool(v["rejet_combine"][0]) else "acceptee"))
            print(f"[{horloge(t0)}] OOD {nom}: p_cal={p_cal_i:.4f} conf={float(v['confiance'][0]):.4f} "
                  f"d_maha={float(v['distance_mahalanobis'][0]):.2f} -> {ood_images[-1]['verdict']}", flush=True)
    np.savez_compressed(os.path.join(DST, "ood_params.npz"),
                        centroides=np.stack([c0, c1]).astype(np.float32),
                        precision=precision.astype(np.float32),
                        seuil_distance_mahalanobis=np.float32(thr_maha),
                        seuil_confiance=np.float32(thr_conf),
                        temperature=np.float32(T))
    acceptance = dict(
        validation=dict(mahalanobis=float(1 - v_val["rejet_maha"].mean()),
                        confiance=float(1 - v_val["rejet_conf"].mean()),
                        combine=float(1 - v_val["rejet_combine"].mean())),
    )

    # -------------------------------------------------------- test externe (une seule fois)
    p_test_brute = probas_brutes(X_test, "test")
    p_test = appliquer_temperature(p_test_brute, T)
    met_val = mesures(yva, p_val); met_val["jeu"] = "validation interne"
    met_test = mesures(y_test, p_test); met_test["jeu"] = "test externe"
    met_test_sv = mesures(y_test, p_test, seuil=seuil_val); met_test_sv["jeu"] = "test externe (seuil Youden validation)"
    met_val_sv = mesures(yva, p_val, seuil=seuil_val)
    v_test = verdicts(emb_te, p_test)
    acceptance["test_externe"] = dict(mahalanobis=float(1 - v_test["rejet_maha"].mean()),
                                      confiance=float(1 - v_test["rejet_conf"].mean()),
                                      combine=float(1 - v_test["rejet_combine"].mean()))
    print(f"[{horloge(t0)}] TEST EXTERNE acc={met_test['accuracy']:.4f} prec={met_test['precision']:.4f} "
          f"rec={met_test['recall']:.4f} f1={met_test['f1']:.4f} auc={met_test['auc']:.4f} "
          f"ECEcal={ece(p_test, y_test):.4f} ECEbrute={ece(p_test_brute, y_test):.4f} | "
          f"acceptation externe={acceptance['test_externe']['combine']:.3f}", flush=True)

    figures_communes(DST, yva, p_val, y_test, p_test, hist_loss, hist_val_auc,
                     f"Courbes tete ({fw}) aac val"[:40])
    with open(os.path.join(DST, "historique_tete.csv"), "w", encoding="utf-8") as f:
        f.write("epoch,loss,val_loss,auc,val_auc\n")
        for i in range(len(hist_loss)):
            f.write(f"{i + 1},{hist_loss[i]},{hist_val_loss[i]},{hist_auc[i]},{hist_val_auc[i]}\n")
    # graphique robustesse
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    noms = list(corruptions.keys())
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.bar(noms, [corruptions[n]["accuracy"] for n in noms], color="#4c78a8")
    ax.bar(noms, [corruptions[n]["auc"] for n in noms], alpha=.45, color="#f58518")
    ax.set_ylim(0, 1.05); ax.set_ylabel("accuracy (barre pleine) / AUC (translucide)")
    ax.set_title("Robustesse - corruptions sur sous-echantillon de validation")
    plt.xticks(rotation=30, ha="right"); plt.tight_layout()
    plt.savefig(os.path.join(DST, "robustesse_corruptions_val.png"), dpi=130); plt.close()

    # -------------------------------------------------------- Grad-CAM
    try:
        indices = np.where(y_test == 1)[0][:2].tolist() + np.where(y_test == 0)[0][:2].tolist()
        if fw == "keras":
            import tensorflow as tf, keras, cv2
            ent_cam = keras.Input((TAILLE, TAILLE, 3), name="image_cam")
            xc = modele.get_layer("preprocess_mobilenetv2")(ent_cam)
            cartes = backbone_ref(xc, training=False)
            xp = modele.get_layer("pooling_global")(cartes)
            xp = modele.get_layer("tete_dense")(xp)
            xp = modele.get_layer("tete_drop")(xp, training=False)
            sor = modele.get_layer("probabilite")(xp)
            modele_cam = keras.Model(ent_cam, [cartes, sor])
            def grad_cam(img):
                lot = (img.astype(np.float32) / 255.0)[None]
                with tf.GradientTape() as tape:
                    cartes_v, score = modele_cam(lot, training=False)
                    tape.watch(cartes_v)
                    perte = tf.reduce_mean(score)
                poids = tf.reduce_mean(tape.gradient(perte, cartes_v), axis=(0, 1, 2))
                chaleur = tf.maximum(tf.reduce_sum(cartes_v[0] * poids, axis=-1), 0)
                chaleur = chaleur / (tf.math.reduce_max(chaleur) + 1e-8)
                return cv2.resize(chaleur.numpy(), (TAILLE, TAILLE))
        else:
            import torch, torch.nn.functional as F, cv2
            cartes_g = {}
            def _hook(m, entree, sortie):
                sortie.retain_grad(); cartes_g["carte"] = sortie
            h = modele.backbone[-1].register_forward_hook(_hook)
            def grad_cam(img):
                modele.zero_grad()
                xb = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)).astype(np.float32) / 255.0)[None]
                xb.requires_grad_(True)
                logit_v = modele(xb).squeeze()
                logit_v.backward()
                grad = cartes_g["carte"].grad
                poids = grad.mean(dim=(2, 3), keepdim=True)
                chaleur = F.relu((poids * cartes_g["carte"]).sum(dim=1, keepdim=True))
                chaleur = F.interpolate(chaleur, (TAILLE, TAILLE), mode="bilinear", align_corners=False)[0, 0]
                chaleur = chaleur.detach().numpy()
                return (chaleur - chaleur.min()) / (chaleur.max() - chaleur.min() + 1e-8)
            try:
                _ = grad_cam(X_test[indices[0]])
            finally:
                pass
            # hook retire apres la figure ci-dessous via flag
        fig, ax = plt.subplots(len(indices), 2, figsize=(6, 2 * len(indices)))
        for rangee, i in enumerate(indices):
            ax[rangee, 0].imshow(X_test[i]); ax[rangee, 0].set_title(f"externe y={int(y_test[i])}")
            ax[rangee, 1].imshow(X_test[i]); ax[rangee, 1].imshow(grad_cam(X_test[i]), cmap="jet", alpha=0.45)
            ax[rangee, 1].set_title("Grad-CAM")
            for a in ax[rangee]:
                a.axis("off")
        plt.tight_layout(); plt.savefig(os.path.join(DST, "gradcam.png"), dpi=130); plt.close()
        if fw != "keras":
            h.remove()
        print(f"[{horloge(t0)}] Grad-CAM ecrit", flush=True)
    except Exception as e:
        print(f"[{horloge(t0)}] Grad-CAM non produit: {type(e).__name__}: {str(e)[:250]}", flush=True)

    # -------------------------------------------------------- exports natifs + ONNX
    fichiers_hash = {}
    if fw == "keras":
        import tensorflow as tf, keras
        modele.save(os.path.join(DST, "model.keras"))
        shutil.copyfile(os.path.join(DST, "model.keras"), os.path.join(DST, "best.keras"))
        modele.save_weights(os.path.join(DST, "model.weights.h5"))
        saved = os.path.join(DST, "saved_model")
        if os.path.isdir(saved):
            shutil.rmtree(saved)
        modele.export(saved)
        import tf2onnx, onnx, onnxruntime as ort
        chemin_onnx = os.path.join(DST, "model.onnx")
        signature = (tf.TensorSpec((None, TAILLE, TAILLE, 3), tf.float32, name="image"),)
        modele_onnx, _ = tf2onnx.convert.from_keras(modele, input_signature=signature, opset=17)
        onnx.save(modele_onnx, chemin_onnx); onnx.checker.check_model(chemin_onnx)
        session = ort.InferenceSession(chemin_onnx, providers=["CPUExecutionProvider"])
        lot = Xva[:200].astype(np.float32) / 255.0
        ecart_onnx = float(np.max(np.abs(session.run(None, {session.get_inputs()[0].name: lot})[0].ravel()
                                         - modele.predict(lot, verbose=0).ravel())))
        print(f"[{horloge(t0)}] ONNX Keras ecart max vs natif: {ecart_onnx:.2e}", flush=True)
        assert ecart_onnx < 1e-4
        try:
            modele.export(os.path.join(DST, "model.tflite"), format="litert",
                          optimizations=[tf.lite.Optimize.DEFAULT])
            print(f"[{horloge(t0)}] TFLite ecrit", flush=True)
        except Exception as e:
            print(f"[{horloge(t0)}] TFLite non produit: {type(e).__name__} {str(e)[:200]}", flush=True)
        versions = dict(tensorflow=tf.__version__, keras=keras.__version__, onnx=onnx.__version__,
                        onnxruntime=ort.__version__, python=platform.python_version())
        entree_meta = dict(taille=[TAILLE, TAILLE, 3], layout="NHWC", dtype="float32", plage=[0, 1],
                           preprocessing="image URL 128x128 letterbox+reflexion en uint8 -> float32/255 (app), puis Rescaling(2, offset=-1) DANS le graphe Keras/ONNX ; backbone fige en inference (BatchNorm eval)",
                           nom_entree_modele="image")
        sortie_meta = dict(nom="probabilite", activation="sigmoid(z) BRUTE dans le graphe", seuil=0.5,
                           interpretation="probabilite brute de fissure ; appliquer la temperature (calibration) avant le seuil dans l'application")
        sauvegarde_meta = dict(
            format_principal="model.keras (Keras 3, architecture+poids) charge par keras.models.load_model",
            formats=["model.keras", "best.keras (copie identique du meilleur modele final)", "model.weights.h5 (poids seuls, methode save_weights)",
                     "saved_model/ (TF SavedModel, modele.export)", "model.tflite (LiteRT, DEFAULT)", "model.onnx (NHWC, opset 17, preprocessing inclus)"],
            onnx_ecart_max_vs_natif=ecart_onnx, onnx_layout="NHWC")
    else:
        import torch
        import torch.nn as nn
        from safetensors.torch import save_file as safetensors_save
        etat = {k: v.detach().contiguous() for k, v in modele.state_dict().items()}
        safetensors_save(etat, os.path.join(DST, "model.safetensors"))
        torch.save(modele.state_dict(), os.path.join(DST, "model_state_dict.pt"))
        # definition autonome du modele (importee par l'app Streamlit)
        source_modele = '''"""Definition autonome du modele PyTorch transfert learning (backbone fige).
Importee par app_streamlit.py ; poids charges depuis model.safetensors (aucune dependance a ce script d'entrainement)."""
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2


class CrackCNNTransfert(nn.Module):
    def __init__(self, backbone_feats):
        super().__init__()
        self.backbone = backbone_feats
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.pooling = nn.AdaptiveAvgPool2d(1)
        self.tete = nn.Sequential(nn.Linear(1280, 32), nn.ReLU(), nn.Dropout(0.20), nn.Linear(32, 1))

    def embedding(self, image):
        x = (image - self.img_mean) / self.img_std
        return self.pooling(self.backbone(x)).flatten(1)

    def forward(self, image):
        """image float32 [0,1] NCHW -> logit (1 colonne). Sigmoid applique dans l'export ONNX / par l'app."""
        return self.tete(self.embedding(image))


def construire_modele():
    """Backbone SANS poids telecharges : tous les poids (ImageNet fige + tete) viennent du safetensors."""
    return CrackCNNTransfert(mobilenet_v2(weights=None).features)
'''
        with open(os.path.join(DST, "modele_pytorch.py"), "w", encoding="utf-8") as f:
            f.write(source_modele)

        class ModeleExport(nn.Module):
            def __init__(self, m):
                super().__init__(); self.m = m
            def forward(self, image):
                return torch.sigmoid(self.m(image))
        modele_export = ModeleExport(modele).eval()
        exemple = torch.zeros(1, 3, TAILLE, TAILLE)
        chemin_onnx = os.path.join(DST, "model.onnx")
        export_ok = False
        # 1) exporter historique (TorchScript) : rapide, fichier ONNX unique
        try:
            with torch.no_grad():
                torch.onnx.export(modele_export, (exemple,), chemin_onnx, dynamo=False, opset_version=17,
                                  input_names=["image"], output_names=["probabilite"],
                                  dynamic_axes={"image": {0: "batch"}, "probabilite": {0: "batch"}})
            export_ok = True
            print(f"[{horloge(t0)}] ONNX exporter historique ecrit", flush=True)
        except Exception as e:
            print(f"[{horloge(t0)}] exporter historique indisponible ({type(e).__name__}: {str(e)[:150]}), repli dynamo", flush=True)
            for extra in [chemin_onnx, chemin_onnx + ".data"]:
                if os.path.exists(extra):
                    os.remove(extra)
            programme = torch.onnx.export(modele_export, (exemple,), chemin_onnx, dynamo=True,
                                          dynamic_shapes={"image": {0: "batch"}}, opset_version=18)
            programme.save(chemin_onnx)
            export_ok = True
            print(f"[{horloge(t0)}] ONNX dynamo ecrit", flush=True)
        import onnx, onnxruntime as ort
        onnx.checker.check_model(chemin_onnx)
        _m_onnx = onnx.load(chemin_onnx)
        opset_reel = int(_m_onnx.opset_import[0].version)
        session = ort.InferenceSession(chemin_onnx, providers=["CPUExecutionProvider"])
        lot = np.ascontiguousarray(Xva[:200].transpose(0, 3, 1, 2)).astype(np.float32) / 255.0
        with torch.no_grad():
            ref_torch = torch.sigmoid(modele(torch.from_numpy(lot)).squeeze(1)).numpy()
        ecart_onnx = float(np.max(np.abs(session.run(None, {session.get_inputs()[0].name: lot})[0].ravel() - ref_torch)))
        print(f"[{horloge(t0)}] ONNX PyTorch ecart max vs natif: {ecart_onnx:.2e}", flush=True)
        assert ecart_onnx < 1e-4
        pt2_ok = False
        try:
            e = torch.export.export(modele_export, (exemple,))
            torch.export.save(e, os.path.join(DST, "model.pt2")); pt2_ok = True
            print(f"[{horloge(t0)}] torch.export .pt2 ecrit", flush=True)
        except Exception as e:
            print(f"[{horloge(t0)}] torch.export non produit: {type(e).__name__} {str(e)[:200]}", flush=True)
        versions = dict(torch=torch.__version__, torchvision=__import__("torchvision").__version__,
                        onnx=onnx.__version__, onnxruntime=ort.__version__, python=platform.python_version())
        entree_meta = dict(taille=[TAILLE, TAILLE, 3], layout="NCHW", dtype="float32", plage=[0, 1],
                           preprocessing="image URL 128x128 letterbox+reflexion en uint8 -> float32/255 NCHW (app), puis normalisation ImageNet DANS le graphe (buffers img_mean/img_std) ; backbone fige en eval",
                           nom_entree_modele="image")
        sortie_meta = dict(nom="probabilite (ONNX) / logit (modele natif PyTorch)", activation="sigmoid dans l'export ONNX ; le modele natif retourne le logit, l'app applique sigmoid puis la temperature",
                           seuil=0.5, interpretation="probabilite brute de fissure (apres sigmoid)")
        formats = ["model.safetensors (poids complets backbone+tete, format recommande)", "model_state_dict.pt (torch.save, chargement weights_only=True)",
                   "modele_pytorch.py (definition de la classe, importee par l'app)", "model.onnx (+model.onnx.data si export dynamo, a deployer ensemble)"]
        if pt2_ok:
            formats.append("model.pt2 (torch.export)")
        sauvegarde_meta = dict(
            format_principal="model.safetensors charge via modele_pytorch.construire_modele() + safetensors.torch.load_file (sans pickle)",
            formats=formats, onnx_ecart_max_vs_natif=ecart_onnx, onnx_layout="NCHW", onnx_opset=opset_reel)
        # recharger en mode app pour verifier l'integrite du safetensors
        sys.path.insert(0, DST)
        import importlib
        mp = importlib.import_module("modele_pytorch")
        from safetensors.torch import load_file
        m2 = mp.construire_modele(); m2.load_state_dict(load_file(os.path.join(DST, "model.safetensors"))); m2.eval()
        with torch.no_grad():
            p2 = torch.sigmoid(m2(torch.from_numpy(np.ascontiguousarray(Xva[:200].transpose(0, 3, 1, 2)).astype(np.float32) / 255.0)).squeeze(1)).numpy()
        ecart_recharge = float(np.max(np.abs(p2 - p_val_brute[:200])))
        print(f"[{horloge(t0)}] verification rechargement safetensors mode app: ecart max={ecart_recharge:.2e}", flush=True)
        assert ecart_recharge < 1e-5
        sauvegarde_meta["verification_rechargement_safetensors_ecart_max"] = ecart_recharge

    # -------------------------------------------------------- metadata + README
    for nom_f in sorted(os.listdir(DST)):
        chemin = os.path.join(DST, nom_f)
        if os.path.isfile(chemin) and nom_f not in ("metadata.json", "README.md", "embeddings_cache.npz"):
            fichiers_hash[nom_f] = sha256(chemin)
    meta = dict(
        tache="classification binaire d'images de route (fissure / pas de fissure), transfert learning MobileNetV2 fige",
        classes=CLASSES,
        backbone="MobileNetV2 ImageNet include_top=False, fige (aucun poids/biais du backbone n'est entraine), BatchNorm en inference",
        meme_architecture_que_baseline=["entree 128x128x3 letterbox reflexion [0,1]", "GlobalAveragePooling / AdaptiveAvgPool2d(1) -> 1280",
                                        "Dense(32, relu) / Linear(1280,32)+ReLU", "Dropout(0.20)", "Dense(1, sigmoid) / Linear(32,1)", "seuil 0.5 (et seuil Youden validation fourni)", "memes classes"],
        framework=("TensorFlow/Keras" if fw == "keras" else "PyTorch/torchvision"),
        entree=entree_meta, sortie=sortie_meta, sauvegarde=sauvegarde_meta,
        calibration=dict(methode="temperature scalaire sur le logit, ajustee sur la validation uniquement ; classification au seuil 0.5 inchangee (signe du logit preserve)",
                         application="p_calibree = sigmoid(logit(p_brute)/T) a appliquer cote application (metadata lu par app_streamlit.py)",
                         temperature=T, ece_validation_avant=ece_avant, ece_validation_apres=ece_apres,
                         ece_test_externe_brute=ece(p_test_brute, y_test), ece_test_externe_calibree=ece(p_test, y_test)),
        seuils=dict(seuil_principal=0.5, seuil_youden_validation=seuil_val, indice_youden_validation=youden_val,
                    note="le seuil Youden n'est calcule que sur la validation ; il n'a jamais servi a choisir le modele"),
        ood=dict(methode="distance de Mahalanobis dans l'espace d'embedding GAP (centroides des 2 classes calcules sur le train propre + copie augmentee, precision = inverse de la covariance intra-classe reticisee alpha=0.10) COMBINEE (OU) a la confiance calibree max(p_cal,1-p_cal)",
                 parametres="ood_params.npz (centroides, matrice de precision 1280x1280, seuils)",
                 seuil_distance_mahalanobis=thr_maha, quantile_mahalanobis_validation=0.95,
                 seuil_confiance=thr_conf, quantile_confiance_validation=0.05,
                 regle_application="HORS DOMAINE si distance_mahalanobis > seuil_distance OU confiance_calibree < seuil_confiance ; sinon classer au seuil 0.5",
                 acceptation=acceptance, images_hors_domaine=ood_images,
                 avertissement="5 images synthetiques seulement (chien, bruit, damier, degrade, uni) : verdicts indicatifs, pas une preuve statistique. L'ancienne regle energie du notebook etait incorrecte pour un logit unique et acceptait les 5 images (voir LISEZ_MOI.md)."),
        metriques=dict(
            validation=met_val,
            validation_seuil_youden=met_val_sv,
            test_externe=met_test,
            test_externe_seuil_youden_validation=met_test_sv,
            robustesse_corruptions_validation=corruptions,
            note_robustesse="corruptions appliquees au sous-echantillon de validation tire a la graine 42 ; le test externe n'a servi ni a l'entrainement, ni a la calibration, ni aux seuils"),
        entrainement=dict(protocole="embeddings GAP du backbone fige calcules une fois (train propre + copie augmentee du meme train), tete seule entrainee sur ces embeddings, EarlyStopping sur val_auc, meilleurs poids restaures ; parite tete/modele complet verifiee",
                          augmentation_copie=["flips H/V p=0.5", "transposition p=0.3", "luminosite xU[0.75,1.30] + U[-10,10]", "contraste xU[0.75,1.25]", "gamma U[0.80,1.25]", "saturation xU[0.60,1.40]", "bruit gaussien sigma U[3,12] p=0.3", "flou 3x3 p=0.2"],
                          epoches_tete=len(hist_loss), batch_tete=256, optimiseur="Adam(1e-3)",
                          graine=GRAINE, backbone_entraine=False, quick=args.quick,
                          n_train_propre=int(len(Xtr)), n_train_augmente=int(len(Xtr)), n_val=int(len(Xva))),
        versions=versions,
        fichiers_sha256=fichiers_hash,
        avertissements=["Le modele exporte retourne la probabilite BRUTE : appliquer la temperature T avant de seuiller (voir calibration.application).",
                        "L'accuracy de validation interne surestime la performance sur un nouveau jeu de donnees : se fier au test externe et aux corruptions de validation.",
                        "Ne jamais utiliser le test externe pour choisir un seuil ou un hyperparametre (seuil Youden fourni = calcule sur la validation)."],
    )
    with open(os.path.join(DST, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"[{horloge(t0)}] metadata.json ecrit", flush=True)

    if fw == "keras":
        readme = """# CNN fissures - transfert learning MobileNetV2 (Keras / TensorFlow)

Backbone MobileNetV2 ImageNet **fige**, tete GAP -> Dense(32, relu) -> Dropout(0.20) -> Dense(1, sigmoid), 2 classes
(`Negatif - pas de fissure` / `Positif - fissure`). Entree : image 128x128 RGB en `[0,1]` (letterbox + reflexion cote application),
`Rescaling(2, offset=-1)` **dans** le graphe. Sortie du modele : probabilite **brute** de fissure.

## Chargement (format propre a Keras)
```python
import keras
m = keras.models.load_model("model.keras")          # architecture + poids
p_brute = float(m.predict(x[None], verbose=0).ravel()[0])   # x float32 [0,1] NHWC
```
Autres formats fournis : `best.keras`, `model.weights.h5` (poids seuls), `saved_model/` (SavedModel), `model.tflite`, `model.onnx` (NHWC, preprocessing inclus).

## Calibration et hors domaine (a appliquer cote application, cf. `metadata.json`)
- `p_cal = sigmoid(logit(p_brute) / T)` avec `T` dans metadata.json, puis seuil 0.5.
- Rejet hors domaine : distance de Mahalanobis sur l'embedding GAP (`ood_params.npz`) OU confiance calibree trop faible -> verdict `hors domaine`.
Voir les metriques validation / test externe / corruptions dans `metadata.json` et l'application `app_streamlit.py`.
"""
    else:
        readme = """# CNN fissures - transfert learning MobileNetV2 (PyTorch)

Backbone MobileNetV2 torchvision **fige** (tete ImageNet retiree), tete AdaptiveAvgPool -> Linear(1280,32) -> ReLU -> Dropout(0.20) -> Linear(32,1),
2 classes (`Negatif - pas de fissure` / `Positif - fissure`). Entree : image 128x128 RGB en `[0,1]` NCHW (letterbox + reflexion cote application),
normalisation ImageNet **dans** le module (buffers `img_mean`/`img_std`). Le module natif retourne le **logit** ; l'ONNX retourne `sigmoid(logit)` (probabilite brute).

## Chargement (format propre a PyTorch, sans pickle)
```python
import sys; sys.path.insert(0, ".")   # dossier contenant modele_pytorch.py
from safetensors.torch import load_file
from modele_pytorch import construire_modele
m = construire_modele()
m.load_state_dict(load_file("model.safetensors")); m.eval()
logit = float(m(x)[0, 0])             # x float32 [0,1] NCHW
```
Autres formats : `model_state_dict.pt` (`torch.load(..., weights_only=True)`), `model.onnx` (+`.data` si present, a deployer ensemble) et `model.pt2`.

## Calibration et hors domaine (a appliquer cote application, cf. `metadata.json`)
- `p_cal = sigmoid(logit / T)` avec `T` dans metadata.json, puis seuil 0.5.
- Rejet hors domaine : distance de Mahalanobis sur `modele.embedding(x)` (`ood_params.npz`) OU confiance calibree trop faible -> verdict `hors domaine`.
Voir les metriques validation / test externe / corruptions dans `metadata.json` et l'application `app_streamlit.py`.
"""
    with open(os.path.join(DST, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme)
    print(f"[{horloge(t0)}] FIN {fw} en {time.time() - t0:.0f}s | val acc={met_val['accuracy']:.4f} auc={met_val['auc']:.4f} | "
          f"externe acc={met_test['accuracy']:.4f} prec={met_test['precision']:.4f} rec={met_test['recall']:.4f} "
          f"f1={met_test['f1']:.4f} auc={met_test['auc']:.4f} ece_cal={ece(p_test, y_test):.4f} | "
          f"OOD accept.ext={acceptance['test_externe']['combine']:.3f} verdicts={[(o['fichier'], o['verdict']) for o in ood_images]}", flush=True)


if __name__ == "__main__":
    main()
