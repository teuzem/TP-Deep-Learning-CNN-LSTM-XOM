# Transfert learning MobileNetV2, fissures de chaussée

**Exécution finale sauvegardée : `entrainement_final.py`** (`--framework keras|pytorch`), qui
relit les tenseurs et le split du baseline rangés dans `../Pavament-cracks Baseline CNN/outputs/from_scratch` :
aucune nouvelle analyse ni nouveau preprocessing, aucun jeu de données dupliqué.
`transfert_learning.ipynb` est conservé comme historique du protocole (voir l'erratum en tête du notebook).

## Modèle retenu

`MobileNetV2` pré-entraîné sur ImageNet, `include_top=False`. Léger, rapide sur CPU, bon sur les textures de fissures, disponible dans les deux frameworks. Backbone figé : poids et biais restent ceux d'ImageNet, `BatchNorm` en inférence. Tête du baseline sur 1280 features : `GlobalAveragePooling`, `Dense(32, relu)`, `Dropout(0.20)`, `Dense(1, sigmoid)`, seuil 0,5, classes `Negatif - pas de fissure` et `Positif - fissure`.

Prétraitement intégré à l'export : Keras met l'entrée dans `[-1,1]`, torchvision applique la normalisation ImageNet. Les deux partent des tenseurs 128×128 `[0,1]` du baseline.

## Entraînement final (identique dans les deux frameworks)

- embeddings GAP 1280 du backbone figé calculés une fois : copie **propre** du train (24 013) + copie **augmentée** du même train (photométrie ± large, flips/transposition, bruit, flou) ; validation 5 942, test externe 399 inchangés ;
- seule la tête est entraînée sur ces embeddings (`Adam(1e-3)`, batch 256, `EarlyStopping` sur `val_auc`, `ReduceLROnPlateau`, meilleurs poids restaurés, dropout) : Keras 27 époques de tête, PyTorch 11 époques (arrêt anticipé) ;
- probabilité exportée = **brute** ; calibration par température ajustée sur la validation (Keras `T=1,088`, PyTorch `T=0,831`), à appliquer côté application : `p_cal = sigmoid(logit(p_brute)/T)` ;
- robustesse mesurée par corruptions (luminosité ×0,70/×1,35, contraste ×0,70, bruit σ15, flou 5×5, niveaux de gris) sur un sous-échantillon de validation de 1 200 images ;
- test externe évalué **une seule fois**, après calibration et seuils : il ne sert ni à entraîner, ni à calibrer, ni à seuiller. Le seuil de Youden fourni est calculé sur la validation uniquement.

## Résultats finaux (seuil 0,5, probabilités calibrées)

| | validation interne | test externe (autre jeu de données) |
|---|---|---|
| **Keras + MobileNetV2 figé** | accuracy 0,998 ; F1 0,998 ; AUC 1,000 ; ECE 0,0011 | accuracy **0,830** ; précision 0,965 ; rappel **0,728** ; F1 0,830 ; AUC **0,935** ; ECE 0,159 |
| **PyTorch + MobileNetV2 figé** | accuracy 0,997 ; F1 0,997 ; AUC 0,9998 ; ECE 0,0020 | accuracy **0,867** ; précision 0,968 ; rappel **0,794** ; F1 0,872 ; AUC **0,935** ; ECE 0,121 |
| Baseline Keras from scratch | accuracy 0,928 ; AUC 0,981 | accuracy 0,764 ; F1 0,780 ; AUC 0,815 |
| Baseline PyTorch from scratch | accuracy 0,815 ; AUC 0,956 | accuracy 0,599 ; F1 0,481 ; AUC 0,791 |

Matrices de confusion test externe `[[TN,FP],[FN,TP]]` : Keras `[[165,6],[62,166]]`, PyTorch `[[165,6],[47,181]]`. Les erreurs externes sont presque toutes des **fissures manquées** (faux négatifs), pas de fausses alertes.

Lecture honnête : le classement se transfère bien (AUC proche de 0,935 des deux côtés, très au-dessus des baselines) et la robustesse aux corruptions de validation est forte (accuracy d'au moins 0,974 dans les deux frameworks, bruit gaussien = pire cas). En revanche la **généralisation à un nouveau jeu de données reste limitée** : rappel externe 0,73 à 0,79 à seuil 0,5 et ECE externe 0,12 à 0,16 (la calibration de validation ne se transfère pas au nouveau domaine). Le seuil de Youden calculé sur la validation ne corrige pas ce décalage (externe : 0,827 Keras, 0,845 PyTorch). Pour un déploiement réel : collecter des images du domaine cible et/ou choisir le seuil selon le coût d'une fissure manquée, jamais sur le test externe.

## Explicabilité

Grad-CAM dans les deux frameworks : la dernière carte de convolution est pondérée par les gradients du score. Ça montre *où* le modèle regarde, pas pourquoi. Une corrélation spatiale n'est pas une causalité. (Côté Keras chargé depuis le disque, le Grad-CAM de l'application utilise la forme analytique exacte de la tête GAP-Dense-sigmoid, vérifiée contre le ruban de gradient.)

## Images hors domaine : règle corrigée

Le dossier partagé `CNN Pavament-cracks/hors-domaine/` contient un chien, du bruit, un damier, un dégradé et une image unie.

⚠️ **L'ancienne règle « énergie des logits, seuil au 5e centile » était fausse pour un logit unique** : `E = -T·log(1+exp(z/T))` décroît quand `z` augmente, donc « E sous le seuil » ne rejette que les fissures ultra-confiantes ; chien/bruit/damier/dégradé/uni étaient tous acceptés (chien classé fissure à 93 % par le modèle v1). Elle est remplacée par :

- **distance de Mahalanobis** dans l'espace d'embedding GAP (centroides des 2 classes du train propre+augmenté, précision = inverse de la covariance intra-classe rétrecisée α=0,10), seuil au **quantile 95 de la validation** (Keras 43,13 ; PyTorch 46,78) ;
- **confiance calibrée** `max(p_cal, 1-p_cal)`, seuil au **quantile 5 de la validation** (Keras 0,9986 ; PyTorch 0,9944) ;
- rejet `hors domaine` si **l'un des deux** détecteurs dépasse (OU logique). Paramètres dans `ood_params.npz`.

Acceptation **validation** (par construction proche de 0,90 combinée) : Keras 0,906, PyTorch 0,902.
Acceptation **test externe** (images de route authentiques mais autre domaine, donc distances plus grandes) : Keras 0,617 combinée (Mahalanobis seul 0,820), PyTorch 0,742 (Mahalanobis seul 0,875). Le détecteur est **conservateur sous changement de domaine** : il refuse une partie d'images valides plutôt que de les classer à tort.
Verdicts sur les 5 images synthétiques : **Keras 5/5 rejetées** ; **PyTorch 4/5** (`bruit.jpg` acceptée : classée « sain » avec confiance 0,998 et embedding proche du centroïde négatif, distance 20,6 < seuil). Cinq images ne constituent pas une preuve statistique.

## Sauvegarde (propre à chaque framework, vérifiée par rechargement)

`outputs/transfer_learning/tensorflow/` : `model.keras` + `best.keras` (même modèle), `model.weights.h5`, `saved_model/` (SavedModel), `model.tflite` (LiteRT), `model.onnx` (NHWC, opset 17, preprocessing inclus, écart max vs natif 2,4e-06), `ood_params.npz`, `embeddings_cache.npz`, `metadata.json` (SHA-256 de chaque fichier), `README.md`, graphiques (`courbes_entrainement_roc.png`, `matrices_confusion.png`, `robustesse_corruptions_val.png`, `gradcam.png`, `historique_tete.csv`).

`outputs/transfer_learning/pytorch/` : `model.safetensors` (poids backbone+tête, format recommandé, rechargement vérifié à 3e-09 près), `model_state_dict.pt` (`weights_only=True`), `modele_pytorch.py` (définition autonome de la classe, importée par l'application), `model.onnx` (NCHW, opset 17, fichier unique car exporteur historique, écart max vs natif 1,3e-06), `model.pt2` (`torch.export`, batch statique 1), `ood_params.npz`, `embeddings_cache.npz`, `metadata.json`, `README.md`, mêmes graphiques.

L'ancien modèle Keras (entraînement image-par-image 3 époques, règle OOD erronée) est conservé dans `outputs/transfer_learning/tensorflow_v1_backup/`.

## Application Streamlit

```bash
pip install -r requirements-streamlit.txt
streamlit run app_streamlit.py
```

L'application charge le modèle **natif** du framework choisi dans la barre latérale (import paresseux : seul le framework sélectionné est importé), applique la température et le rejet hors domaine depuis `metadata.json`/`ood_params.npz`, affiche la probabilité calibrée, les deux scores OOD et le Grad-CAM à la demande, plus les métriques/robustesse dans les onglets « Performances » et « Images hors domaine ». Testée de bout en bout (`AppTest`) sur les deux frameworks : verdict fissure, verdict sain, rejet du chien, Grad-CAM.
