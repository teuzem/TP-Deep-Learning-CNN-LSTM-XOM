# Fissures de chaussée : CNN from scratch dans deux frameworks

Trois notebooks, écrits simplement, dans le même ordre que le travail réel :

1. **`analyse_et_preparation.ipynb`** : regarder les images avant de faire des tenseurs. Dimensions hétérogènes (118 tailles chez les positifs, 21 chez les négatifs, de 37×35 à 227×227), dédup par hash exact + dHash + pHash, split **par groupe** (aucun voisin quasi identique entre train et validation), letterbox 128×128 avec padding par réflexion, statistiques de normalisation calculées sur le train uniquement.
2. **`cnn_tensorflow_keras.ipynb`** : CNN Keras from scratch, entraînement, évaluation, Grad-CAM, export `.keras` / SavedModel / TFLite / **ONNX**, avec vérification des sorties.
3. **`cnn_pytorch.ipynb`** : le même CNN en PyTorch, boucle d'entraînement explicite, Grad-CAM par hooks, sauvegarde `safetensors` / `state_dict` / **ONNX** / `torch.export`.

Un notebook suivant ajoute le **transfert learning** dans les deux frameworks : **`transfert_learning.ipynb`** (MobileNetV2 ImageNet figé, tête 2 classes, calibration, comparaison baseline, sauvegarde).

## Données

- `pavament-crack-data/` : 15 000 négatifs + 15 000 positifs. Après dédup : 18 281 groupes uniques, 3 groupes à étiquettes contradictoires retirés, puis split 80/20 par groupe (24 013 train / 5 942 validation).
- `external-test/` : 399 patches (228 fissures / 171 saines) issus du **split test** de [Ultralytics Crack-Seg](https://docs.ultralytics.com/datasets/segment/crack-seg/) (images de routes et murs réels, masques polygonaux YOLO rasterisés). 111 images sources, déduplication SHA-256 et recalcul de couverture. **Recouvrement nul avec le train** : c'est le vrai test de généralisation. L'archive ZIP a été supprimée après extraction (`provenance.json` garde la trace). Le test externe n'est évalué qu'une fois, à la fin.

## Représentation commune

| Point | Choix | Pourquoi |
|---|---|---|
| Taille | 128×128 | compromis entre détail des fissures et coût CPU |
| Redimensionnement | letterbox + padding par réflexion | étirer déformerait la largeur/orientation de la fissure ; un padding constant créerait une bordure artificielle |
| Normalisation | moyenne/écart du train, intégrés au modèle | évite de laisser fuir des stats du jeu évalué et garantit le même preprocessing en production |
| Split | `GroupShuffleSplit` | des patches quasi identiques ne doivent pas être séparés |
| Tête | `GlobalAveragePooling` / `AdaptiveAvgPool2d` | la tête ne dépend plus de la résolution de la carte de features |

## Modèles sauvegardés

`outputs/from_scratch/tensorflow/` et `outputs/from_scratch/pytorch/` contiennent chacun les poids, l'export ONNX, un `metadata.json` (classes, preprocessing, métriques, versions, SHA-256) et un `README.md` avec un exemple d'inférence. Les tenseurs pré-calculés sont dans `outputs/from_scratch/tensors/`, le split dans `split_manifest.csv`. Le transfert learning écrit dans `outputs/transfer_learning/tensorflow/` et `outputs/transfer_learning/pytorch/`.

## Déploiement web : quel format choisir

| Scénario | Format |
|---|---|
| Navigateur React/JS | ONNX + `onnxruntime-web` (WASM partout, WebGPU si dispo) |
| Backend Python (FastAPI) | ONNX Runtime, ou `.keras` / `safetensors` natif |
| Backend Node | ONNX + `onnxruntime-node` |
| Java / C# | ONNX Runtime Native |
| Android / iOS | TFLite quantifié |
| Reprise d'entraînement | `.keras` ou `state_dict` / `safetensors` |
| **Une seule cible multi-langage** | **ONNX** |

Deux pièges à ne pas oublier : l'ONNX Keras est **NHWC**, l'ONNX PyTorch est **NCHW** ; et la normalisation est déjà dans les deux graphes exportés, donc le frontend n'envoie que les pixels divisés par 255. Pour le transfert learning MobileNetV2, le prétraitement propre au framework est aussi dans le graphe.

## Résultats obtenus (3 époques, CPU 4 cœurs)

| | validation interne | test externe (généralisation) |
|---|---|---|
| TensorFlow / Keras | accuracy 0,928 ; F1 0,932 ; AUC 0,981 | accuracy 0,764 ; F1 0,780 ; AUC 0,815 |
| PyTorch | accuracy 0,815 ; F1 0,781 ; AUC 0,956 | accuracy 0,599 ; F1 0,481 ; AUC 0,791 |

Le test externe est clairement plus dur : les patches viennent d'un autre jeu de données, avec une autre lumière et d'autres textures. Les deux modèles gardent une AUC au-dessus du hasard, mais le rappel chute (fissures manquées). C'est une information utile, pas un bug : un score interne de 0,91 aurait été trompeur. Pour un vrai déploiement, il faudrait augmenter la diversité d'éclairage à l'entraînement ou collecter quelques images du domaine cible. Le seuil de décision (0,5) peut aussi être choisi sur la validation selon le coût d'un faux négatif, jamais sur le test.

## Explicabilité

Les deux notebooks contiennent un Grad-CAM : on moyenne le gradient du score par canal de la dernière carte de convolution, on pondère les activations, on passe par ReLU puis on remonte à la taille de l'image. Ça montre *où* le modèle regarde, pas *pourquoi* au sens causal ; pour aller plus loin il faut tester par perturbation (Score-CAM, AblationCAM).
