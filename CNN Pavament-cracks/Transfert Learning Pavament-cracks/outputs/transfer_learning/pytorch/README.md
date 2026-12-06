# CNN fissures - transfert learning MobileNetV2 (PyTorch)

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
