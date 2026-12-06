# CNN fissures - transfert learning MobileNetV2 (Keras / TensorFlow)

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
