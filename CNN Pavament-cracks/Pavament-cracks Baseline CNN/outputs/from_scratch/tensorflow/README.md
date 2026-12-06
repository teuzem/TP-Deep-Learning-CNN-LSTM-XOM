# CNN fissures, TensorFlow / Keras (from scratch)

## Fichiers
- `model.keras` : modèle complet, source de vérité (Keras 3).
- `model.weights.h5` : poids seuls, pour reprendre un entraînement.
- `saved_model/` : format TensorFlow Serving / TensorFlow.js / TFLite.
- `model.onnx` : **format recommandé pour le web** (onnxruntime-web / node / native).
- `model.tflite` : mobile et edge, si présent.
- `metadata.json` : classes, preprocessing, métriques, versions, SHA-256.

## Utilisation en JavaScript (navigateur)

```js
import * as ort from 'onnxruntime-web';
const session = await ort.InferenceSession.create('/model.onnx');
// image 128x128 -> Float32Array NHWC, pixels dans [0,1]
const tensor = new ort.Tensor('float32', pixels, [1, 128, 128, 3]);
const { probabilite } = await session.run({ image: tensor });
const fissure = probabilite.data[0] >= 0.5;
```

La normalisation (moyenne/écart du train) est **déjà dans le graphe ONNX** : on envoie seulement les pixels divisés par 255. Le frontend n'a pas à réimplémenter cette étape, ce qui évite les divergences entre le backend et le frontend.

## Utilisation en Python
```python
import onnxruntime as ort
s = ort.InferenceSession('model.onnx', providers=['CPUExecutionProvider'])
p = s.run(None, {'image': image_float32[None]})[0][0, 0]
```

## Attention
- ONNX attend du **NHWC** ici (Keras), alors que PyTorch exporte du **NCHW** : ne pas mélanger les deux fichiers.
- Le batch est dynamique (dimension `None`), l'image doit faire 128x128.
- Grad-CAM est un outil d'analyse, pas une preuve de causalité (voir section 5).
