# CNN fissures, PyTorch (from scratch)

Fichiers : `model.safetensors` (poids, sans pickle), `model_state_dict.pt`, `model.onnx` avec `model.onnx.data`, `model.pt2`, `metadata.json`.

Le tenseur d'entree est NCHW 128x128 RGB, valeurs dans `[0,1]`. La normalisation est deja dans le graphe ONNX. Le frontend envoie seulement les pixels divides par 255. Sortie sigmoid, seuil 0.5. Ne pas melanger avec l'ONNX Keras en NHWC.

```python
from safetensors.torch import load_file
modele = CrackCNN(moyenne, ecart)
modele.load_state_dict(load_file('model.safetensors'))
modele.eval()
```
