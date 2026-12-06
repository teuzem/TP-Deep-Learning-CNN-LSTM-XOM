# Modèle LSTM XOM, 20 séances

## Chargement

```python
import joblib, json, numpy as np
from tensorflow import keras

dossier = "outputs/modele_final"
modele = keras.models.load_model(dossier + "/lstm_xom.keras", compile=False)
scaler = joblib.load(dossier + "/scaler.joblib")
config = json.load(open(dossier + "/config.json", encoding="utf-8"))
echelle = np.array(config["echelle_cible"])
```

## Prédiction

Le notebook `04_prediction_et_integration.ipynb` contient l'exemple complet. Le point
délicat est le preprocessing : calculer les 18 variables dans l'ordre de
`config.json`, appliquer le scaler sauvegardé, puis appeler `modele.predict` sur un
tenseur `(1, 60, 18)` float32. Les 20 sorties sont des rendements log mis a
l'echelle ; on les multiplie par `echelle`, puis le prix a l'horizon h vaut
`P0 * exp(sortie_h)` : chaque sortie est deja le rendement cumule de t a t+h,
il n'y a aucun cumul supplementaire a faire.

Le fichier `metadata.json` donne les versions, les empreintes et les métriques.
Ne jamais réajuster le scaler sur les données d'inférence.
