# SN Deep Learning Yeiayel

Application Streamlit unifiée pour deux projets de deep learning :

- **CNN fissures de chaussée** : MobileNetV2 en transfert learning sur des photos de route, avec rejet des images hors domaine (distance de Mahalanobis + confiance calibrée) et Grad-CAM.
- **LSTM Exxon Mobil** : prévision du cours XOM sur 20 séances à partir de 18 variables de marché, avec bandes d'incertitude et détection hors champ.

Les deux pages sont accessibles depuis `app_streamlit.py`, à la racine.

## Lancement local

```bash
pip install -r requirements.txt
streamlit run app_streamlit.py
```

Test de fumée des deux pages (sans navigateur) :

```bash
python tester_application.py
```

## Déploiement

Le guide complet GitHub + Streamlit Community Cloud est dans
[DEPLOIEMENT_STREAMLIT.md](DEPLOIEMENT_STREAMLIT.md).

Avant de pousser :

```bash
python verifier_avant_push.py
```

## Contenu

| Dossier | Contenu |
|---|---|
| `CNN Pavament-cracks/` | Baseline CNN, transfert learning, test externe, images hors domaine |
| `cout d'action de Exxon Mobil LSTM/` | Notebooks, modèles et application LSTM Exxon Mobil |

Le jeu de données d'entraînement Kaggle (`pavament-crack-data/`) et les gros
artefacts de notebooks sont exclus de Git par `.gitignore` ; le test externe est
conservé. Les modèles finaux des deux frameworks lus par l'application
(`.keras` et `.safetensors` pour le CNN et le LSTM Exxon Mobil) sont versionnés.
