# Déploiement sur Streamlit Community Cloud

Guide complet pour pousser ce projet sur GitHub et le déployer sur Streamlit
Community Cloud sans surprise : dépendances épinglées, fichiers lourds exclus,
modèles des deux frameworks versionnés, application unifiée à la racine.

L'application déployée est `app_streamlit.py` (racine). Elle donne accès :

- à la page **CNN fissures de chaussée**
  (`CNN Pavament-cracks/Transfert Learning Pavament-cracks/app_streamlit.py`) ;
- à la page **LSTM Exxon Mobil**
  (`cout d'action de Exxon Mobil LSTM/application_streamlit.py`).

---

## 0. Résumé express (5 étapes)

1. `python verifier_avant_push.py` : contrôle des tailles et des artefacts.
2. `git add .`, `git commit`, puis push sur GitHub.
3. Sur [share.streamlit.io](https://share.streamlit.io) :
   **Create app**, puis **Deploy a public app from GitHub**.
4. Choisir le dépôt, la branche `main`, le fichier `app_streamlit.py`, puis
   **Advanced settings**, puis **Python 3.12**.
5. **Deploy**. À chaque `git push`, Streamlit Cloud redéploie automatiquement.

Aucun secret, aucune clé d'API, aucun fichier `secrets.toml` n'est nécessaire.

---

## 1. Ce qui part sur GitHub et ce qui reste local

Le fichier `.gitignore` à la racine fait le tri. Les fichiers exclus **restent
sur le disque** : ils sont seulement ignorés par Git.

| Contenu | Sur GitHub ? | Taille |
|---|---|---|
| `CNN Pavament-cracks/pavament-crack-data/` (dataset Kaggle d'entraînement) | **Non** | plus de 700 Mo sur Kaggle, 337 Mo ici |
| `CNN Pavament-cracks/external-test/` (402 images + manifestes) | **Oui** | ~5,6 Mo |
| `CNN Pavament-cracks/hors-domaine/` (images de test hors domaine) | **Oui** | ~0,7 Mo |
| Tenseurs de preprocessing (`outputs/**/tensors/*.npy`) | **Non** | ~1,4 Go |
| Caches d'embeddings (`embeddings_cache.npz`) | **Non** | 139 Mo + 164 Mo |
| Poids intermédiaires (`*.weights.h5`, `*.h5`, `*.pt`, `*.pt2`, `*.onnx`, `*.tflite`, `saved_model/`, `checkpoints/`, `tensorflow_v1_backup/`) | **Non** | plusieurs centaines de Mo |
| Modèles finaux lus par l'application (`.keras`, `.safetensors`) | **Oui** | ~19 Mo |
| Autres modèles `.keras` conservés (`best.keras`, baseline) | **Oui** | ~10 Mo |
| Scaler, metadata, OOD, résidus, figures utiles | **Oui** | ~15 Mo |
| Dépôt total à pousser | | **~64 Mo**, plus gros fichier ~9,4 Mo |

Pourquoi c'est important :

- GitHub **refuse** tout fichier de plus de **100 Mo** et recommande un dépôt
  sous **1 Go** ;
- Streamlit Cloud clone le dépôt à chaque déploiement : plus il est petit, plus
  le clone et le redéploiement sont rapides ;
- l'application n'a besoin ni du dataset d'entraînement, ni des tenseurs, ni des
  checkpoints : seulement des modèles finaux et des petits fichiers de
  configuration.

---

## 2. Les modèles des deux frameworks lus par l'application

Les quatre modèles indispensables sont versionnés sur Git. L'application
détecte automatiquement les frameworks installés et propose la version
correspondante dans la barre latérale.

| Page | Framework | Fichier du modèle | Fichiers associés |
|---|---|---|---|
| CNN | PyTorch | `outputs/transfer_learning/pytorch/model.safetensors` | `modele_pytorch.py`, `metadata.json`, `ood_params.npz` |
| CNN | Keras / TensorFlow | `outputs/transfer_learning/tensorflow/model.keras` | `metadata.json`, `ood_params.npz` |
| LSTM XOM | Keras / TensorFlow | `outputs/modele_final/lstm_xom.keras` | `scaler.joblib`, `config.json`, `metadata.json` |
| LSTM XOM | PyTorch | `outputs/pytorch/model.safetensors` | `modele_pytorch.py`, `metadata.json` |

Les chemins ci-dessus sont relatifs à `CNN Pavament-cracks/Transfert Learning
Pavament-cracks/` pour le CNN, et à `cout d'action de Exxon Mobil LSTM/` pour le
LSTM.

Ne jamais ajouter un motif `*.keras` global dans `.gitignore` : il exclurait ces
modèles et l'option Keras planterait sur Streamlit Cloud. Le script
`verifier_avant_push.py` contrôle justement leur présence.

---

## 3. Prérequis

- Git installé (`git --version`).
- Python 3.11 ou plus récent en local (3.11.9 ici).
- Un compte GitHub.
- Un compte Streamlit Cloud : se connecter sur
  [share.streamlit.io](https://share.streamlit.io) avec GitHub.
- Un dépôt GitHub vide (public de préférence ; Streamlit Cloud accepte aussi un
  dépôt privé, un à la fois sur l'offre gratuite).

---

## 4. Contrôle avant de pousser

À la racine du projet :

```powershell
python verifier_avant_push.py
```

Le script :

- liste exactement les fichiers que Git pousserait (suivis + non ignorés) ;
- affiche la taille totale et les 10 plus gros fichiers ;
- **bloque** au-dessus de 100 Mo, **avertit** au-dessus de 50 Mo ;
- vérifie que les modèles des **deux frameworks** et les fichiers
  indispensables à l'application ne sont pas exclus par erreur ;
- vérifie que le dataset Kaggle, les tenseurs et les caches d'embeddings restent
  bien hors de Git.

Résultat attendu (les chiffres peuvent varier de quelques fichiers) :

```
Fichiers à pousser : ~526
Taille totale     : ~63 Mo
Plus gros fichiers :
     9.34 Mo  CNN Pavament-cracks/.../tensorflow/model.keras
     8.80 Mo  CNN Pavament-cracks/.../pytorch/model.safetensors
     ...
Artefacts de l'application :
OK      : ...
Fichiers qui doivent rester hors de Git :
OK      : CNN Pavament-cracks/pavament-crack-data reste ignoré
...
Tout est prêt : aucun fichier ne bloque le push GitHub.
```

En cas d'erreur, ne pas pousser : corriger `.gitignore` ou récupérer le fichier
manquant.

Test de fumée des deux pages, sans navigateur (optionnel mais recommandé) :

```powershell
python tester_application.py
```

Il démarre l'application, ouvre la page CNN puis la page LSTM et vérifie
qu'aucune exception n'est levée.

---

## 5. Mettre le projet sur GitHub

Le dépôt Git local est déjà initialisé (`git init -b main` a été fait). Sinon :

```powershell
git init -b main
```

### 5.1 Vérifier l'identité Git

```powershell
git config user.name  "Votre Nom"
git config user.email "vous@exemple.com"
```

(`--global` pour s'appliquer à tous les dépôts.)

### 5.2 Commiter

```powershell
git add .
git status --short
```

Vérifier qu'aucun fichier de plus de 100 Mo n'apparaît, puis :

```powershell
git commit -m "Projet CNN fissures + LSTM Exxon Mobil, prêt pour Streamlit Cloud"
```

### 5.3 Créer le dépôt distant

Sur GitHub : **New repository**, sans README ni `.gitignore` (ils existent déjà
ici), nom par exemple `sn-deep-learning-yeiayel`.

Puis :

```powershell
git remote add origin https://github.com/<votre-compte>/sn-deep-learning-yeiayel.git
git push -u origin main
```

Authentification : Git Credential Manager (fenêtre de connexion), un token
personnel GitHub en HTTPS, ou une clé SSH.

### 5.4 Si un gros fichier a déjà été commité avant `.gitignore`

GitHub refusera le push. Il faut le retirer de l'historique, pas seulement du
dernier commit :

```powershell
# le retirer de l'index à partir de maintenant
git rm --cached -r "CNN Pavament-cracks/pavament-crack-data"
git commit -m "Retire le dataset d'entraînement de Git"

# s'il est présent dans d'anciens commits, réécrire l'historique :
# - option simple : repartir du dernier commit propre
git checkout --orphan propre
git add .
git commit -m "Version propre sans fichiers lourds"
git branch -M main
git push -f origin main
```

(ou utiliser `git filter-repo` / BFG pour garder l'historique.)

---

## 6. Déployer sur Streamlit Community Cloud

1. Aller sur [share.streamlit.io](https://share.streamlit.io) et se connecter
   avec GitHub.
2. Cliquer sur **Create app** (ou **New app**).
3. Choisir **Deploy a public app from GitHub**.
4. Renseigner :
   - **Repository** : `<votre-compte>/sn-deep-learning-yeiayel`
   - **Branch** : `main`
   - **Main file path** : `app_streamlit.py`
5. Ouvrir **Advanced settings** :
   - **Python version** : `3.12` (compatible avec toutes les dépendances
     épinglées) ;
   - **Secrets** : rien à mettre.
6. Cliquer sur **Deploy**.

> **Important : la version de Python est figée au déploiement.** Elle ne peut
> pas être changée après coup : pour la modifier, il faut supprimer l'app puis
> la redéployer avec le même dépôt et la même URL, en choisissant `3.12` dans
> **Advanced settings**. Les fichiers `runtime.txt` et `.python-version` sont
> ignorés par Streamlit Cloud. Si les logs affichent
> `Using Python 3.14.x environment`, c'est que l'app a été déployée avec une
> version de Python trop récente : 3.12 reste la version testée. Les pins de
> `requirements.txt` (`pandas==2.3.3`, `Pillow==11.3.0`) ont désormais des roues
> pour 3.14, mais si un paquet est compilé depuis les sources, c'est le signe
> qu'une roue manque pour cette version de Python.

Les logs de déploiement s'affichent en direct. L'URL sera du type
`https://<nom>.streamlit.app`.

> Le chemin du fichier principal doit être exactement `app_streamlit.py`, à la
> racine du dépôt. Les dossiers contenant des espaces et des apostrophes
> (`CNN Pavament-cracks`, `cout d'action de Exxon Mobil LSTM`) sont parfaitement
> supportés : l'application calcule ses chemins à partir de son propre
> emplacement.

---

## 7. Dépendances fournies

| Fichier | Rôle |
|---|---|
| `requirements.txt` | Dépendances du déploiement, **profil rapide** : PyTorch CPU uniquement. Versions épinglées et testées. |
| `requirements-tensorflow.txt` | **Option** : les deux lignes à ajouter à `requirements.txt` pour activer aussi Keras/TensorFlow. |
| `requirements-application.txt` | Fichier historique : il renvoie à `requirements.txt`. |
| `packages.txt` | Dépendances système apt : `libgomp1` (OpenMP utilisé par les roues binaires). |
| `uv.toml` | Réglage uv pour l'installation : `index-strategy = "unsafe-best-match"`, sinon uv s'arrête à l'index PyTorch CPU qui publie une ancienne version de `requests`. |
| `.streamlit/config.toml` | Réglages serveur (`maxUploadSize = 50 Mo`), thème et désactivation de la télémétrie. |

Points clés de `requirements.txt` :

- `--extra-index-url https://download.pytorch.org/whl/cpu` +
  `torch==2.15.0+cpu` : évite les roues CUDA de ~2,5 Go, inutiles sur Streamlit
  Cloud qui n'a pas de GPU ;
- `opencv-python-headless` : évite l'erreur classique
  `libGL.so.1: cannot open shared object file` ;
- tout est épinglé : pas de résolution surprise lors d'un futur déploiement.

### Option : activer la version Keras / TensorFlow

Ajouter à la fin de `requirements.txt` :

```
tensorflow-cpu==2.22.0
keras==3.15.1
```

puis redéployer. Les barres latérales détectent automatiquement TensorFlow et
affichent l'option **Keras / TensorFlow**. Les modèles Keras sont déjà sur Git :
aucun autre fichier à ajouter.

Compter 2 à 4 minutes d'installation en plus et ~1 Go de RAM supplémentaire
quand un modèle TensorFlow est chargé. Pour revenir au profil rapide, retirer
ces lignes et redéployer.

L'application fonctionne sans TensorFlow : dans ce cas, seule la version
**PyTorch** est proposée, sans erreur.

### Vérification locale

```powershell
pip install -r requirements.txt
streamlit run app_streamlit.py
```

Pour tester aussi la version Keras en local, installer TensorFlow :

```powershell
pip install tensorflow-cpu==2.22.0 keras==3.15.1
streamlit run app_streamlit.py
```

---

## 8. Temps de déploiement : ce qui prend des secondes et ce qui prend des minutes

| Étape | Profil rapide (PyTorch) | Profil complet (+ TensorFlow) |
|---|---|---|
| Clone du dépôt (~64 Mo) | quelques secondes | quelques secondes |
| `pip install` des dépendances (premier build) | ~1 à 3 min | ~3 à 6 min |
| Démarrage de l'application | ~5 à 15 s | ~10 à 30 s |
| Redéploiement / reboot (environnement déjà installé) | quelques secondes à ~1 min | idem |
| Ouverture d'une page (chargement du modèle, mis en cache ensuite) | ~1 à 5 s | ~3 à 10 s |

Le premier `pip install` de PyTorch ne peut pas prendre « quelques secondes » :
c'est une roue binaire de plusieurs centaines de Mo. En revanche, **une fois le
premier build fait**, les redéploiements et reboots de l'application prennent
quelques secondes. Tout est optimisé pour que ce soit le plus court possible :

- dépôt à ~64 Mo au lieu de ~2,5 Go (dataset, tenseurs et checkpoints exclus) ;
- roues CPU au lieu des roues CUDA ;
- pas de TensorFlow dans le profil par défaut ;
- imports paresseux : une seule page et un seul framework chargés à la fois ;
- modèles et données mis en cache par `st.cache_resource` / `st.cache_data`.

---

## 9. Vérifications après déploiement

- La page d'accueil s'affiche avec les deux choix.
- La page CNN s'ouvre, le modèle PyTorch se charge, une image d'exemple donne un
  résultat.
- La page LSTM s'ouvre, la prévision sur 20 séances s'affiche avec les données du
  projet.
- Si TensorFlow est installé, l'option **Keras / TensorFlow** apparaît et les
  deux modèles Keras se chargent.
- Les logs Streamlit ne montrent ni `ModuleNotFoundError`, ni `File not found`,
  ni `libGL` / `libgomp`.

---

## 10. Dépannage

| Symptôme | Cause probable | Correction |
|---|---|---|
| `ImportError: libGL.so.1` | ancienne version d'OpenCV GUI | déjà corrigé : `opencv-python-headless` est épinglé. Ne pas remettre `opencv-python`. |
| `ModuleNotFoundError: No module named 'cv2'` / `'torch'` | dépendances non installées ou mauvais `requirements.txt` | vérifier que `requirements.txt` est bien à la racine du dépôt, puis redéployer. |
| L'option **Keras / TensorFlow** n'apparaît pas | TensorFlow n'est pas installé | normal avec le profil rapide. Ajouter les lignes de `requirements-tensorflow.txt` pour l'activer. |
| `ValueError: File not found ... model.keras` ou `lstm_xom.keras` | modèle Keras exclu par `.gitignore` | `git check-ignore -v "<chemin>"`, corriger `.gitignore`, puis `python verifier_avant_push.py`. |
| `libgomp.so.1: cannot open shared object file` | bibliothèque OpenMP absente | `packages.txt` contient déjà `libgomp1` ; redéployer. |
| `No solution found when resolving dependencies` avec `requests==2.34.2` | uv s'arrête au premier index qui contient `requests` : l'index PyTorch CPU ne publie que 2.28.1 | vérifier que `uv.toml` est à la racine avec `index-strategy = "unsafe-best-match"`, puis redéployer. |
| `Failed building wheel for pandas` / `Failed to build pillow`, puis `installer returned a non-zero exit code` | un paquet épinglé est compilé depuis les sources : sa roue binaire n'existe pas pour la version de Python de l'environnement | vérifier la ligne `Using Python 3.x environment` des logs ; supprimer l'app et la redéployer avec **Python 3.12** dans Advanced settings (la version ne se change pas après déploiement), ou épingler une version du paquet qui publie une roue pour cette version de Python. |
| Les logs affichent `Using Python 3.14.x environment` | l'app a été déployée avec une version de Python trop récente | idem : supprimer et redéployer en 3.12 ; `runtime.txt` / `.python-version` ne sont pas pris en charge. |
| Installation très longue / dépassement mémoire | roues CUDA tirées par `torch` | garder `--extra-index-url .../whl/cpu` et `torch==2.15.0+cpu`. |
| `This app has gone over its resource limits` | RAM dépassée (plafond ~2,7 Go) | utiliser le profil rapide, ne charger qu'un framework, rebooter. |
| Un modèle est introuvable sur le Cloud | fichier exclu par erreur dans `.gitignore` | `git check-ignore -v "<chemin>"`, puis `python verifier_avant_push.py` : il liste les artefacts requis. |
| GitHub refuse : `File ... is 700.00 MB; this exceeds GitHub's file size limit of 100.00 MB` | gros fichier déjà commité | voir § 5.4 : retirer de l'historique avec `git rm --cached` puis réécrire l'historique. |
| `Page introuvable` dans l'application | arborescence modifiée | `app_streamlit.py` doit rester à la racine, à côté des deux dossiers de pages, avec leurs noms exacts. |
| Cours Yahoo indisponibles / limite de requêtes | Yahoo Finance limite parfois | l'application affiche l'erreur proprement ; utiliser « Données du projet » ou « Mon fichier CSV ». |
| Premier chargement d'une page lent | modèle chargé à la demande | normal ; les chargements suivants sont mis en cache. Reboot si la mémoire est saturée. |

---

## 11. Checklist finale

- [ ] `python verifier_avant_push.py` : aucun fichier bloquant, tous les
      artefacts OK, dataset et tenseurs bien ignorés.
- [ ] `git status --short` : pas de dataset, tenseur, checkpoint, `.env` ou
      `secrets.toml`.
- [ ] Les 4 modèles (CNN PyTorch, CNN Keras, LSTM Keras, LSTM PyTorch) sont
      versionnés.
- [ ] Dépôt GitHub sous 1 Go, aucun fichier au-dessus de 100 Mo.
- [ ] `requirements.txt` à la racine, `app_streamlit.py` à la racine.
- [ ] Python 3.12 sélectionné dans les réglages avancés de Streamlit Cloud.
- [ ] Déploiement réussi, page d'accueil affichée, les deux pages s'ouvrent.
- [ ] La version PyTorch fonctionne sur les deux pages (profil rapide).
- [ ] Optionnel : la version Keras/TensorFlow fonctionne après ajout des lignes
      TensorFlow.

---

## 12. Restaurer les fichiers exclus

Ils sont toujours sur le disque après un `git` ; seuls les fichiers supprimés
ou reclonés sur une autre machine manquent.

- **Dataset d'entraînement** : retélécharger le jeu Kaggle et le placer dans
  `CNN Pavament-cracks/pavament-crack-data/` avec les sous-dossiers
  `Positive/` et `Negative/`.
- **Tenseurs et caches** : relancer les notebooks de préparation
  (`analyse_et_preparation.ipynb`, `transfert_learning.ipynb`) qui les
  régénèrent dans `outputs/`.
- **Checkpoints et exports intermédiaires** : relancer les notebooks
  d'entraînement, ou `finaliser_modeles.py` pour le LSTM Exxon Mobil.
- **Modèles finaux** : ils sont versionnés (`*.keras`, `*.safetensors`,
  `scaler.joblib`, `metadata.json`, `ood_params.npz`) : rien à refaire pour
  l'application.
