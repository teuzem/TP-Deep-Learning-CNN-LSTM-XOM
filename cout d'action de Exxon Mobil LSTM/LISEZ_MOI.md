# Cours de ExxonMobil : LSTM et prévision à 20 séances

Quatre notebooks, dans l'ordre où le travail a été fait :

1. **`01_analyse_et_preparation.ipynb`** : récupération Yahoo, contrôles de qualité, lecture statistique de la série, indicateurs causaux, découpage chronologique, écriture des fenêtres.
2. **`02_lstm_tensorflow_keras.ipynb`** : choix de l'architecture sur la validation, entraînement, évaluation sur le test intact, résistance aux chocs, validation glissante, prévision à 20 jours, sauvegarde Keras et ONNX.
3. **`03_lstm_pytorch.ipynb`** : le même LSTM en PyTorch, boucle d'entraînement explicite, mêmes métriques, carte d'occlusion, sauvegarde safetensors / state_dict / ONNX et prévision à 20 jours.
4. **`04_prediction_et_integration.ipynb`** : rechargement des deux paquets, comparaison Keras/PyTorch, contrôle des exports ONNX, service FastAPI et liste des contrôles avant mise en production.

`lstm_xom.py` contient les fonctions utilisées par plus d'un notebook. `application_exemple.py` est le service FastAPI du notebook 04. `outputs/` contient les figures, les métriques, les rapports, les fenêtres, le modèle Keras dans `modele_final/` et le modèle PyTorch dans `pytorch/`.

L'application Streamlit de ce dossier est `application_streamlit.py`. Elle est aussi branchée dans l'application unique à la racine du projet (`app_streamlit.py`, en-tête « cout d'action de Exxon Mobil LSTM », en face de « CNN Pavament-cracks »). `finaliser_modeles.py` refait proprement les deux entraînements et les sauvegardes natives ; `verifier_artefacts.py` contrôle les paquets sans réentraîner.

## Données

Ticker **XOM**, NYSE, USD. Source : endpoint public `https://query1.finance.yahoo.com/v8/finance/chart/XOM` en intervalles d'un jour, avec les événements `div,split`. Pas de clé d'API, pas de dépendance à `yfinance`. La période commence le 31 décembre 1999, année de la fusion Exxon-Mobil, et court jusqu'à la dernière séance disponible. Environ 6 770 séances brutes, 6 494 lignes exploitables après calcul des indicateurs.

Trois séries de contexte sont jointes sur le même calendrier : `CL=F` (brut WTI), `^GSPC` (S&P 500) et `^VIX`. XOM est une compagnie pétrolière intégrée : son cours suit le prix du brut et le cycle de raffinage. Le VIX capte la peur du marché, très visible en mars 2020. Le S&P 500 donne le mouvement de marché de fond.

| Point | Choix | Raison |
|---|---|---|
| Cible | `close`, cours affiché | c'est le prix réellement coté ; `adjclose` corrige les dividendes et n'a jamais été affiché |
| Splits | déjà corrigés par Yahoo dans les OHLC | le split 2:1 d'août 2001 n'est pas un saut de 50 % dans la série |
| Dividendes | conservés dans les métadonnées, non corrigés | un détachement fait baisser le cours d'environ 0,7 % par trimestre, c'est du marché, pas une erreur |
| Contexte manquant | `ffill(limit=3)` vers l'avant seulement | un jour férié sur `CL=F` ne doit pas faire remonter une valeur future |
| Séance vide | une ligne écartée | un rendement nul artificiel fausserait la volatilité |

Le fichier `donnees/provenance.json` garde l'URL exacte, les paramètres, la date de récupération, le nombre de dividendes et de splits, et les empreintes SHA-256 des CSV.

## Ce que le modèle prédit

Pas le cours. Le vecteur des **20 rendements logarithmiques** `log(P[t+h]/P[t])`, `h = 1..20`, divisé par la volatilité `vol_20` de la séance `t`, puis par l'écart type de ce rapport sur l'entraînement. Le cours à `t+h` se reconstruit par `P[t] * exp(rendement cumulé de t à t+h, remis en unités)`. Chaque sortie est déjà ce cumul : il n'y a aucun `cumsum` à refaire (voir la correction du 2026-12-05 plus bas).

Ce choix de cible est venu après un premier essai avec des rendements bruts : la perte d'entraînement était autour de 0,39 et celle de validation autour de 0,91, uniquement parce que la validation contient mars 2020. Le réseau interprétait le changement de régime comme une erreur. En divisant par la volatilité courante, il apprend un nombre d'écarts-types et les deux pertes restent du même ordre. C'est le principal garde-fou contre les chocs, avant même la perte Huber et les variables de marché.

Prédire le niveau aurait deux défauts. Le cours est non stationnaire (le test ADF ne rejette pas la racine unitaire) et un réseau qui prédit « à peu près le cours d'aujourd'hui » affiche une jolie courbe avec une erreur correcte sans rien apprendre. Les rendements, eux, sont stationnaires (ADF rejeté très largement) et n'ont pas d'autocorrélation linéaire à dix décalages, mais leur variance est très autocorrélée : c'est là que se loge la structure exploitable.

La prévision est **directe et multi-sorties** : une seule passe produit les vingt rendements. Renvoyer le modèle sur sa propre prévision vingt fois de suite reviendrait à entraîner un modèle d'un jour et à lui demander une tâche pour laquelle il n'a pas été réglé ; les erreurs s'accumuleraient. Chaque horizon a sa propre échelle (`echelle_cible`, écart type du rapport rendement/volatilité sur l'entraînement), sinon l'horizon 20 dominerait la perte. À l'inférence, la sortie est multipliée par `vol_20` du dernier jour puis par `echelle_cible` : sans la volatilité courante, la prévision resterait dans une unité sans rapport avec le cours.

Pas de jeton `<SOS>`. Ce jeton appartient aux décodeurs autoregressifs. Ici il n'y a pas de boucle de décodage : la tête `Dense(20)` produit le vecteur complet. L'état initial de la cellule LSTM est à zéro, comme Keras le fait par défaut, et le réseau apprend à s'en accommoder. Le début de séquence est le premier exemple pour lequel les 252 séances de `drawdown_252` existent. Il n'y a pas de padding à gauche : des zéros artificiels apprendraient au réseau un régime qui n'existe pas.

Le pas est une séance de bourse. Les fenêtres glissent d'une séance, donc elles se chevauchent : 59 séances communes entre deux exemples voisins. Les 4 468 fenêtres d'entraînement ne sont donc pas 4 468 observations indépendantes, et les tests statistiques en tiennent compte.

## Variables

Dix-huit entrées, toutes calculées avec des observations jusqu'à `t` inclus.

| Variable | Formule | Rôle |
|---|---|---|
| `ret_1`, `ret_5`, `ret_20` | rendements log 1/5/20 séances | court terme et momentum |
| `vol_20`, `vol_60` | écart type mobile des rendements | grappes de volatilité |
| `garch_vol` | racine de la variance conditionnelle GARCH(1,1) | régime de variance, réaction aux chocs |
| `range_hl` | `(High - Low) / Close` | amplitude intrajournalière |
| `ret_oc` | `(Close - Open) / Open` | sens de la séance |
| `volume_z20` | z-score de `log(1 + Volume)` sur 20 | anomalies de participation |
| `rsi_14` | RSI de Wilder, 14 séances | surachat / survente |
| `macd_norm`, `macd_signal` | MACD et signal divisés par le cours | tendance sans échelle de prix |
| `bb_position` | `(C - MA20) / (2 * std20)` | position dans la bande de Bollinger |
| `drawdown_252` | `C / max(C sur 252) - 1` | distance au plus haut annuel |
| `wti_ret_1`, `wti_ret_5` | rendements du brut | choc pétrolier |
| `spx_ret_1` | rendement du S&P 500 | beta de marché |
| `vix_log` | `log(VIX)` | friction et peur |

Toutes les moyennes mobiles se terminent à `t`, jamais `center=True`. Le GARCH est ajusté par maximum de vraisemblance sur 2000-2018 uniquement, puis la récurrence est rejouée sur toute la série : la variance à une date donnée ne dépend que des rendements déjà passés. Les paramètres estimés donnent `alpha + beta` proche de 0,96, donc une persistance du choc d'une vingtaine de séances.

Le `RobustScaler` (médiane et écart interquartile) est ajusté sur l'entraînement seul, puis appliqué aux autres périodes. Les valeurs sont ensuite bornées à plus ou moins 8 écarts robustes. Ce plafond est un garde-fou contre une entrée pathologique, pas une suppression des chocs : la volatilité de mars 2020 reste largement au-dessus de la médiane et reste visible par le réseau.

## Découpage

| Période | Dates | Séances | Fenêtres | Rôle |
|---|---|---|---|---|
| Entraînement | 2000-01-01 au 2018-12-31 | 4 468 lignes | 4 468 | crise 2008, effondrement pétrolier 2014-2016 |
| Validation | 2019-01-02 au 2021-12-31 | 754 | 754 | krach covid, guerre des prix du pétrole |
| Test | 2022-01-03 au dernière séance | 1 212 | 1 212 | Ukraine, inflation, choc gazier |

Le découpage est chronologique, sans mélange. Une fenêtre de validation peut regarder les soixante dernières séances de l'entraînement : ces cours étaient connus au moment de la décision. Ce qui ne traverse pas la frontière, ce sont les étiquettes, les paramètres du scaler et les paramètres du GARCH. Les plis glissants ajoutent un embargo de 20 séances pour éviter que l'étiquette du dernier jour d'entraînement recouvre le premier jour évalué.

## Architecture

Deux variantes comparées sur la validation, avec les mêmes callbacks et le même nombre maximal d'époques :

- simple : `Input(60,18) -> LSTM(64) -> Dropout(0.10) -> Dense(64, relu) -> Dropout(0.05) -> Dense(20)`
- empilée : `Input(60,18) -> LSTM(64, return_sequences=True) -> Dropout(0.10) -> LSTM(32) -> Dense(64, relu) -> Dropout(0.05) -> Dense(20)`

`return_sequences=True` est indispensable sur le premier LSTM de la variante empilée, sinon la deuxième couche ne reçoit que le dernier état. La variante retenue est celle qui minimise `val_loss`, avec une préférence pour la plus simple si l'écart est marginal. Bhandari et al. (2022) observent sur le S&P 500 qu'un LSTM à une couche bat des empilements plus profonds ; on vérifie sur nos données au lieu de reprendre le résultat.

| Réglage | Valeur | Justification |
|---|---|---|
| Perte | Huber, delta 1 | quadratique près de zéro, linéaire sur les chocs ; la kurtose mesurée est très au-dessus de 3 |
| Optimiseur | Adam, lr 1e-3, `clipnorm=1.0` | évite une explosion de gradient sur mars 2020 |
| Batch | 64, `shuffle=False` | l'ordre du temps reste explicite |
| Arrêt | EarlyStopping patience 10, `restore_best_weights=True` | garde la meilleure époque validation, pas la dernière |
| Taux | ReduceLROnPlateau, facteur 0.5, patience 6 | descendre dans le minimum sans changer la structure |

Pas de LSTM bidirectionnel : lire la séquence à l'envers amènerait du futur dans une prévision causale. Pas d'attention, pas de CNN-LSTM, pas de grande recherche d'hyperparamètres : ces complexes se justifient seulement après qu'un petit modèle a été battu honnêtement.

Le modèle final est réentraîné sur toutes les fenêtres avec le nombre d'époques retenu par l'arrêt anticipé. Les métriques de test restent celles du modèle entraîné jusqu'en 2021 ; la prévision à 20 jours vient des poids réentraînés sur toute l'histoire. Les deux ne doivent pas être confondus, et le rapport le dit.

## Évaluation

Comparaison sur les mêmes dates, la même cible et les mêmes fenêtres :

- persistance : `P[t+h] = P[t]` ;
- moyenne des rendements de l'entraînement ;
- Ridge multi-sorties sur les fenêtres aplaties ;
- le LSTM.

Métriques en dollars sur le cours reconstruit : MAE, RMSE, MAPE, biais, direction du rendement cumulé à 20 jours, erreur par horizon. Test de Diebold-Mariano avec variance HAC sur 19 décalages pour tenir compte du chevauchement des erreurs à 20 jours. Résultats séparés en régime calme et turbulent, avec un seuil fixé au 75e centile du `vol_20` de l'entraînement. Deux plis glissants avec fenêtre d'apprentissage croissante pour regarder la dispersion, pas seulement la moyenne.

La persistance est la référence à battre. Sur une action qui monte en moyenne, répéter le cours actuel donne déjà une erreur faible et une courbe qui colle au réel. Un LSTM capable d'afficher une prévision spectaculaire sans battre cette référence n'a rien démontré.

## Version PyTorch

Le notebook 03 reprend exactement les mêmes tenseurs, la même cible et les mêmes périodes. La boucle est écrite à la main : `HuberLoss(delta=1)`, Adam, `clip_grad_norm_`, copie du meilleur `state_dict`, scheduler `ReduceLROnPlateau`, évaluation sous `no_grad` et `eval()`. La classe `LSTMMultiSorties` calque la variante simple de Keras : LSTM 64, dropout, dense 64 ReLU, dropout, tête 20.

Deux raisons à cette duplication. Les deux frameworks n'ayant pas la même initialisation ni les mêmes détails numériques, des trajectoires proches montrent que le résultat vient des données. Surtout, l'application peut choisir son runtime sans réécrire le preprocessing. Les deux prévisions à 20 jours sont comparées dans le notebook 04, et leurs exports ONNX sont vérifiés séparément.

À la place du Grad-CAM des CNN, le notebook PyTorch contient une carte d'occlusion : on met une variable ou une séance à zéro dans la fenêtre et on mesure la variation de la somme des rendements prédits. Ça montre ce sur quoi le réseau s'appuie, pas pourquoi. Les variables étant corrélées, une faible variation ne prouve pas que l'information est inutile.

## Chocs et changements de régime

Trois dispositions prises avant l'entraînement :

1. les séances de mars 2020, de 2014-2016 et de 2022 restent dans les données sans écrêtage de la cible ; les écraser reviendrait à entraîner sur un marché qui n'a jamais existé ;
2. la perte Huber limite l'influence d'une poignée de jours extrêmes sur le gradient, sans effacer leur information ;
3. la volatilité GARCH et le VIX donnent au réseau un signal explicite de régime, en plus des rendements.

Le brut WTI est entré comme variable parce que les chocs de XOM sont souvent des chocs de brut : la guerre des prix de mars 2020 et l'invasion de l'Ukraine en 2022 se lisent d'abord sur `CL=F`. Limite connue : le contrat de tête roule chaque mois, ce qui ajoute du bruit ; je ne lisse pas pour ne pas introduire de future information.

Lu et Zhang (2026) proposent Gsigmoid-LSTM, où la volatilité GARCH module directement la porte d'oubli. C'est plus propre théoriquement que la fusion au niveau des variables, mais cela impose une cellule LSTM personnalisée, complique la sérialisation `.keras` et l'export ONNX, et ajoute un paramètre à régler. Version documentée, non retenue ici pour garder un paquet intégrable tel quel. Le notebook 02 le dit aussi.

Les bandes d'incertitude viennent des quantiles 5 % et 95 % de l'erreur cumulée observée sur validation et test, chaque erreur étant divisée par la volatilité de sa propre origine. À l'inférence, on multiplie par la volatilité `vol_20` du dernier jour. Sans cette normalisation, on collerait les erreurs de mars 2020 sur une prévision calme de 2026 et on produirait une fourchette de plusieurs centaines de dollars. Elles mesurent la dispersion passée des erreurs, pas un risque futur, et sous-estiment un choc sans précédent.

## Prévision et rapport

`outputs/prediction_20_jours.csv` donne, pour chaque jour de 1 à 20, la date, le prix prédit et les deux bornes. `outputs/rapport_prediction_20_jours.md` reprend la trajectoire, les métriques hors échantillon et les limites. Les dates sont des jours ouvrés calculés par `pandas.bdate_range` : les jours fériés de la NYSE ne sont pas retirés, c'est une approximation documentée.

Ce rapport est un exercice de prévision statistique. Il ne dit pas quoi acheter, ne simule pas de stratégie, ne compte ni frais ni spread, et n'intègre aucune actualité ni résultat trimestriel.

## Fichiers sauvegardés

`outputs/modele_final/` contient :

| Fichier | Rôle |
|---|---|
| `lstm_xom.keras` | modèle complet, format Keras 3, pour reprise d'entraînement et inférence Python |
| `model.weights.h5` | poids seuls |
| `scaler.joblib` | RobustScaler ajusté sur l'entraînement, à ne jamais réajuster |
| `config.json` | ordre des 18 variables, échelles de cible, fenêtre, horizon, architecture, périodes |
| `metadata.json` | versions, empreintes SHA-256, métriques, origine des données, résultat de l'export ONNX |
| `lstm_xom.onnx` | export pour une application hors Python, vérifié contre Keras |
| `model_summary.txt` | résumé des couches et nombre de paramètres |
| `README.md` | exemple de chargement et de prédiction |

`outputs/pytorch/` contient les équivalents PyTorch : `model.safetensors`, `model_state_dict.pt`, `lstm_xom_torch.onnx`, `config.json`, `metadata.json`, `README.md`, le rapport, les figures et `prediction_20_jours.csv`.

`outputs/` contient aussi `fenetres.npz`, `config_cible.json`, `split_manifest.csv`, `statistiques.json`, `metriques.json`, `journal_entrainement.csv`, `validation_glissante.csv`, `residus_predictions.npz`, les figures et le rapport.

## Correction du 2026-12-05 : reconstruction, sauvegarde PyTorch, vérification Yahoo

En revérifiant le projet le 2026-12-05, on a trouvé un vrai bogue, et il faut le dire nettement plutôt que de rassurer pour rien.

La cible `cible_h` est déjà le rendement cumulé de `t` à `t+h`. Or `trajectoires_prix()`, `quantiles_residus()` et `prevoir()` faisaient un `cumsum` supplémentaire avant `exp()`. Tout ce qui passait par là était gonflé : sur le test Keras on lisait une MAE de 39,52 $ et une MAPE de 30,87 %, des « réels » à 1 894,40 $ le 2022-09-30, et une borne haute à 1 096,47 $ à 20 séances. Les poids, les fenêtres, le scaler et les étiquettes étaient bons ; seule la remise en dollars était fausse. Au passage, une coquille dans `diebold_mariano()` (`statistic` au lieu de `statistique`) rendait la fonction inutilisable depuis la retouche du 2026-12-02.

Deuxième trou : le notebook 03 s'était arrêté avant sa cellule de sauvegarde. `outputs/pytorch/` ne contenait ni poids, ni ONNX, ni `metadata.json`, et `application_exemple.py` n'existait pas, contrairement à ce que ce document annonçait. `finaliser_modeles.py` refait donc les deux entraînements avec le même protocole (choix sur la validation, test mesuré une fois, final réentraîné sur tout avec l'époque retenue) et sauvegarde au format natif de chaque framework : `.keras` + poids + ONNX vérifié côté Keras, `safetensors` + `state_dict.pt` + ONNX vérifié côté PyTorch. `verifier_artefacts.py` recharge ensuite les paquets seuls et rejoue les deux prévisions : écart nul sur les CSV, écart ONNX de 4,5e-08 (Keras) et 3,0e-08 (PyTorch). Les anciennes sorties fautives sont gardées en trace sous les noms `*_avant_correction_2026-12-05`.

Les métriques corrigées, sur le même test de 1 212 origines (2022-2026) :

| Modèle | MAE $ | RMSE $ | MAPE % | Direction 20j |
|---|---:|---:|---:|---:|
| Persistance | 4,42 | 6,02 | 3,82 | 41,0 % |
| Moyenne d'entraînement | 4,40 | 6,00 | 3,81 | 59,0 % |
| Ridge | 5,08 | 6,77 | 4,42 | 49,4 % |
| LSTM Keras (empilée) | 4,39 | 5,98 | 3,80 | 56,0 % |
| LSTM PyTorch (simple) | 4,38 | 5,97 | 3,79 | 57,4 % |

Lecture honnête : le LSTM bat nettement Ridge (Diebold-Mariano : Keras p = 0,0104, PyTorch p = 0,0054), mais il ne s'éloigne presque pas de la persistance en erreur (MAE inférieure de 0,7 % côté Keras, 0,9 % côté PyTorch ; DM Keras vs persistance p = 0,545, PyTorch p = 0,029). L'époque retenue sur la validation est 1 dans les deux frameworks : après une époque, la perte de validation se dégrade. Le réseau s'ajuste vite, puis n'apprend plus rien de transférable sur ces rendements. Ce n'est pas « très grande capacité de généralisation » au sens marketing ; c'est un modèle qui tient sur du jamais-vu (test intact + deux plis glissants : MAE 4,03 $ puis 3,08 $ en Keras, 3,93 $ puis 3,08 $ en PyTorch) sans inventer un signal qui n'y est pas. La direction à 20 jours (56-57 %) est au-dessus du hasard, l'erreur reste celle d'une marche quasi aléatoire.

Vérification Yahoo du 2026-12-05 (endpoint `chart`, même paramétrage que le notebook 01) : sur les 6 768 séances communes, l'écart maximal des clôtures entre `donnees/xom_ohlcv.csv` et Yahoo frais est de 2,8e-14 $. Les données locales sont conformes, au centime près, sur toute la série. Quatre séances sont arrivées depuis le snapshot : 2026-12-01 à 162,11 $, 12-02 à 163,06 $, 12-03 à 161,37 $, 12-04 à 162,30 $. Confrontées à la prévision corrigée d'origine 2026-11-30 (161,50 $), les erreurs sont de -0,53 $, -1,20 $, +1,01 $, +0,16 $ en Keras (MAE réalisée 0,73 $) et -0,60 $, -1,05 $, +0,76 $, -0,01 $ en PyTorch (0,60 $), contre 0,78 $ pour la persistance sur ces quatre jours. Quatre points ne font pas une preuve, mais la trajectoire corrigée à 20 séances (Keras : 165,80 $, bande 138,44-189,83 $ ; PyTorch : 164,44 $) a des ordres de grandeur normaux, là où l'ancienne affichait 200,15 $ avec une borne à 1 096 $.

Dernier ajout : la détection hors champ des fenêtres. `outputs/ood_lstm.json` contient, par variable, les quantiles 0,1 % et 99,9 % de l'entraînement (2000-2018, variables brutes). La fenêtre courante est déclarée hors champ si au moins trois variables ont plus de 10 % de leurs 60 valeurs hors de ces bornes. Sur la fenêtre du 2026-11-30, aucune variable ne dépasse : la prévision est dans le champ.

## Intégration

Le contrat d'entrée est un tenseur `float32` de forme `(batch, 60, 18)`, avec les variables dans l'ordre exact de `config.json`. L'application doit calculer les indicateurs puis appliquer le scaler sauvegardé ; le modèle ne fait que transformer ce vecteur en vingt rendements mis à l'échelle. `application_exemple.py` montre un service FastAPI qui garde le modèle en mémoire et expose `/predict` et `/sante`.

L'ONNX a la même forme d'entrée que Keras. Contrairement aux CNN d'images du projet précédent, aucune transposition NHWC/NCHW n'est nécessaire : la dimension 60 est le temps et la dimension 18 les variables dans les deux formats.

Avant mise en production, vérifier : fraîcheur de la dernière séance, ordre des colonnes, scaler rechargé et non réajusté, SHA-256 du modèle conforme à `metadata.json`, élargissement de la bande si la volatilité sort de l'historique, réentraînement avec le même protocole chronologique, et absence de conseil en investissement dans l'interface.

## Pièges repérés, et ce qui a été fait

| Piège | Ce qui est fait ici |
|---|---|
| Normalisation ajustée sur toute la série | RobustScaler ajusté sur 2000-2018 seulement |
| Indicateur centré ou décalé vers l'avenir | tous les `rolling` se terminent à `t`, aucun `center=True` |
| Split aléatoire ou K-fold mélangé | blocs contigus dans l'ordre du temps |
| Cible lissée ou débruitée avant évaluation | cible brute, jamais filtrée ; le bruit est le vrai marché |
| Absence de référence naïve | persistance, moyenne et Ridge comparés systématiquement |
| Meilleur résultat sur N essais, sans distribution | deux variantes seulement, choix sur validation, dispersion des plis rapportée |
| Modèle d'un jour appelé 20 fois | tête multi-sorties directe, pas de boucle autoregressive |
| LSTM bidirectionnel | écarté explicitement |
| Prévision du niveau non stationnaire | prévision des rendements puis reconstruction |
| Fenêtres qui se chevauchent sans embargo | embargo de 20 séances dans la validation glissante |
| Données jointes par date de publication fiscale | aucune donnée fondamentale utilisée ; contexte de marché uniquement |
| Chocs écrêtés ou supprimés | conservés, perte robuste à la place |
| Erreur comparée au cours de départ oubliée | direction mesurée par rapport à `P[t]`, pas à `P[t+1]` |
| Export sauvegardé sans contrôle | parité Keras/ONNX mesurée et inscrite dans `metadata.json` |
| Survie biaisée sur un univers d'actions | une seule entreprise, le biais ne s'applique pas ici ; il reviendrait sur un panier |

## Références

- Hochreiter et Schmidhuber, 1997, *Long Short-Term Memory* : les portes et l'état de cellule. [MIT Press](https://direct.mit.edu/neco/article/9/8/1735/6109/Long-Short-Term-Memory)
- Keras, *LSTM layer*, *ModelCheckpoint*, *EarlyStopping*, *Save and serialize* : formes d'entrée, `return_sequences`, callbacks, formats `.keras`. [keras.io](https://keras.io/api/layers/recurrent_layers/lstm/)
- Bhandari et al., 2022 : LSTM une couche contre piles profondes sur l'indice S&P 500, avec indicateurs techniques et macroéconomiques.
- Sitaula et Opitz, 2026, *A Methodologically Rigorous Benchmark of Linear Regression, RNN, and LSTM for S&P 500 Forecasting* : trois sources d'inflation des résultats : cible débruitée, absence de persistance, meilleur essai sur N. [arXiv:2611.27978](https://arxiv.org/abs/2611.27978)
- Lu et Zhang, 2026, *Learning volatility-adaptive forgetting via GARCH-modulated LSTM* : modulation de la porte d'oubli par la volatilité GARCH. [arXiv:2610.24386](https://arxiv.org/abs/2610.24386)
- Engle 1982, Bollerslev 1986 : GARCH(1,1) et variance conditionnelle.
- Diebold et Mariano, 1995 : test de différence de perte entre prévisions, avec variance HAC.
- Hyndman et Athanasopoulos, *Forecasting: Principles and Practice* : splits chronologiques, validation glissante, références naïves. [otexts](https://otexts.com/fpp3/)
- Bergmeir, Hyndman et Koo, 2018 : validation time-series et fuite d'information.
- Yahoo Finance, endpoint `chart` : OHLC ajustés des splits, `adjclose` ajusté des dividendes. [documentation](https://help.yahoo.com/kb/SLN2311.html)
- Guide *Stock Price Prediction with LSTM: A Leak-Free Python Tutorial* : liste de contrôle des fuites, périodes chevauchantes, coûts de transaction. [TechYorker](https://techyorker.com/stock-price-prediction-with-lstm-a-leak-free-python-tutorial-and-evaluation-guide)

## Ce que ce travail ne prouve pas

Un résultat correct sur le test ne montre pas que le réseau comprend pourquoi XOM bouge, ni que la relation apprise est causale. Il ne garantit pas qu'une erreur plus faible se transforme en rendement après frais, spread et glissement. Il ne survit pas automatiquement à un autre fournisseur de données, à une autre période ou à un régime que l'entraînement n'a pas connu.

La conclusion la plus honnête est plus modeste : le LSTM est une base de modélisation séquentielle, évaluée ici avec un protocole qui évite les fuites et compare aux références simples. Si la persistance gagne, il faut le dire et garder la persistance.
