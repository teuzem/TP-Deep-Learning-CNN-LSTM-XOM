# Rapport de prévision : XOM sur 20 séances

Données Yahoo Finance, cours de clôture affiché, NYSE, USD.
Prévision établie le 2026-12-05 à partir de la séance du 2026-11-30, cours de départ 161.50 USD.
Volatilité 20 séances à l'origine : 0.0194. La cible du réseau est divisée par cette grandeur.

## Trajectoire (modèle final Keras, réentraîné sur toute l'histoire)

| Jour | Date | Prévision USD | Borne basse 90 % | Borne haute 90 % | Rendement cumulé |
|---:|---|---:|---:|---:|---:|
| 1 | 2026-12-01 | 161.58 | 155.88 | 167.03 | +0.01 % |
| 2 | 2026-12-02 | 161.86 | 154.01 | 169.39 | +0.10 % |
| 3 | 2026-12-03 | 162.38 | 152.07 | 171.42 | +0.48 % |
| 4 | 2026-12-04 | 162.46 | 150.93 | 172.87 | +0.85 % |
| 5 | 2026-12-07 | 162.17 | 149.69 | 174.28 | +1.04 % |
| 6 | 2026-12-08 | 162.05 | 148.06 | 175.29 | +1.15 % |
| 7 | 2026-12-09 | 162.67 | 147.28 | 176.61 | +1.47 % |
| 8 | 2026-12-10 | 162.65 | 145.81 | 178.12 | +2.02 % |
| 9 | 2026-12-11 | 163.28 | 145.90 | 179.07 | +2.96 % |
| 10 | 2026-12-14 | 163.14 | 144.96 | 180.01 | +3.34 % |
| 11 | 2026-12-15 | 163.12 | 144.20 | 180.44 | +3.51 % |
| 12 | 2026-12-16 | 162.87 | 142.67 | 181.26 | +3.98 % |
| 13 | 2026-12-17 | 163.53 | 142.28 | 182.78 | +4.56 % |
| 14 | 2026-12-18 | 163.23 | 141.59 | 184.26 | +4.84 % |
| 15 | 2026-12-21 | 163.47 | 140.63 | 185.08 | +5.52 % |
| 16 | 2026-12-22 | 164.16 | 139.71 | 185.69 | +6.73 % |
| 17 | 2026-12-23 | 164.23 | 139.43 | 186.14 | +7.85 % |
| 18 | 2026-12-24 | 165.45 | 140.33 | 188.36 | +8.90 % |
| 19 | 2026-12-25 | 164.52 | 138.10 | 188.18 | +9.60 % |
| 20 | 2026-12-28 | 165.80 | 138.44 | 189.83 | +10.99 % |

## Résultat hors échantillon, modèles réglés sur la validation puis mesurés sur le test (2022-2026)

| Modèle | MAE USD | RMSE USD | MAPE % | Direction à 20 jours |
|---|---:|---:|---:|---:|
| persistence | 4.42 | 6.02 | 3.82 | 41.0 % |
| moyenne_entrainement | 4.40 | 6.00 | 3.81 | 59.0 % |
| ridge | 5.08 | 6.77 | 4.42 | 49.4 % |
| lstm | 4.39 | 5.98 | 3.80 | 56.0 % |
| lstm_pytorch | 4.38 | 5.97 | 3.79 | 57.4 % |

Correction du 2026-12-05 : l'ancienne reconstruction cumulait deux fois les rendements. Les chiffres ci-dessus sont recalculés sans ce double cumul ; les anciennes valeurs (MAE ~39 $, bornes jusqu'à 1 096 $) sont gardées en trace dans `metriques_avant_correction_2026-12-05.json`.

## Limites

- Un cours est approximativement une marche aléatoire. Prévoir le niveau à 20 jours reste incertain.
- Aucune donnée de news, de résultats trimestriels ou de positionnement n'entre dans le modèle.
- `CL=F` roule chaque mois, ce qui ajoute du bruit au signal pétrolier.
- Le modèle ne dit pas quoi acheter. Il n'y a ici ni coût de transaction, ni spread, ni taille de position.
- Les dates sont des jours ouvrés calculés, pas le calendrier exact de la NYSE (25 décembre inclus, à tort).
- Ce rapport est un travail de prévision statistique, pas un conseil en investissement.
