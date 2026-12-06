# -*- coding: utf-8 -*-
"""Contrôle avant un push GitHub : tailles des fichiers et artefacts requis.

Usage (à la racine du projet, après git init) :
    python verifier_avant_push.py

GitHub refuse un fichier de plus de 100 Mo et recommande un dépôt sous 1 Go.
Le script sort en code 1 si un fichier bloque le push ou si un fichier
nécessaire à l'application Streamlit manque.
"""
from __future__ import annotations

import os
import subprocess
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

LIMITE_FICHIER_MO = 100.0       # refus dur de GitHub
AVERTISSEMENT_FICHIER_MO = 50.0  # avertissement GitHub
AVERTISSEMENT_DEPOT_MO = 950.0   # marge sous le 1 Go conseillé

# Fichiers réellement lus par l'application déployée, dans les deux frameworks.
FICHIERS_REQUIS = [
    "app_streamlit.py",
    "requirements.txt",
    ".streamlit/config.toml",
    "CNN Pavament-cracks/external-test",
    "CNN Pavament-cracks/Transfert Learning Pavament-cracks/app_streamlit.py",
    "CNN Pavament-cracks/Transfert Learning Pavament-cracks/outputs/transfer_learning/pytorch/modele_pytorch.py",
    "CNN Pavament-cracks/Transfert Learning Pavament-cracks/outputs/transfer_learning/pytorch/model.safetensors",
    "CNN Pavament-cracks/Transfert Learning Pavament-cracks/outputs/transfer_learning/pytorch/metadata.json",
    "CNN Pavament-cracks/Transfert Learning Pavament-cracks/outputs/transfer_learning/pytorch/ood_params.npz",
    "CNN Pavament-cracks/Transfert Learning Pavament-cracks/outputs/transfer_learning/tensorflow/model.keras",
    "CNN Pavament-cracks/Transfert Learning Pavament-cracks/outputs/transfer_learning/tensorflow/metadata.json",
    "CNN Pavament-cracks/Transfert Learning Pavament-cracks/outputs/transfer_learning/tensorflow/ood_params.npz",
    "cout d'action de Exxon Mobil LSTM/application_streamlit.py",
    "cout d'action de Exxon Mobil LSTM/lstm_xom.py",
    "cout d'action de Exxon Mobil LSTM/donnees/xom_ohlcv.csv",
    "cout d'action de Exxon Mobil LSTM/donnees/contextes_ohlcv.csv",
    "cout d'action de Exxon Mobil LSTM/outputs/modele_final/config.json",
    "cout d'action de Exxon Mobil LSTM/outputs/modele_final/scaler.joblib",
    "cout d'action de Exxon Mobil LSTM/outputs/modele_final/lstm_xom.keras",
    "cout d'action de Exxon Mobil LSTM/outputs/modele_final/metadata.json",
    "cout d'action de Exxon Mobil LSTM/outputs/pytorch/modele_pytorch.py",
    "cout d'action de Exxon Mobil LSTM/outputs/pytorch/model.safetensors",
    "cout d'action de Exxon Mobil LSTM/outputs/pytorch/metadata.json",
    "cout d'action de Exxon Mobil LSTM/outputs/metriques.json",
    "cout d'action de Exxon Mobil LSTM/outputs/statistiques.json",
    "cout d'action de Exxon Mobil LSTM/outputs/ood_lstm.json",
    "cout d'action de Exxon Mobil LSTM/outputs/residus_predictions.npz",
]

# Fichiers qui ne doivent JAMAIS être poussés : dataset Kaggle d'entraînement,
# tenseurs de preprocessing et caches d'embeddings produits par les notebooks.
FICHIERS_INTERDITS = [
    "CNN Pavament-cracks/pavament-crack-data",
    "CNN Pavament-cracks/Pavament-cracks Baseline CNN/outputs/from_scratch/tensors",
    "CNN Pavament-cracks/Transfert Learning Pavament-cracks/outputs/transfer_learning/pytorch/embeddings_cache.npz",
    "CNN Pavament-cracks/Transfert Learning Pavament-cracks/outputs/transfer_learning/tensorflow/embeddings_cache.npz",
]


def racine_git() -> str:
    try:
        sortie = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            capture_output=True, check=True, text=True,
        ).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        sys.exit("ERREUR : pas de dépôt Git ici. Lancez d'abord : git init -b main")
    return sortie


def fichiers_a_pousser(racine: str) -> list[str]:
    """Fichiers suivis + non suivis non ignorés, c'est-à-dire ce que Git poussera."""
    sortie = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=racine, capture_output=True, check=True,
    ).stdout
    return [p for p in sortie.decode("utf-8").split("\0") if p]


def main() -> int:
    racine = racine_git()
    os.chdir(racine)
    candidats = fichiers_a_pousser(racine)

    infos = []
    for rel in candidats:
        chemin = os.path.join(racine, rel)
        if os.path.isfile(chemin):
            infos.append((os.path.getsize(chemin), rel))
    infos.sort(reverse=True)

    total_mo = sum(taille for taille, _ in infos) / (1024 * 1024)
    print(f"Fichiers à pousser : {len(infos)}")
    print(f"Taille totale     : {total_mo:.1f} Mo")
    print("Plus gros fichiers :")
    for taille, rel in infos[:10]:
        print(f"  {taille / (1024 * 1024):8.2f} Mo  {rel}")

    problemes = 0
    for taille, rel in infos:
        mo = taille / (1024 * 1024)
        if mo > LIMITE_FICHIER_MO:
            print(f"ERREUR  : {rel} fait {mo:.1f} Mo (> {LIMITE_FICHIER_MO:.0f} Mo) : GitHub refusera le push.")
            problemes += 1
        elif mo > AVERTISSEMENT_FICHIER_MO:
            print(f"ATTENTION : {rel} fait {mo:.1f} Mo (> {AVERTISSEMENT_FICHIER_MO:.0f} Mo).")

    if total_mo > AVERTISSEMENT_DEPOT_MO:
        print(f"ATTENTION : dépôt de {total_mo:.1f} Mo, proche de la limite conseillée de 1 Go.")

    suivis = set(candidats)

    def versionne(rel: str) -> bool:
        """Vrai si le fichier, ou au moins un fichier du dossier, sera poussé."""
        if rel in suivis:
            return True
        prefixe = rel.rstrip("/") + "/"
        return any(p.startswith(prefixe) for p in suivis)

    print("Artefacts de l'application :")
    for rel in FICHIERS_REQUIS:
        chemin = os.path.join(racine, rel)
        if not os.path.exists(chemin):
            print(f"ERREUR  : manquant sur le disque : {rel}")
            problemes += 1
        elif not versionne(rel):
            print(f"ERREUR  : présent mais ignoré par .gitignore : {rel}")
            problemes += 1
        else:
            print(f"OK      : {rel}")

    print("Fichiers qui doivent rester hors de Git :")
    for rel in FICHIERS_INTERDITS:
        if versionne(rel):
            print(f"ERREUR  : {rel} serait poussé alors qu'il doit rester ignoré.")
            problemes += 1
        else:
            print(f"OK      : {rel} reste ignoré")

    if problemes:
        print(f"\n{problemes} problème(s). Corrigez avant de pousser.")
        return 1
    print("\nTout est prêt : aucun fichier ne bloque le push GitHub.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
