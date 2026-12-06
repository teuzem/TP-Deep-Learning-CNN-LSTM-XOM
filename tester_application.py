# -*- coding: utf-8 -*-
"""Test de fumée des deux pages Streamlit, sans navigateur.

Usage (à la racine du projet) :
    python tester_application.py

Le test démarre l'application, ouvre la page CNN puis la page LSTM et vérifie
qu'aucune exception n'est levée. Il utilise Streamlit AppTest, déjà fourni avec
Streamlit : aucune dépendance supplémentaire.

La version Keras n'est testée que si TensorFlow est installé ; sinon la page
fonctionne avec PyTorch, ce qui est le profil de déploiement par défaut.
"""
from __future__ import annotations

import os
import sys

RACINE = os.path.dirname(os.path.abspath(__file__))
os.chdir(RACINE)
sys.path.insert(0, RACINE)


def main() -> int:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(os.path.join(RACINE, "app_streamlit.py"), default_timeout=180)
    at.run()
    if at.exception:
        print("ECHEC page CNN :", [str(e.value) for e in at.exception])
        return 1
    print("OK    page CNN")

    at.radio[0].set_value("Cours d'Exxon Mobil (LSTM)")
    at.run()
    if at.exception:
        print("ECHEC page LSTM :", [str(e.value) for e in at.exception])
        return 1
    print("OK    page LSTM")
    print("Les deux pages se chargent sans exception.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
