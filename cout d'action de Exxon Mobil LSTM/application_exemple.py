# Service FastAPI minimal pour la prévision XOM à 20 jours.
# Lancer depuis le dossier du projet :
#     uvicorn application_exemple:app --host 0.0.0.0 --port 8000
import json
import os
from contextlib import asynccontextmanager

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

import lstm_xom as m

BASE = os.path.dirname(os.path.abspath(__file__))
DOSSIER_DONNEES = os.path.join(BASE, "donnees")
DOSSIER_MODELE = os.path.join(BASE, "outputs", "modele_final")

modele = None
scaler = None
echelle = None
statistiques = None
config = None


def charger():
    from tensorflow import keras
    global modele, scaler, echelle, statistiques, config
    modele = keras.models.load_model(os.path.join(DOSSIER_MODELE, "lstm_xom.keras"), compile=False)
    scaler = joblib.load(os.path.join(DOSSIER_MODELE, "scaler.joblib"))
    with open(os.path.join(DOSSIER_MODELE, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    echelle = np.array(config["echelle_cible"])
    with open(os.path.join(BASE, "outputs", "statistiques.json"), encoding="utf-8") as f:
        statistiques = json.load(f)


@asynccontextmanager
async def lifespan(application: FastAPI):
    charger()
    yield


app = FastAPI(title="XOM LSTM 20 jours", lifespan=lifespan)


class PointPrevision(BaseModel):
    jour: int
    date: str
    prediction: float
    borne_basse_90: float
    borne_haute_90: float


@app.get("/predict", response_model=list[PointPrevision])
def predict() -> list[PointPrevision]:
    xom = pd.read_csv(os.path.join(DOSSIER_DONNEES, "xom_ohlcv.csv"),
                      index_col=0, parse_dates=True)
    ctx = m.lire_contextes(DOSSIER_DONNEES)
    df = m.construire_variables_inference(
        xom, m.aligner_contextes(xom, ctx), statistiques
    )
    resultat = m.prevoir(df, DOSSIER_MODELE, echelle,
                         utiliser_residus=True, modele=modele, scaler=scaler,
                         mode_cible=config["mode_cible"],
                         vol_reference=config["vol_reference"])
    return [
        PointPrevision(
            jour=int(row.jour),
            date=str(row.date.date()),
            prediction=float(row.prediction),
            borne_basse_90=float(row.borne_basse_90),
            borne_haute_90=float(row.borne_haute_90),
        )
        for row in resultat.itertuples()
    ]


@app.get("/sante")
def sante() -> dict:
    return {"modele_charge": modele is not None, "horizon": m.HORIZON}
