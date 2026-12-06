"""Pipeline XOM / LSTM, 20 séances à l'avance.

Tout ce qui sert plus d'une fois est ici : téléchargement Yahoo, construction
des variables, découpage chronologique, fenêtres, modèle, évaluation,
prédiction et sauvegarde. Les notebooks appellent ces fonctions et gardent
le code d'analyse en propre.

Principe directeur : aucune donnée du futur ne rentre dans une variable,
ni dans un scaler, ni dans un choix d'hyperparamètre.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore", category=FutureWarning)

TICKER = "XOM"
TICKERS_CONTEXTE = ["CL=F", "^GSPC", "^VIX"]
DEBUT = "2000-01-01"
FIN = None                       # None = jusqu'au jour courant
LOOKBACK = 60                    # séances observées en entrée
HORIZON = 20                     # séances à prédire
GRAINE = 42

BORNES = {
    "entrainement": ("2000-01-01", "2018-12-31"),
    "validation":   ("2019-01-01", "2021-12-31"),
    "test":         ("2022-01-01", None),
}

VARIABLES = [
    "ret_1", "ret_5", "ret_20",
    "vol_20", "vol_60", "garch_vol",
    "range_hl", "ret_oc", "volume_z20",
    "rsi_14", "macd_norm", "macd_signal", "bb_position", "drawdown_252",
    "wti_ret_1", "wti_ret_5", "spx_ret_1", "vix_log",
]

URL_YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart/{}"


# ---------------------------------------------------------------------------
# 1. Données
# ---------------------------------------------------------------------------

def telecharger_yahoo(symbol: str, debut: str = DEBUT, fin: str | None = FIN) -> tuple[pd.DataFrame, dict]:
    """OHLCV quotidien via l'endpoint public chart de Yahoo Finance.

    Les OHLC renvoyés déjà corrigés des splits ; adjclose corrigé en plus
    les dividendes. On garde les deux pour documenter l'écart.
    """
    borne_fin = fin or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    params = {
        "period1": int(pd.Timestamp(debut, tz="UTC").timestamp()),
        "period2": int((pd.Timestamp(borne_fin, tz="UTC") + pd.Timedelta(days=1)).timestamp()),
        "interval": "1d",
        "events": "div,split",
    }
    reponse = requests.get(
        URL_YAHOO.format(symbol), params=params, timeout=45,
        headers={"User-Agent": "Mozilla/5.0 (compatible; projet-enseignement/1.0)"},
    )
    reponse.raise_for_status()
    chart = reponse.json()["chart"]
    if chart["error"] is not None:
        raise RuntimeError(f"Yahoo: {chart['error']}")
    resultat = chart["result"][0]

    date = pd.to_datetime(resultat["timestamp"], unit="s", utc=True).tz_localize(None).normalize()
    quote = resultat["indicators"]["quote"][0]
    df = pd.DataFrame({k: v for k, v in quote.items()}, index=date)
    df.index.name = "date"
    if "adjclose" in resultat["indicators"]:
        df["adjclose"] = resultat["indicators"]["adjclose"][0].get("adjclose")

    df = df[~df.index.duplicated(keep="last")].sort_index()
    # Une séance sans cotation ne doit pas devenir un rendement nul : on la retire.
    df = df.dropna(subset=["open", "high", "low", "close"])
    evenements = resultat.get("events", {})
    meta = {
        "symbole": symbol,
        "source": URL_YAHOO.format(symbol),
        "parametres": params,
        "devise": resultat["meta"].get("currency"),
        "place": resultat["meta"].get("fullExchangeName"),
        "premiere_seance": str(df.index.min().date()),
        "derniere_seance": str(df.index.max().date()),
        "nombre_seances": int(len(df)),
        "dividendes": len(evenements.get("dividends", {})),
        "splits": list(evenements.get("splits", {}).values()),
        "recupere_le": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return df, meta


def charger_ou_telecharger(dossier_donnees: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Écrit les CSV brut et contexte, avec un fichier de provenance."""
    os.makedirs(dossier_donnees, exist_ok=True)
    chemin_xom = os.path.join(dossier_donnees, "xom_ohlcv.csv")
    chemin_ctx = os.path.join(dossier_donnees, "contextes_ohlcv.csv")
    chemin_prov = os.path.join(dossier_donnees, "provenance.json")

    xom, meta_xom = telecharger_yahoo(TICKER)
    contextes, meta_ctx = {}, {}
    for sym in TICKERS_CONTEXTE:
        try:
            contextes[sym], meta_ctx[sym] = telecharger_yahoo(sym)
        except Exception as exc:                      # contexte facultatif
            print(f"Contexte {sym} indisponible : {exc}")
    xom.to_csv(chemin_xom)
    if contextes:
        pd.DataFrame({
            s.replace("^", "").replace("=", "_"): d["close"] for s, d in contextes.items()
        }).to_csv(chemin_ctx)

    provenance = {
        "xom": meta_xom,
        "contextes": meta_ctx,
        "formats": {
            "close": "cours affiché, déjà ajusté des splits par Yahoo",
            "adjclose": "cours ajusté des splits et des dividendes",
        },
        "sha256": {os.path.basename(p): sha256(p) for p in (chemin_xom, chemin_ctx) if os.path.exists(p)},
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }
    with open(chemin_prov, "w", encoding="utf-8") as f:
        json.dump(provenance, f, ensure_ascii=False, indent=2)
    return xom, contextes, provenance


def sha256(chemin: str) -> str:
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for morceau in iter(lambda: f.read(1 << 20), b""):
            h.update(morceau)
    return h.hexdigest()


def lire_contextes(dossier_donnees: str) -> pd.DataFrame:
    chemin = os.path.join(dossier_donnees, "contextes_ohlcv.csv")
    if not os.path.exists(chemin):
        return pd.DataFrame()
    ctx = pd.read_csv(chemin, index_col=0, parse_dates=True)
    ctx.index = ctx.index.normalize()
    return ctx.rename(columns={"CL_F": "wti", "GSPC": "spx", "VIX": "vix"})


def aligner_contextes(xom: pd.DataFrame, ctx: pd.DataFrame) -> pd.DataFrame:
    """Rallie le contexte sur le calendrier XOM.

    ffill(limit=3) n'utilise que des observations déjà connues : un jour de
    fermeture du pétrole ou du VIX ne fait pas remonter le futur.
    """
    if ctx.empty:
        return pd.DataFrame(index=xom.index)
    commun = ctx.reindex(xom.index).ffill(limit=3)
    # Les tout premiers jours sans historique restent NaN ; construire_variables les retire.
    return commun


# ---------------------------------------------------------------------------
# 2. Statistiques : stationnarité, autocorrélations, GARCH(1,1)
# ---------------------------------------------------------------------------

def test_adf(serie: pd.Series, max_decalages: int = 5) -> dict:
    """Test de Dickey-Fuller augmenté, sans dependance a statsmodels.

    Régression de delta(y) sur y(t-1), les deltas retardés et une constante.
    """
    from scipy.stats import t as loi_t
    y = np.asarray(pd.Series(serie).dropna(), dtype="float64")
    dy = np.diff(y)
    retard = y[:-1]
    # Tout est aligné sur la cible dy[max_decalages:].
    cible = dy[max_decalages:]
    colonnes = [np.ones(len(cible)), retard[max_decalages - 1:-1]]
    for p in range(1, max_decalages + 1):
        colonnes.append(dy[max_decalages - p: len(dy) - p])
    X = np.column_stack(colonnes)
    beta, _, _, _ = np.linalg.lstsq(X, cible, rcond=None)
    residus = cible - X @ beta
    sigma2 = np.sum(residus**2) / (len(cible) - X.shape[1])
    covariance = sigma2 * np.linalg.pinv(X.T @ X)
    statistique = beta[1] / np.sqrt(covariance[1, 1])
    return {"statistique": float(statistique), "p_value_approchee": float(2 * loi_t.cdf(statistique, len(cible) - X.shape[1])),
            "observations": int(len(cible))}


def test_ljung_box(serie: pd.Series, decalages: int = 10) -> dict:
    """Statistique Q de Ljung-Box et p-value chi2."""
    from scipy.stats import chi2
    x = np.asarray(pd.Series(serie).dropna(), dtype="float64")
    n = len(x)
    xc = x - x.mean()
    autocorr = [float(np.sum(xc[k:] * xc[:-k]) / np.sum(xc**2)) for k in range(1, decalages + 1)]
    q = n * (n + 2) * np.sum(np.array(autocorr)**2 / (n - np.arange(1, decalages + 1)))
    return {"statistique_Q": float(q), "p_value": float(chi2.sf(q, decalages)),
            "acf": autocorr, "decalages": decalages}


def variance_garch11(rendements: np.ndarray, omega: float, alpha: float, beta: float,
                     variance_initiale: float | None = None) -> np.ndarray:
    """Recurrence de variance GARCH(1,1), strictement causale."""
    r = np.asarray(rendements, dtype="float64")
    v0 = float(np.var(r)) if variance_initiale is None else variance_initiale
    out = np.empty_like(r)
    v = v0
    for t, rt in enumerate(r):
        v = omega + alpha * (rt - r.mean()) ** 2 + beta * v
        out[t] = v
    return out


def ajuster_garch11(rendements: np.ndarray) -> tuple[float, float, float]:
    """Maximum de vraisemblance gaussien, estimé sur la période d'entraînement.

    La contrainte alpha + beta < 1 garantit une variance inconditionnelle finie.
    """
    r = np.asarray(rendements, dtype="float64")
    r = r - r.mean()
    v0 = float(np.var(r))

    def neg_logvrais(theta):
        w, a, b = theta
        if w <= 0 or a < 0 or b < 0 or a + b >= 0.999:
            return 1e12
        v = variance_garch11(r, w, a, b, v0)
        if np.any(v <= 0):
            return 1e12
        return 0.5 * np.sum(np.log(v) + r**2 / v)

    resultat = minimize(
        neg_logvrais, x0=[v0 * 0.05, 0.08, 0.90], method="L-BFGS-B",
        bounds=[(1e-12, None), (0.0, 0.5), (0.0, 0.995)],
        options={"maxiter": 300, "ftol": 1e-10},
    )
    w, a, b = resultat.x
    return float(w), float(a), float(b)


# ---------------------------------------------------------------------------
# 3. Variables causales
# ---------------------------------------------------------------------------

def rsi_wilder(close: pd.Series, periode: int = 14) -> pd.Series:
    delta = close.diff()
    hausse = delta.clip(lower=0)
    baisse = -delta.clip(upper=0)
    mh = hausse.ewm(alpha=1 / periode, adjust=False, min_periods=periode).mean()
    mb = baisse.ewm(alpha=1 / periode, adjust=False, min_periods=periode).mean()
    rs = mh / (mb + 1e-12)
    return 100 - 100 / (1 + rs)


def _indicateurs(xom: pd.DataFrame, ctx: pd.DataFrame,
                 borne_debut_train: str, borne_fin_train: str,
                 garch: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Calcule les variables causales sur toute la série, cible non incluse."""
    df = xom.copy()
    df["log_close"] = np.log(df["close"])
    df["ret_1"] = df["log_close"].diff()
    df["ret_5"] = df["log_close"].diff(5)
    df["ret_20"] = df["log_close"].diff(20)
    df["vol_20"] = df["ret_1"].rolling(20, min_periods=20).std()
    df["vol_60"] = df["ret_1"].rolling(60, min_periods=60).std()
    df["range_hl"] = (df["high"] - df["low"]) / df["close"]
    df["ret_oc"] = (df["close"] - df["open"]) / df["open"]
    lv = np.log1p(df["volume"].clip(lower=0))
    df["volume_z20"] = (lv - lv.rolling(20, min_periods=20).mean()) / (lv.rolling(20, min_periods=20).std() + 1e-9)
    df["rsi_14"] = rsi_wilder(df["close"])
    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    df["macd_norm"] = (ema12 - ema26) / df["close"]
    df["macd_signal"] = df["macd_norm"].ewm(span=9, adjust=False).mean()
    sma20 = df["close"].rolling(20, min_periods=20).mean()
    std20 = df["close"].rolling(20, min_periods=20).std()
    df["bb_position"] = (df["close"] - sma20) / (2 * std20 + 1e-9)
    df["drawdown_252"] = df["close"] / df["close"].rolling(252, min_periods=252).max() - 1.0

    if not ctx.empty:
        df = df.join(ctx, how="left")
        df["wti"] = df["wti"].ffill(limit=3)
        df["spx"] = df["spx"].ffill(limit=3)
        df["vix"] = df["vix"].ffill(limit=3)
        # Le WTI a coté négatif en avril 2020 : le log donne NaN, comme avant.
        # On tait seulement l'avertissement numpy pour garder des logs propres.
        with np.errstate(divide="ignore", invalid="ignore"):
            df["wti_ret_1"] = np.log(df["wti"]).diff()
            df["wti_ret_5"] = np.log(df["wti"]).diff(5)
            df["spx_ret_1"] = np.log(df["spx"]).diff()
            df["vix_log"] = np.log(df["vix"].clip(lower=1))
    else:
        for col in ("wti_ret_1", "wti_ret_5", "spx_ret_1", "vix_log"):
            df[col] = np.nan

    # GARCH ajusté sur l'entraînement seulement, puis recycle sur toute la serie.
    if garch is None:
        masque_train = (df.index >= borne_debut_train) & (df.index <= borne_fin_train)
        r_train = df.loc[masque_train, "ret_1"].dropna().to_numpy()
        omega, alpha, beta = ajuster_garch11(r_train)
        params_garch = {
            "omega": omega, "alpha": alpha, "beta": beta,
            "variance_inconditionnelle": omega / (1 - alpha - beta) if alpha + beta < 1 else None,
        }
    else:
        omega, alpha, beta = garch["omega"], garch["alpha"], garch["beta"]
        params_garch = garch
    variance = variance_garch11(df["ret_1"].fillna(0.0).to_numpy(), omega, alpha, beta)
    df["garch_vol"] = np.sqrt(variance)
    return df, params_garch


def construire_variables(xom: pd.DataFrame, ctx: pd.DataFrame,
                         borne_debut_train: str = BORNES["entrainement"][0],
                         borne_fin_train: str = BORNES["entrainement"][1]) -> tuple[pd.DataFrame, dict]:
    """Crée les entrées causales et la cible à 20 séances.

    La cible de la ligne t est le vecteur des rendements logarithmiques
    log(P[t+h]/P[t]) pour h = 1..20. Rien de ce qui est calculé ici ne
    regarde après t, sauf cette cible qui est retirée des entrées.
    """
    df, params = _indicateurs(xom, ctx, borne_debut_train, borne_fin_train)
    for h in range(1, HORIZON + 1):
        df[f"cible_{h}"] = df["log_close"].shift(-h) - df["log_close"]
    colonnes_cibles = [f"cible_{h}" for h in range(1, HORIZON + 1)]
    df = df.dropna(subset=VARIABLES + colonnes_cibles).copy()
    infos = {
        "garch": params,
        "premiere_ligne": str(df.index.min().date()),
        "derniere_ligne": str(df.index.max().date()),
        "lignes_utilisables": int(len(df)),
    }
    return df, infos


def construire_variables_inference(xom: pd.DataFrame, ctx: pd.DataFrame,
                                   infos: dict) -> pd.DataFrame:
    """Mêmes variables, sans suppression des dernières lignes.

    En inférence on n'a pas de cible future : les 20 dernières séances sont
    conservées pour former la fenêtre de prédiction.
    """
    df, _ = _indicateurs(xom, ctx, BORNES["entrainement"][0],
                         BORNES["entrainement"][1], garch=infos["garch"])
    return df.dropna(subset=VARIABLES).copy()


def indices_periode(df: pd.DataFrame, debut: str, fin: str | None) -> np.ndarray:
    fin_effective = fin or "2100-01-01"
    return np.flatnonzero((df.index >= debut) & (df.index <= fin_effective))


# ---------------------------------------------------------------------------
# 4. Fenêtres
# ---------------------------------------------------------------------------

def normaliser(X: dict[str, np.ndarray], bornes: tuple[str, str], df: pd.DataFrame,
               seuil: float = 8.0) -> tuple[dict[str, np.ndarray], RobustScaler, dict]:
    """RobustScaler ajusté sur l'entraînement, puis application aux autres périodes."""
    idx_train = indices_periode(df, *bornes)
    scaler = RobustScaler(quantile_range=(25.0, 75.0), with_centering=True, with_scaling=True)
    scaler.fit(X["entrainement"][idx_train])
    sortie = {}
    bornes_orig = []
    for cle, tableau in X.items():
        z = scaler.transform(tableau).astype("float32")
        bornes_orig.append(np.abs(z).max())
        sortie[cle] = np.clip(z, -seuil, seuil)
    info = {
        "methode": "RobustScaler (mediane / IQR), ajuste sur l'entrainement",
        "echelle": scaler.scale_.tolist(),
        "centre": scaler.center_.tolist(),
        "ecart_max_avant_ecretage": float(max(bornes_orig)),
        "seuil_ecretage": seuil,
    }
    return sortie, scaler, info


def fabriquer_fenetres(X: np.ndarray, Y: np.ndarray, dates: np.ndarray,
                       indices: np.ndarray, lookback: int = LOOKBACK) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Une fenêtre = X[i-lookback:i], cible = Y[i] (rendements t+1..t+20).

    La fenêtre peut remonter avant le debut de la période : ce sont des
    observations déjà publiques au moment de la decision.
    """
    fen, cibles, sorties = [], [], []
    for i in indices:
        if i - lookback < 0:
            continue
        fen.append(X[i - lookback:i])
        cibles.append(Y[i])
        sorties.append(dates[i])
    return (np.asarray(fen, dtype="float32"),
            np.asarray(cibles, dtype="float32"),
            np.asarray(sorties, dtype="datetime64[ns]"))


MODE_CIBLE = "normalisee_vol"
VOL_REFERENCE = "vol_20"


def preparer_lots(df: pd.DataFrame, dossier: str | None = None,
                  mode: str = MODE_CIBLE) -> dict:
    """Pipeline complet : scale, cible normalisée, fenêtres, sauvegarde.

    La cible est divisée par la volatilité observée à la date t, puis par une
    échelle propre à chaque horizon estimée sur l'entraînement. Le réseau apprend
    ainsi un nombre d'écarts-types, grandeur beaucoup plus stable entre une
    période calme et mars 2020 que le rendement brut.
    """
    X_brut = df[VARIABLES].to_numpy(dtype="float64")
    Y_brut = df[[f"cible_{h}" for h in range(1, HORIZON + 1)]].to_numpy(dtype="float64")
    sigma = np.maximum(df[VOL_REFERENCE].to_numpy(dtype="float64"), 1e-6)
    dates = df.index.to_numpy()

    positions = {nom: indices_periode(df, *b) for nom, b in BORNES.items()}
    idx_train = positions["entrainement"]

    if mode == "normalisee_vol":
        rapport = Y_brut / sigma[:, None]
        echelle_cible = rapport[idx_train].std(axis=0)
        echelle_cible[echelle_cible < 1e-8] = 1.0
        Y_modele = rapport / echelle_cible
    elif mode == "par_horizon":
        echelle_cible = Y_brut[idx_train].std(axis=0)
        echelle_cible[echelle_cible < 1e-8] = 1.0
        Y_modele = Y_brut / echelle_cible
        sigma = np.ones_like(sigma)
    else:
        raise ValueError("mode doit être 'normalisee_vol' ou 'par_horizon'")

    X_scale, scaler, info_scaler = normaliser(
        {"entrainement": X_brut, "validation": X_brut, "test": X_brut},
        BORNES["entrainement"], df,
    )
    lots = {}
    for nom, idx in positions.items():
        Xf, Yf, dates_f = fabriquer_fenetres(X_scale[nom], Y_modele, dates, idx)
        # Les premières lignes avant lookback ne donnent pas de fenêtre : la
        # volatilité doit être alignée sur les mêmes indices que les exemples.
        idx_valide = idx[idx >= LOOKBACK]
        if len(idx_valide) != len(Xf):
            raise RuntimeError(f"Alignement invalide pour {nom}: {len(idx_valide)} vs {len(Xf)}")
        lots[nom] = {"X": Xf, "y": Yf, "dates": dates_f,
                     "sigma": sigma[idx_valide].astype("float32")}

    resultat = {
        "lots": lots,
        "positions": positions,
        "scaler": scaler,
        "info_scaler": info_scaler,
        "echelle_cible": echelle_cible,
        "mode_cible": mode,
        "vol_reference": VOL_REFERENCE if mode == "normalisee_vol" else None,
        "variables": list(VARIABLES),
        "lookback": LOOKBACK,
        "horizon": HORIZON,
    }
    if dossier:
        os.makedirs(dossier, exist_ok=True)
        np.savez_compressed(
            os.path.join(dossier, "fenetres.npz"),
            **{f"X_{k}": v["X"] for k, v in lots.items()},
            **{f"y_{k}": v["y"] for k, v in lots.items()},
            **{f"dates_{k}": v["dates"] for k, v in lots.items()},
            **{f"sigma_{k}": v["sigma"] for k, v in lots.items()},
            echelle_cible=echelle_cible,
        )
        with open(os.path.join(dossier, "config_cible.json"), "w", encoding="utf-8") as f:
            json.dump({"mode": mode, "vol_reference": resultat["vol_reference"],
                       "echelle_cible": echelle_cible.tolist(),
                       "horizon": HORIZON, "lookback": LOOKBACK}, f, ensure_ascii=False, indent=2)
        with open(os.path.join(dossier, "split_manifest.csv"), "w", encoding="utf-8") as f:
            f.write("periode,debut,fin,lignes,fenetres\n")
            for nom, idx in positions.items():
                f.write(f"{nom},{df.index[idx].min().date()},{df.index[idx].max().date()},{len(idx)},{len(lots[nom]['X'])}\n")
    return resultat


def inverser_sortie(prediction: np.ndarray, sigma: np.ndarray | float,
                    echelle: np.ndarray, mode: str = MODE_CIBLE) -> np.ndarray:
    """Rendements mis à l'échelle -> rendements logarithmiques bruts."""
    p = np.asarray(prediction, dtype="float64")
    if mode == "normalisee_vol":
        return p * np.asarray(sigma, dtype="float64")[:, None] * echelle if np.ndim(sigma) else p * float(sigma) * echelle
    return p * echelle


# ---------------------------------------------------------------------------
# 5. Modèle
# ---------------------------------------------------------------------------

def construire_modele(lookback: int, n_variables: int, horizon: int,
                      variante: str = "empilee", taux_apprentissage: float = 1e-3,
                      dropout: float = 0.10, recurrent_dropout: float = 0.0,
                      l2: float = 0.0, unite: int = 64):
    from tensorflow import keras
    from tensorflow.keras import layers

    keras.utils.set_random_seed(GRAINE)
    regul = keras.regularizers.l2(l2) if l2 > 0 else None
    entree = keras.Input(shape=(lookback, n_variables), name="fenetre")
    if variante == "simple":
        x = layers.LSTM(unite, name="lstm_1", kernel_regularizer=regul,
                        recurrent_regularizer=regul, recurrent_dropout=recurrent_dropout)(entree)
        x = layers.Dropout(dropout, name="dropout_1")(x)
    elif variante == "empilee":
        x = layers.LSTM(unite, return_sequences=True, name="lstm_1",
                        kernel_regularizer=regul, recurrent_regularizer=regul,
                        recurrent_dropout=recurrent_dropout)(entree)
        x = layers.Dropout(dropout, name="dropout_1")(x)
        x = layers.LSTM(max(16, unite // 2), name="lstm_2", kernel_regularizer=regul,
                        recurrent_regularizer=regul)(x)
    else:
        raise ValueError("variante doit être 'simple' ou 'empilee'")
    x = layers.Dense(max(16, unite), activation="relu", name="dense_cache",
                     kernel_regularizer=regul)(x)
    x = layers.Dropout(dropout / 2, name="dropout_2")(x)
    sortie = layers.Dense(horizon, name="rendements_20")(x)

    modele = keras.Model(entree, sortie, name=f"lstm_xom_{variante}")
    modele.compile(
        optimizer=keras.optimizers.Adam(learning_rate=taux_apprentissage, clipnorm=1.0),
        loss=keras.losses.Huber(delta=1.0),
        metrics=[keras.metrics.MeanAbsoluteError(name="mae")],
    )
    return modele


def callbacks_entrainement(chemin_checkpoint: str, patience: int = 12):
    from tensorflow import keras
    return [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                      restore_best_weights=True, mode="min", verbose=0),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=6,
                                          min_lr=1e-5, verbose=0),
        keras.callbacks.ModelCheckpoint(chemin_checkpoint, monitor="val_loss",
                                        save_best_only=True, save_weights_only=True, verbose=0),
    ]


# ---------------------------------------------------------------------------
# 6. Évaluation
# ---------------------------------------------------------------------------

def inverser_cible(Y_echange: np.ndarray, echelle: np.ndarray) -> np.ndarray:
    return Y_echange * echelle


def trajectoires_prix(cours_depart: np.ndarray, rendements: np.ndarray) -> np.ndarray:
    """P_depart * exp(rendements cumulés par horizon), shape (n, horizon).

    La colonne h de `rendements` est déjà log(P[t+h]/P[t]) : un rendement
    cumulé depuis t, pas un incrément journalier. On ne fait donc pas de
    cumsum supplémentaire (correction du 2026-12-05 : l'ancienne version
    recumulait chaque horizon, ce qui gonflait artificiellement toutes les
    erreurs en dollars et les bandes de prévision).
    """
    return cours_depart[:, None] * np.exp(np.asarray(rendements, dtype="float64"))


def metriques_horizon(prix_reels: np.ndarray, prix_predits: np.ndarray,
                      cours_depart: np.ndarray | None = None) -> dict:
    erreur = prix_predits - prix_reels
    mae = np.mean(np.abs(erreur), axis=0)
    rmse = np.sqrt(np.mean(erreur**2, axis=0))
    mape = np.mean(np.abs(erreur) / np.maximum(prix_reels, 1e-9), axis=0) * 100
    # Direction sur 20 séances, comparée au cours observé au départ de la fenêtre.
    reference = prix_reels[:, 0] if cours_depart is None else cours_depart
    sens_reel = prix_reels[:, -1] > reference
    sens_pred = prix_predits[:, -1] > reference
    return {
        "mae_par_horizon": mae.tolist(),
        "rmse_par_horizon": rmse.tolist(),
        "mape_par_horizon": mape.tolist(),
        "mae_moyen": float(mae.mean()),
        "rmse_moyen": float(np.sqrt((erreur**2).mean())),
        "mape_moyen": float(mape.mean()),
        "direction_20j": float(np.mean(sens_reel == sens_pred)),
        "biais_moyen": float(erreur.mean()),
    }


def construire_bases(X_plat_test: np.ndarray, X_plat_train: np.ndarray,
                     Y_train_modele: np.ndarray, Y_train_brut: np.ndarray,
                     sigma_test: np.ndarray, echelle: np.ndarray,
                     mode: str = MODE_CIBLE) -> dict:
    """Les trois références, exprimées en rendements logarithmiques bruts."""
    n = len(X_plat_test)
    moyenne = np.repeat(Y_train_brut.mean(axis=0)[None, :], n, axis=0)
    ridge_modele = Ridge(alpha=50.0).fit(X_plat_train, Y_train_modele).predict(X_plat_test)
    return {
        "persistence": np.zeros((n, HORIZON), dtype="float64"),
        "moyenne_entrainement": moyenne,
        "ridge": inverser_sortie(ridge_modele, sigma_test, echelle, mode),
    }


def comparer_bases(Y_reel_brut: np.ndarray, predictions_brutes: dict,
                   cours_depart: np.ndarray) -> dict:
    """Évalue des prévisions déjà converties en rendements bruts."""
    prix_reels = trajectoires_prix(cours_depart, Y_reel_brut)
    return {
        nom: metriques_horizon(prix_reels, trajectoires_prix(cours_depart, yp), cours_depart)
        for nom, yp in predictions_brutes.items()
    }


def diebold_mariano(e1: np.ndarray, e2: np.ndarray, horizon: int = HORIZON) -> dict:
    """Test de Diebold-Mariano sur la différence de perte quadratique.

    Variance HAC avec troncature horizon-1, comme recommandé pour des
    prévisions multi-pas dont les erreurs se chevauchent.
    """
    d = e1**2 - e2**2
    n = len(d)
    dbarre = d.mean()
    gamma0 = np.var(d, ddof=1)
    maxlags = max(1, horizon - 1)
    variance = gamma0
    for k in range(1, maxlags + 1):
        poids = 1 - k / (maxlags + 1)
        covariance = np.cov(d[:-k], d[k:])[0, 1]
        variance += 2 * poids * covariance
    variance = max(variance, 1e-12)
    statistique = dbarre / np.sqrt(variance / n)
    from scipy.stats import norm
    return {"statistique": float(statistique), "p_value": float(2 * norm.sf(abs(statistique))),
            "perte_moyenne_1": float((e1**2).mean()), "perte_moyenne_2": float((e2**2).mean())}


# ---------------------------------------------------------------------------
# 7. Prédiction et sauvegarde
# ---------------------------------------------------------------------------

def dernier_fenetre(df: pd.DataFrame, scaler: RobustScaler) -> np.ndarray:
    """La dernière fenêtre de 60 séances, mise à l'échelle comme à l'entraînement."""
    brut = df[VARIABLES].to_numpy(dtype="float64")
    if len(brut) < LOOKBACK:
        raise ValueError("Historique insuffisant pour constituer une fenetre.")
    x = scaler.transform(brut[-LOOKBACK:]).astype("float32")
    return np.clip(x, -8.0, 8.0)[None, :, :]


def quantiles_residus(Y_reel: np.ndarray, Y_pred: np.ndarray, regime: np.ndarray | None = None) -> dict:
    """Quantiles de l'erreur cumulée dans l'unité de la cible du modèle.

    Avec la cible normalisée par la volatilité, ces quantiles restent dans une
    unité stable d'un régime à l'autre. La fonction `prevoir` les remet en
    rendements avec la volatilité du jour de prédiction.
    """
    # Y_reel et Y_pred sont déjà des rendements cumulés par horizon
    # (colonne h = log(P[t+h]/P[t]) dans l'unité passée) : l'erreur de
    # l'horizon h est la différence directe, sans nouveau cumul.
    erreurs = np.asarray(Y_reel, dtype="float64") - np.asarray(Y_pred, dtype="float64")
    if regime is not None and np.sum(regime) >= 120:
        erreurs = erreurs[regime]
    return {
        "p05": np.quantile(erreurs, 0.05, axis=0),
        "p50": np.quantile(erreurs, 0.50, axis=0),
        "p95": np.quantile(erreurs, 0.95, axis=0),
        "nb_origines": int(len(erreurs)),
    }


def prevoir(df: pd.DataFrame, dossier_modele: str, echelle: np.ndarray,
            utiliser_residus: bool = True, modele=None, scaler=None,
            mode_cible: str = MODE_CIBLE, vol_reference: str = VOL_REFERENCE) -> pd.DataFrame:
    """Sort la trajectoire sur 20 séances.

    Le modèle peut être passé en mémoire (entraînement final) ou rechargé
    depuis le dossier sauvegardé (intégration).
    """
    import joblib

    if scaler is None:
        scaler = joblib.load(os.path.join(dossier_modele, "scaler.joblib"))
    if modele is None:
        # TensorFlow n'est importé que si aucun modèle en mémoire n'est fourni
        # (chemin PyTorch de l'application Streamlit : pas besoin de TensorFlow).
        from tensorflow import keras

        chemin_keras = os.path.join(dossier_modele, "lstm_xom.keras")
        if not os.path.exists(chemin_keras):
            chemin_keras = os.path.join(dossier_modele, "modele.keras")
        modele = keras.models.load_model(chemin_keras, compile=False)

    fenetre = dernier_fenetre(df, scaler)
    sigma = float(df[vol_reference].iloc[-1]) if mode_cible == "normalisee_vol" else 1.0
    rendements = inverser_sortie(modele.predict(fenetre, verbose=0)[0], sigma,
                                 echelle, mode_cible)

    date_depart = df.index[-1]
    dates = pd.bdate_range(start=date_depart + pd.Timedelta(days=1), periods=HORIZON)
    cours = float(df["close"].iloc[-1])
    # `rendements[h]` est déjà le rendement log cumulé de t à t+h+1 :
    # le prix à cet horizon est P0 * exp(rendements[h]), sans cumsum.
    cumule = np.asarray(rendements, dtype="float64")
    mediane = cours * np.exp(cumule)

    avec_bandes = False
    if utiliser_residus:
        chemin_residus = os.path.join(os.path.dirname(dossier_modele), "residus_predictions.npz")
        if os.path.exists(chemin_residus):
            r = np.load(chemin_residus)
            if mode_cible == "normalisee_vol":
                # Erreurs stockées divisées par la volatilité de leur origine.
                # On les remet à l'échelle avec la volatilité du jour.
                q05 = r["p05"] * sigma
                q50 = r["p50"] * sigma
                q95 = r["p95"] * sigma
            else:
                q05, q50, q95 = r["p05"] * echelle, r["p50"] * echelle, r["p95"] * echelle
            bas = cours * np.exp(cumule + q05)
            haut = cours * np.exp(cumule + q95)
            mediane = cours * np.exp(cumule + q50)
            avec_bandes = True

    if not avec_bandes:
        ecart = cours * 0.015 * np.sqrt(np.arange(1, HORIZON + 1))
        bas, haut = mediane - 1.645 * ecart, mediane + 1.645 * ecart

    return pd.DataFrame({
        "date": dates,
        "jour": np.arange(1, HORIZON + 1),
        "prediction": mediane,
        "borne_basse_90": bas,
        "borne_haute_90": haut,
        "rendement_cumule": np.cumsum(rendements),
    })


def sauvegarder_modele(modele, dossier: str, scaler: RobustScaler, config: dict,
                       metriques: dict, provenance: dict) -> dict:
    """Format natif Keras, poids seuls, ONNX, scaler et metadata vérifiés."""
    import joblib
    os.makedirs(dossier, exist_ok=True)
    modele.save(os.path.join(dossier, "lstm_xom.keras"))
    modele.save_weights(os.path.join(dossier, "model.weights.h5"))
    joblib.dump(scaler, os.path.join(dossier, "scaler.joblib"))
    with open(os.path.join(dossier, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    avec_onnx = False
    try:
        import tensorflow as tf
        import tf2onnx
        signature = [tf.TensorSpec([None, config["lookback"], len(config["variables"])], tf.float32, name="fenetre")]
        cible_onnx = os.path.join(dossier, "lstm_xom.onnx")
        tf2onnx.convert.from_keras(modele, input_signature=signature, opset=17, output_path=cible_onnx)

        import onnxruntime as ort
        session = ort.InferenceSession(cible_onnx, providers=["CPUExecutionProvider"])
        faux = np.random.default_rng(0).normal(size=(3, config["lookback"], len(config["variables"]))).astype("float32")
        sortie_keras = modele.predict(faux, verbose=0)
        sortie_onnx = session.run(None, {"fenetre": faux})[0]
        ecart = float(np.max(np.abs(sortie_keras - sortie_onnx)))
        avec_onnx = True
        print(f"ONNX écrit, écart maximum Keras/ONNX : {ecart:.2e}")
    except Exception as exc:
        ecart = None
        print(f"Export ONNX ignoré : {type(exc).__name__} : {exc}")

    with open(os.path.join(dossier, "model_summary.txt"), "w", encoding="utf-8") as f:
        modele.summary(print_fn=lambda ligne: f.write(ligne + "\n"))

    exemple = """# Modèle LSTM XOM, 20 séances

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
"""
    with open(os.path.join(dossier, "README.md"), "w", encoding="utf-8") as f:
        f.write(exemple)

    metadata = {
        "nom": "lstm_xom_20j",
        "tache": "regression multi-sorties : 20 rendements logarithmiques quotidiens",
        "entree": {"forme": [None, config["lookback"], len(config["variables"])],
                   "ordre_des_variables": config["variables"], "dtype": "float32"},
        "sortie": {"forme": [None, config["horizon"]], "unite": "rendements log, divisés par echelle_cible"},
        "preprocessing": config["preprocessing"],
        "architecture": config["architecture"],
        "hyperparametres": config["hyperparametres"],
        "metriques_test": metriques,
        "export_onnx": {"present": avec_onnx, "ecart_max_keras_onnx": ecart},
        "provenance_donnees": provenance.get("xom", {}),
        "versions": {
            "python": sys.version.split()[0],
            "tensorflow": __import__("tensorflow").__version__,
            "keras": __import__("tensorflow").keras.__version__,
            "numpy": np.__version__, "pandas": pd.__version__,
            "plateforme": platform.platform(),
        },
        "horodatage": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    fichiers = []
    for nom in sorted(os.listdir(dossier)):
        chemin = os.path.join(dossier, nom)
        if os.path.isfile(chemin):
            fichiers.append({"fichier": nom, "octets": os.path.getsize(chemin), "sha256": sha256(chemin)})
    metadata["fichiers"] = fichiers
    with open(os.path.join(dossier, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    return metadata
