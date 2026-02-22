from __future__ import annotations

import logging
import pickle
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

MODEL_PATH = Path("models/xgb_predictor.pkl")
PREDICTION_HORIZON_BARS = 1   # predict 1 bar ahead (e.g. 5-min bar)
UP_THRESHOLD_PCT = 0.003       # 0.3% up move = positive class


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain  = delta.clip(lower=0)
    loss  = (-delta).clip(lower=0)
    avg_g = gain.ewm(com=period - 1, adjust=False).mean()
    avg_l = loss.ewm(com=period - 1, adjust=False).mean()
    rs    = avg_g / avg_l.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _mfi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    tp = (df["high"] + df["low"] + df["close"]) / 3
    rmf = tp * df["volume"]
    pos = rmf.where(tp > tp.shift(1), 0)
    neg = rmf.where(tp < tp.shift(1), 0)
    mfr = pos.rolling(period).sum() / neg.rolling(period).sum().replace(0, np.nan)
    return 100 - (100 / (1 + mfr))


def build_features(df: pd.DataFrame, vix: float = 15.0) -> pd.DataFrame:
    """
    Build ML feature matrix from 5-min OHLCV + VWAP DataFrame.
    """
    df = df.copy().sort_values("ts") if "ts" in df.columns else df.copy()
    close  = df["close"]
    high   = df["high"]
    low    = df["low"]
    volume = df["volume"]
    vwap   = df["vwap"] if "vwap" in df.columns else close

    eps = 1e-8
    feats = pd.DataFrame(index=df.index)

    # Returns
    for lag in [1, 3, 5, 10, 15]:
        feats[f"ret_{lag}"] = close.pct_change(lag)

    # Volatility
    feats["vol_5"]  = close.pct_change().rolling(5).std()
    feats["vol_15"] = close.pct_change().rolling(15).std()

    # RSI / MFI
    feats["rsi_9"]   = _rsi(close, 9)
    feats["rsi_14"]  = _rsi(close, 14)
    feats["mfi_14"]  = _mfi(df, 14)

    # VWAP
    feats["vwap_dev"]   = (close - vwap) / (vwap + eps)
    feats["vwap_slope"] = vwap.pct_change(3)

    # Volume
    feats["vol_ratio_5"]  = volume / (volume.rolling(5).mean()  + eps)
    feats["vol_ratio_20"] = volume / (volume.rolling(20).mean() + eps)
    feats["vol_spike"]    = (feats["vol_ratio_5"] > 2.0).astype(int)

    # High-low range
    feats["range_pct"]  = (high - low) / (close + eps)
    feats["close_pos"]  = (close - low) / (high - low + eps)   # close position in range

    # ATR
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low  - close.shift()).abs(),
    ], axis=1).max(axis=1)
    feats["atr_14"] = tr.rolling(14).mean() / (close + eps)

    # Time features
    if "ts" in df.columns:
        ts = pd.to_datetime(df["ts"])
        feats["hour"]          = ts.dt.hour
        feats["minute"]        = ts.dt.minute
        feats["time_of_day"]   = ts.dt.hour + ts.dt.minute / 60
        feats["is_morning"]    = ((ts.dt.hour == 9) & (ts.dt.minute < 45)).astype(int)
        feats["is_lunch"]      = ((ts.dt.hour >= 12) & (ts.dt.hour < 13)).astype(int)
        feats["is_close"]      = ((ts.dt.hour >= 15) & (ts.dt.minute >= 0)).astype(int)
        feats["day_of_week"]   = ts.dt.dayofweek
        feats["is_expiry_day"] = (ts.dt.dayofweek == 3).astype(int)  # Thursday = Nifty expiry

    # Macro
    feats["india_vix"] = vix

    feats = feats.replace([np.inf, -np.inf], np.nan).fillna(0)
    return feats


def build_labels(df: pd.DataFrame, horizon: int = PREDICTION_HORIZON_BARS) -> pd.Series:
    """Target: 1 if forward return > UP_THRESHOLD_PCT, else 0."""
    fwd_ret = df["close"].pct_change(horizon).shift(-horizon)
    return (fwd_ret > UP_THRESHOLD_PCT).astype(int)


class PricePredictor:
    def __init__(self):
        self._model = None
        self._feature_cols: list[str] = []
        self._load_model()

    def _load_model(self):
        if MODEL_PATH.exists():
            with open(MODEL_PATH, "rb") as f:
                saved = pickle.load(f)
                self._model        = saved["model"]
                self._feature_cols = saved["feature_cols"]
            log.info("Loaded XGBoost predictor from %s", MODEL_PATH)

    def train(self, df_5m: pd.DataFrame, vix: float = 15.0) -> dict:
        """
        Train XGBoost on historical 5-min data.
        Returns basic OOS metrics.
        """
        try:
            from xgboost import XGBClassifier
            from sklearn.model_selection import TimeSeriesSplit
            from sklearn.metrics import roc_auc_score
        except ImportError:
            log.warning("xgboost/sklearn not installed. pip install xgboost scikit-learn")
            return {}

        X = build_features(df_5m, vix=vix)
        y = build_labels(df_5m)

        # Align and drop NaNs
        valid = y.notna() & X.notna().all(axis=1)
        X, y  = X[valid], y[valid]
        self._feature_cols = X.columns.tolist()

        # Time-series cross-validation
        tscv = TimeSeriesSplit(n_splits=5)
        aucs = []
        for train_idx, test_idx in tscv.split(X):
            mdl = XGBClassifier(
                n_estimators=300,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                use_label_encoder=False,
                eval_metric="logloss",
                random_state=42,
            )
            mdl.fit(X.iloc[train_idx], y.iloc[train_idx], verbose=False)
            prob = mdl.predict_proba(X.iloc[test_idx])[:, 1]
            aucs.append(roc_auc_score(y.iloc[test_idx], prob))

        # Final model on all data
        self._model = XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            use_label_encoder=False, eval_metric="logloss", random_state=42,
        )
        self._model.fit(X, y, verbose=False)

        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(MODEL_PATH, "wb") as f:
            pickle.dump({"model": self._model, "feature_cols": self._feature_cols}, f)

        metrics = {"mean_auc": round(float(np.mean(aucs)), 4), "n_samples": len(X)}
        log.info("XGBoost trained: %s", metrics)
        return metrics

    def predict(self, df_5m: pd.DataFrame, vix: float = 15.0) -> dict:
        """
        Returns probability of up-move in next bar and a directional score.
        """
        if self._model is None:
            return {"score": 0.0, "prob_up": 0.5, "description": "Model not trained"}

        X = build_features(df_5m, vix=vix)
        # Use only last row
        last_row = X.iloc[[-1]][self._feature_cols]
        last_row = last_row.fillna(0)

        prob_up = float(self._model.predict_proba(last_row)[0, 1])
        # Convert probability to [-1, 1] score: 0.5 prob → 0.0, 0.7 → 0.4, 0.3 → -0.4
        score = float(np.clip((prob_up - 0.5) * 2, -1.0, 1.0))

        confidence = abs(prob_up - 0.5) * 2   # 0 = no edge, 1 = maximum conviction

        return {
            "score":       round(score, 3),
            "prob_up":     round(prob_up, 4),
            "confidence":  round(confidence, 3),
            "description": (
                f"XGBoost: P(up)={prob_up:.1%}, "
                f"score={score:+.3f}, "
                f"confidence={confidence:.1%}"
            ),
        }
