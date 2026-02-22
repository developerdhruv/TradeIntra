from __future__ import annotations

import logging
import os
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

MODEL_PATH = Path("models/regime_hmm.pkl")

REGIME_NAMES = {
    0: "TRENDING_UP",
    1: "TRENDING_DOWN",
    2: "RANGING",
    3: "VOLATILE",
}

REGIME_SCORE = {
    "TRENDING_UP":   0.8,
    "TRENDING_DOWN": -0.8,
    "RANGING":        0.0,
    "VOLATILE":       0.0,
}


def _build_features(df: pd.DataFrame) -> np.ndarray:
    """
    Engineering 8 features from OHLCV + VWAP data.
    All features are standardised to zero-mean.
    """
    df = df.copy().sort_values("ts") if "ts" in df.columns else df.copy()
    close  = df["close"].values.astype(float)
    volume = df["volume"].values.astype(float)
    high   = df["high"].values.astype(float)
    low    = df["low"].values.astype(float)
    vwap   = df.get("vwap", pd.Series(close)).values.astype(float)

    n = len(close)
    eps = 1e-8

    # Log returns
    ret_1  = np.diff(np.log(close + eps), prepend=np.log(close[0] + eps))
    ret_5  = np.array([
        np.log((close[i] + eps) / (close[max(0, i - 5)] + eps))
        for i in range(n)
    ])
    ret_15 = np.array([
        np.log((close[i] + eps) / (close[max(0, i - 15)] + eps))
        for i in range(n)
    ])

    # Realised volatility (rolling 10-bar std of returns)
    rv = pd.Series(ret_1).rolling(10, min_periods=1).std().values

    # ATR ratio (normalised range)
    tr = np.maximum(high - low,
         np.maximum(np.abs(high - np.roll(close, 1)),
                    np.abs(low  - np.roll(close, 1))))
    atr_ratio = tr / np.maximum(close, eps)

    # Volume ratio (vs 20-bar average)
    vol_avg   = pd.Series(volume).rolling(20, min_periods=1).mean().values
    vol_ratio = volume / np.maximum(vol_avg, 1)

    # VWAP deviation
    vwap_dev = (close - vwap) / np.maximum(vwap, eps)

    features = np.column_stack([
        ret_1, ret_5, ret_15, rv, atr_ratio, vol_ratio, vwap_dev,
    ])

    # Replace NaN/inf with 0
    features = np.where(np.isfinite(features), features, 0)
    return features


class RegimeDetector:
    def __init__(self, n_states: int = 4):
        self.n_states = n_states
        self._model = None
        self._label_map: dict[int, str] = {}
        self._load_model()

    def _load_model(self):
        if MODEL_PATH.exists():
            with open(MODEL_PATH, "rb") as f:
                saved = pickle.load(f)
                self._model    = saved.get("model")
                self._label_map = saved.get("label_map", {})
                log.info("Loaded HMM regime model from %s", MODEL_PATH)

    def train(self, df_5m: pd.DataFrame) -> None:
        """
        Train (or retrain) the HMM on 5-min OHLCV data.
        Typically called once per day with last 30 days of data.
        """
        try:
            from hmmlearn import hmm
        except ImportError:
            log.warning("hmmlearn not installed — regime detection disabled. pip install hmmlearn")
            return

        if df_5m is None or len(df_5m) < 100:
            log.warning("Insufficient data for HMM training (%d rows)", len(df_5m) if df_5m is not None else 0)
            return

        X = _build_features(df_5m)
        model = hmm.GaussianHMM(
            n_components=self.n_states,
            covariance_type="full",
            n_iter=200,
            random_state=42,
        )
        model.fit(X)
        self._model = model

        # Label states by mean return
        means = model.means_[:, 0]   # first feature = ret_1
        sorted_states = np.argsort(means)  # ascending return
        self._label_map = {
            int(sorted_states[0]):  "TRENDING_DOWN",
            int(sorted_states[1]):  "RANGING",
            int(sorted_states[2]):  "RANGING",     # middle two → ranging
            int(sorted_states[3]):  "TRENDING_UP",
        }
        # Override if volatility feature shows high vol → VOLATILE state
        # (state with highest ATR ratio)
        atr_means = model.means_[:, 4]  # atr_ratio feature
        volatile_state = int(np.argmax(atr_means))
        self._label_map[volatile_state] = "VOLATILE"

        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(MODEL_PATH, "wb") as f:
            pickle.dump({"model": model, "label_map": self._label_map}, f)
        log.info("HMM retrained and saved.")

    def predict(self, df_5m: pd.DataFrame) -> dict:
        """Predict current regime from the last N bars."""
        if self._model is None:
            return {
                "regime":  "UNKNOWN",
                "score":    0.0,
                "confidence": 0.0,
                "description": "Model not trained yet",
            }

        X = _build_features(df_5m)
        try:
            states = self._model.predict(X)
            # Get posterior probability for current state
            log_prob, posteriors = self._model.score_samples(X)
            current_state     = int(states[-1])
            current_posterior = float(posteriors[-1, current_state])
            regime = self._label_map.get(current_state, "RANGING")

            # Transition trend: check last 5 states
            recent_trend = states[-5:] if len(states) >= 5 else states
            trending_up_frac   = float(np.mean([self._label_map.get(s) == "TRENDING_UP"   for s in recent_trend]))
            trending_down_frac = float(np.mean([self._label_map.get(s) == "TRENDING_DOWN" for s in recent_trend]))

            return {
                "regime":       regime,
                "state_id":     current_state,
                "score":        REGIME_SCORE[regime],
                "confidence":   round(current_posterior, 3),
                "trend_up_frac":   round(trending_up_frac, 2),
                "trend_down_frac": round(trending_down_frac, 2),
                "description":  (
                    f"Regime: {regime} (confidence {current_posterior:.1%}), "
                    f"recent: {trending_up_frac:.0%} up / {trending_down_frac:.0%} down"
                ),
            }
        except Exception as e:
            log.warning("HMM prediction failed: %s", e)
            return {"regime": "RANGING", "score": 0.0, "confidence": 0.0, "description": str(e)}
