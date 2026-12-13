
import math
from typing import Dict, List
import numpy as np
import requests
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from hmmlearn.hmm import GaussianHMM

app = FastAPI(title="SMART TRADER AI Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def fetch_btc_returns(limit: int = 120) -> List[float]:
    url = "https://api.binance.com/api/v3/klines"
    params = {"symbol": "BTCUSDT", "interval": "15m", "limit": limit}
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    klines = resp.json()

    closes = [float(candle[4]) for candle in klines if len(candle) > 4]
    if len(closes) < 25:
        raise ValueError("Pas assez de donnees historiques.")

    returns = [
        math.log(closes[i] / closes[i - 1])
        for i in range(1, len(closes))
        if closes[i - 1] > 0
    ]
    return returns


def analyze_hmm(returns: List[float]) -> Dict:
    obs = np.array(returns, dtype=np.float64).reshape(-1, 1)

    model = GaussianHMM(
        n_components=3,
        covariance_type="diag",
        n_iter=100,
        random_state=42,
    )
    model.fit(obs)

    post_probs = model.predict_proba(obs)[-1]
    means = model.means_.flatten()

    sorted_indices = list(np.argsort(means))
    bear_idx = sorted_indices[0]
    stable_idx = sorted_indices[1]
    bull_idx = sorted_indices[2]

    prob_down = float(post_probs[bear_idx])
    prob_stable = float(post_probs[stable_idx])
    prob_up = float(post_probs[bull_idx])

    current_state = int(model.predict(obs)[-1])
    if current_state == bull_idx:
        signal = "HAUSSE"
        confidence = round(prob_up * 100, 1)
    elif current_state == bear_idx:
        signal = "BAISSE"
        confidence = round(prob_down * 100, 1)
    else:
        signal = "STABILITE"
        confidence = round(prob_stable * 100, 1)

    return {
        "pair": "BTCUSDT",
        "timeframe": "15m",
        "signal": signal,
        "confidence": confidence,
        "probabilities": {
            "up": round(prob_up * 100, 1),
            "stable": round(prob_stable * 100, 1),
            "down": round(prob_down * 100, 1),
        },
        "summary": f"Regime HMM : {signal} (confiance {confidence}%).",
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/signal/btcusdt")
def get_btc_signal():
    try:
        returns = fetch_btc_returns(limit=120)
        return analyze_hmm(returns)
    except Exception as exc:
        return {
            "pair": "BTCUSDT",
            "timeframe": "15m",
            "signal": "STABILITE",
            "confidence": 33.3,
            "probabilities": {"up": 33.3, "stable": 33.4, "down": 33.3},
            "summary": f"Repli neutre : {str(exc)}",
        }
