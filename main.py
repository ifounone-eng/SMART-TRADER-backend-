
import math
from typing import Dict, List, Tuple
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

HEADERS = {"User-Agent": "Mozilla/5.0 SmartTraderAI/1.0"}


def fetch_from_coinbase(limit: int = 120) -> List[float]:
    url = "https://api.exchange.coinbase.com/products/BTC-USD/candles"
    params = {"granularity": 900}
    resp = requests.get(url, params=params, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    candles = resp.json()
    if not isinstance(candles, list):
        raise ValueError("Format Coinbase inattendu")
    # Coinbase renvoie [time, low, high, open, close, volume] du plus récent au plus ancien
    ordered = sorted(candles, key=lambda c: c[0])[-limit:]
    return [float(c[4]) for c in ordered if len(c) > 4 and float(c[4]) > 0]


def fetch_from_kraken(limit: int = 120) -> List[float]:
    url = "https://api.kraken.com/0/public/OHLC"
    params = {"pair": "XBTUSD", "interval": 15}
    resp = requests.get(url, params=params, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("error"):
        raise ValueError(", ".join(payload["error"]))
    result = payload.get("result", {})
    series_key = next((k for k in result.keys() if k != "last"), None)
    if not series_key:
        raise ValueError("Serie Kraken introuvable")
    ordered = result[series_key][-limit:]
    # Kraken OHLC : [time, open, high, low, close, vwap, volume, count]
    return [float(c[4]) for c in ordered if len(c) > 4 and float(c[4]) > 0]


def fetch_from_coincap(limit: int = 120) -> List[float]:
    url = "https://api.coincap.io/v2/assets/bitcoin/history"
    params = {"interval": "m15"}
    resp = requests.get(url, params=params, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    points = resp.json().get("data", [])[-limit:]
    return [float(p["priceUsd"]) for p in points if float(p.get("priceUsd", 0)) > 0]


def fetch_btc_returns(limit: int = 120) -> Tuple[List[float], str]:
    sources = [
        ("Coinbase", lambda: fetch_from_coinbase(limit=limit)),
        ("Kraken", lambda: fetch_from_kraken(limit=limit)),
        ("CoinCap", lambda: fetch_from_coincap(limit=limit)),
    ]
    errors = []

    for source_name, loader in sources:
        try:
            closes = loader()
            if len(closes) >= 25:
                returns = [
                    math.log(closes[i] / closes[i - 1])
                    for i in range(1, len(closes))
                    if closes[i - 1] > 0
                ]
                if len(returns) >= 20:
                    return returns, source_name
        except Exception as exc:
            errors.append(f"{source_name}: {exc}")

    raise ValueError(" | ".join(errors) if errors else "Pas assez de donnees historiques.")


def analyze_hmm(returns: List[float], source_name: str) -> Dict:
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
        "summary": f"Regime HMM ({source_name}) : {signal} (confiance {confidence}%).",
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/signal/btcusdt")
def get_btc_signal():
    try:
        returns, source_name = fetch_btc_returns(limit=120)
        return analyze_hmm(returns, source_name)
    except Exception as exc:
        return {
            "pair": "BTCUSDT",
            "timeframe": "15m",
            "signal": "STABILITE",
            "confidence": 33.3,
            "probabilities": {"up": 33.3, "stable": 33.4, "down": 33.3},
            "summary": f"Repli neutre : {str(exc)}",
        }
