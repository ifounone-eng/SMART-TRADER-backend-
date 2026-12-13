
import json
import math
import os
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from hmmlearn.hmm import GaussianHMM
from pydantic import BaseModel

STATE_FILE = os.getenv("STATE_FILE", "portfolio_state.json")
INITIAL_CASH = 1000.0
WORKER_INTERVAL_SEC = int(os.getenv("WORKER_INTERVAL_SEC", "45"))
STATE_LOCK = threading.Lock()

app = FastAPI(title="SMART TRADER AI Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

HEADERS = {"User-Agent": "Mozilla/5.0 SmartTraderAI/1.0"}


class AmountPayload(BaseModel):
    amount: float


class PricePayload(BaseModel):
    price: float


class AutoTradePayload(BaseModel):
    enabled: bool


def default_state() -> Dict[str, Any]:
    return {
        "cash": INITIAL_CASH,
        "btc_amount": 0.0,
        "avg_buy_price": 0.0,
        "realized_pnl": 0.0,
        "validated_amount": 100.0,
        "auto_trade": False,
        "last_auto_signal": None,
        "last_spot_price": None,
        "last_worker_run": None,
        "history": [],
        "last_confirmation": "État initial chargé depuis le serveur Render.",
    }


def load_state_unlocked() -> Dict[str, Any]:
    if not os.path.exists(STATE_FILE):
        state = default_state()
        save_state_unlocked(state)
        return state
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        base = default_state()
        base.update(data)
        return base
    except Exception:
        state = default_state()
        save_state_unlocked(state)
        return state


def save_state_unlocked(state: Dict[str, Any]) -> None:
    tmp_file = f"{STATE_FILE}.tmp"
    with open(tmp_file, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    os.replace(tmp_file, STATE_FILE)


def current_time_str() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S UTC")


def fetch_from_coinbase_candles(limit: int = 120) -> List[float]:
    url = "https://api.exchange.coinbase.com/products/BTC-USD/candles"
    params = {"granularity": 900}
    resp = requests.get(url, params=params, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    candles = resp.json()
    if not isinstance(candles, list):
        raise ValueError("Format Coinbase inattendu")
    ordered = sorted(candles, key=lambda c: c[0])[-limit:]
    return [float(c[4]) for c in ordered if len(c) > 4 and float(c[4]) > 0]


def fetch_from_kraken_candles(limit: int = 120) -> List[float]:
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
    return [float(c[4]) for c in ordered if len(c) > 4 and float(c[4]) > 0]


def fetch_from_coincap_candles(limit: int = 120) -> List[float]:
    url = "https://api.coincap.io/v2/assets/bitcoin/history"
    params = {"interval": "m15"}
    resp = requests.get(url, params=params, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    points = resp.json().get("data", [])[-limit:]
    return [float(p["priceUsd"]) for p in points if float(p.get("priceUsd", 0)) > 0]


def fetch_btc_returns(limit: int = 120) -> Tuple[List[float], str]:
    sources = [
        ("Coinbase", lambda: fetch_from_coinbase_candles(limit=limit)),
        ("Kraken", lambda: fetch_from_kraken_candles(limit=limit)),
        ("CoinCap", lambda: fetch_from_coincap_candles(limit=limit)),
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


def fetch_current_btc_price() -> Optional[float]:
    try:
        resp = requests.get(
            "https://api.exchange.coinbase.com/products/BTC-USD/ticker",
            headers=HEADERS,
            timeout=10,
        )
        resp.raise_for_status()
        price = float(resp.json().get("price", 0))
        if price > 0:
            return price
    except Exception:
        pass

    try:
        closes = fetch_from_coinbase_candles(limit=2)
        if closes:
            return float(closes[-1])
    except Exception:
        pass

    return None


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


def compute_signal_payload() -> Dict:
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


def execute_buy_unlocked(state: Dict[str, Any], price: float, source_tag: str) -> None:
    amount = float(state.get("validated_amount", 100.0))
    cash = float(state.get("cash", INITIAL_CASH))
    if price <= 0 or amount <= 0 or amount > cash:
        return

    bought_btc = amount / price
    prev_btc = float(state.get("btc_amount", 0.0))
    prev_avg = float(state.get("avg_buy_price", 0.0))
    new_total_btc = prev_btc + bought_btc
    new_avg_price = (
        ((prev_btc * prev_avg) + amount) / new_total_btc if new_total_btc > 0 else price
    )

    entry = {
        "id": f"{int(datetime.now(timezone.utc).timestamp() * 1000)}",
        "time": current_time_str(),
        "side": "ACHAT",
        "btc": bought_btc,
        "usdt": amount,
        "price": price,
        "pnl": None,
    }

    state["cash"] = cash - amount
    state["btc_amount"] = new_total_btc
    state["avg_buy_price"] = new_avg_price
    state["history"] = [entry] + list(state.get("history", []))
    state["last_confirmation"] = (
        f"Confirmation ACHAT ({source_tag}) : +{bought_btc:.6f} BTC pour {amount:.2f} USDT à {price:.2f} USDT."
    )


def execute_sell_all_unlocked(state: Dict[str, Any], price: float, source_tag: str) -> None:
    sold_btc = float(state.get("btc_amount", 0.0))
    if price <= 0 or sold_btc <= 0:
        return

    avg_price = float(state.get("avg_buy_price", price))
    proceeds = sold_btc * price
    pnl = (price - avg_price) * sold_btc

    entry = {
        "id": f"{int(datetime.now(timezone.utc).timestamp() * 1000)}",
        "time": current_time_str(),
        "side": "VENTE",
        "btc": sold_btc,
        "usdt": proceeds,
        "price": price,
        "pnl": pnl,
    }

    state["cash"] = float(state.get("cash", 0.0)) + proceeds
    state["realized_pnl"] = float(state.get("realized_pnl", 0.0)) + pnl
    state["btc_amount"] = 0.0
    state["avg_buy_price"] = 0.0
    state["history"] = [entry] + list(state.get("history", []))
    state["last_confirmation"] = (
        f"Confirmation VENTE ({source_tag}) : position clôturée pour {proceeds:.2f} USDT (PnL réalisé : {'+' if pnl >= 0 else ''}{pnl:.2f} USDT)."
    )


def run_worker_tick() -> None:
    now_str = current_time_str()
    price = fetch_current_btc_price()
    signal_info = compute_signal_payload()
    signal = signal_info.get("signal", "STABILITE")

    with STATE_LOCK:
        state = load_state_unlocked()
        state["last_worker_run"] = now_str
        if price and price > 0:
            state["last_spot_price"] = price

        if state.get("auto_trade"):
            prev_auto_signal = state.get("last_auto_signal")
            if signal == "HAUSSE" and prev_auto_signal != "HAUSSE" and price and price > 0:
                amount = float(state.get("validated_amount", 100.0))
                cash = float(state.get("cash", 0.0))
                if 0 < amount <= cash:
                    execute_buy_unlocked(state, price, "auto serveur")
                    state["last_auto_signal"] = "HAUSSE"
            elif signal == "BAISSE" and prev_auto_signal != "BAISSE" and price and price > 0:
                if float(state.get("btc_amount", 0.0)) > 0:
                    execute_sell_all_unlocked(state, price, "auto serveur")
                    state["last_auto_signal"] = "BAISSE"
            elif signal == "STABILITE":
                state["last_auto_signal"] = "STABILITE"

        save_state_unlocked(state)


def background_worker_loop() -> None:
    while True:
        try:
            run_worker_tick()
        except Exception:
            pass
        time.sleep(max(15, WORKER_INTERVAL_SEC))


@app.on_event("startup")
def on_startup() -> None:
    worker_thread = threading.Thread(target=background_worker_loop, daemon=True)
    worker_thread.start()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/signal/btcusdt")
def get_btc_signal():
    return compute_signal_payload()


@app.get("/portfolio")
def get_portfolio():
    with STATE_LOCK:
        return load_state_unlocked()


@app.post("/portfolio/validate-amount")
def validate_amount(payload: AmountPayload):
    if payload.amount <= 0:
        raise HTTPException(status_code=400, detail="Le montant doit être strictement positif.")
    with STATE_LOCK:
        state = load_state_unlocked()
        state["validated_amount"] = float(payload.amount)
        state["last_confirmation"] = (
            f"Confirmation saisie (sauvegardée) : montant d'achat fixé à {payload.amount:.2f} USDT."
        )
        save_state_unlocked(state)
        return state


@app.post("/portfolio/auto-trade")
def set_auto_trade(payload: AutoTradePayload):
    with STATE_LOCK:
        state = load_state_unlocked()
        state["auto_trade"] = bool(payload.enabled)
        state["last_auto_signal"] = None
        state["last_confirmation"] = (
            f"Confirmation mode auto serveur (sauvegardée) : {'ACTIVÉ' if payload.enabled else 'DÉSACTIVÉ'}."
        )
        save_state_unlocked(state)
        return state


@app.post("/portfolio/buy")
def buy_btc(payload: PricePayload):
    if payload.price <= 0:
        raise HTTPException(status_code=400, detail="Prix BTC invalide.")
    with STATE_LOCK:
        state = load_state_unlocked()
        amount = float(state.get("validated_amount", 100.0))
        cash = float(state.get("cash", INITIAL_CASH))
        if amount <= 0 or amount > cash:
            raise HTTPException(
                status_code=400,
                detail=f"Solde insuffisant ({cash:.2f} USDT disponibles pour {amount:.2f} USDT).",
            )
        execute_buy_unlocked(state, float(payload.price), "manuel")
        save_state_unlocked(state)
        return state


@app.post("/portfolio/sell-all")
def sell_all_btc(payload: PricePayload):
    if payload.price <= 0:
        raise HTTPException(status_code=400, detail="Prix BTC invalide.")
    with STATE_LOCK:
        state = load_state_unlocked()
        if float(state.get("btc_amount", 0.0)) <= 0:
            raise HTTPException(status_code=400, detail="Aucune position BTC ouverte.")
        execute_sell_all_unlocked(state, float(payload.price), "manuel")
        save_state_unlocked(state)
        return state


@app.post("/portfolio/reset")
def reset_portfolio():
    with STATE_LOCK:
        state = default_state()
        state["last_confirmation"] = (
            "Confirmation réinitialisation (enregistré) : portefeuille remis à 1000.00 USDT et historique vidé."
        )
        save_state_unlocked(state)
        return state
