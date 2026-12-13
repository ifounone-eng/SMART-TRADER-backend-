
import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="Smart Trader AI Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "").strip()
SUPABASE_TABLE = "smart_trader_state"
STATE_ROW_ID = "default"
SYMBOLS = ("BTCUSDT", "ETHUSDT")


def is_supabase_configured() -> bool:
    return bool(SUPABASE_URL and SUPABASE_KEY)


def default_portfolio() -> Dict[str, Any]:
    now_str = datetime.now(timezone.utc).strftime("%H:%M:%S")
    return {
        "cash": 1000.0,
        "btc_amount": 0.0,
        "btc_avg_price": 0.0,
        "avg_buy_price": 0.0,
        "eth_amount": 0.0,
        "eth_avg_price": 0.0,
        "realized_pnl": 0.0,
        "history": [],
        "last_worker_run": None,
        "validated_amount": 100.0,
        "auto_trade": False,
        "active_symbol": "BTCUSDT",
        "last_confirmation": f"Portefeuille initialisé (1000.00 USDT) à {now_str}.",
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }


MEMORY_PORTFOLIO: Dict[str, Any] = default_portfolio()


def _supabase_headers(prefer: Optional[str] = None) -> Dict[str, str]:
    headers = {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
        "Content-Type": "application/json",
    }
    if prefer:
        headers["Prefer"] = prefer
    return headers


def load_portfolio() -> Dict[str, Any]:
    global MEMORY_PORTFOLIO
    if not is_supabase_configured():
        return MEMORY_PORTFOLIO

    endpoint = f"{SUPABASE_URL}/rest/v1/{SUPABASE_TABLE}?id=eq.{STATE_ROW_ID}&select=state"
    req = urllib.request.Request(endpoint, headers=_supabase_headers(), method="GET")

    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read().decode("utf-8")
            rows = json.loads(raw)
            if rows and isinstance(rows, list) and "state" in rows[0]:
                loaded = rows[0]["state"]
                if isinstance(loaded, dict):
                    merged = default_portfolio()
                    merged.update(loaded)
                    merged["avg_buy_price"] = merged.get("btc_avg_price", 0.0)
                    MEMORY_PORTFOLIO = merged
                    return MEMORY_PORTFOLIO
            save_portfolio(MEMORY_PORTFOLIO)
            return MEMORY_PORTFOLIO
    except Exception as exc:
        print(f"[Supabase load_portfolio error] {exc}")
        return MEMORY_PORTFOLIO


def save_portfolio(portfolio: Dict[str, Any]) -> bool:
    global MEMORY_PORTFOLIO
    portfolio["avg_buy_price"] = portfolio.get("btc_avg_price", 0.0)
    portfolio["updated_at"] = datetime.now(timezone.utc).isoformat()
    MEMORY_PORTFOLIO = portfolio

    if not is_supabase_configured():
        return False

    endpoint = f"{SUPABASE_URL}/rest/v1/{SUPABASE_TABLE}?on_conflict=id"
    payload = json.dumps(
        [
            {
                "id": STATE_ROW_ID,
                "state": portfolio,
                "updated_at": portfolio["updated_at"],
            }
        ]
    ).encode("utf-8")

    req = urllib.request.Request(
        endpoint,
        data=payload,
        headers=_supabase_headers(prefer="resolution=merge-duplicates,return=minimal"),
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=10):
            return True
    except Exception as exc:
        print(f"[Supabase save_portfolio error] {exc}")
        return False


def fetch_klines_signal(symbol: str) -> Dict[str, Any]:
    clean_symbol = symbol.upper()
    if clean_symbol not in SYMBOLS:
        clean_symbol = "BTCUSDT"

    unit = "ETH" if clean_symbol == "ETHUSDT" else "BTC"
    try:
        url = f"https://api.binance.com/api/v3/klines?symbol={clean_symbol}&interval=15m&limit=25"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}, method="GET")
        with urllib.request.urlopen(req, timeout=8) as resp:
            klines = json.loads(resp.read().decode("utf-8"))

        closes = [float(k[4]) for k in klines if len(k) > 4]
        if len(closes) >= 6:
            last_price = closes[-1]
            prev_price = closes[-2]
            short_ma = sum(closes[-5:]) / 5.0
            long_ma = sum(closes) / len(closes)
            momentum_pct = ((last_price - closes[-6]) / closes[-6]) * 100.0 if closes[-6] > 0 else 0.0
            step_pct = ((last_price - prev_price) / prev_price) * 100.0 if prev_price > 0 else 0.0

            if short_ma > long_ma * 1.0015 and momentum_pct > 0.15:
                signal = "ACHAT"
                up_prob = min(88, max(56, int(round(62 + momentum_pct * 12))))
                down_prob = max(5, int(round((100 - up_prob) * 0.35)))
            elif short_ma < long_ma * 0.9985 and momentum_pct < -0.15:
                signal = "VENTE"
                down_prob = min(88, max(56, int(round(62 + abs(momentum_pct) * 12))))
                up_prob = max(5, int(round((100 - down_prob) * 0.35)))
            else:
                signal = "NEUTRE"
                up_prob = 34
                down_prob = 31

            stable_prob = max(0, 100 - up_prob - down_prob)
            confidence = max(up_prob, stable_prob, down_prob)
            return {
                "symbol": clean_symbol,
                "signal": signal,
                "confidence": confidence,
                "probabilities": {
                    "up": up_prob,
                    "stable": stable_prob,
                    "down": down_prob,
                },
                "summary": (
                    f"{unit} ({clean_symbol}) à {last_price:.2f} USDT | "
                    f"Variation récente : {step_pct:+.2f}% | Tendance 6 bougies : {momentum_pct:+.2f}%."
                ),
            }
    except Exception as exc:
        print(f"[Signal fetch warning for {clean_symbol}] {exc}")

    return {
        "symbol": clean_symbol,
        "signal": "NEUTRE",
        "confidence": 50,
        "probabilities": {"up": 33, "stable": 34, "down": 33},
        "summary": f"Analyse {unit} ({clean_symbol}) en mode neutre de secours.",
    }


class SymbolRequest(BaseModel):
    symbol: str


class AmountRequest(BaseModel):
    amount: float


class TradeActionRequest(BaseModel):
    price: float
    symbol: Optional[str] = None


class AutoTradeRequest(BaseModel):
    enabled: bool


@app.get("/")
def root() -> Dict[str, Any]:
    return {
        "service": "Smart Trader AI Backend",
        "status": "running",
        "supabase_configured": is_supabase_configured(),
    }


@app.get("/health")
def health() -> Dict[str, Any]:
    db_reachable = False
    db_error = None

    if is_supabase_configured():
        try:
            endpoint = f"{SUPABASE_URL}/rest/v1/{SUPABASE_TABLE}?select=id&limit=1"
            req = urllib.request.Request(endpoint, headers=_supabase_headers(), method="GET")
            with urllib.request.urlopen(req, timeout=8) as resp:
                db_reachable = 200 <= resp.status < 300
        except urllib.error.HTTPError as http_err:
            db_error = f"HTTP {http_err.code}: {http_err.reason}"
        except Exception as exc:
            db_error = str(exc)

    return {
        "status": "ok",
        "supabase_configured": is_supabase_configured(),
        "supabase_connected": db_reachable,
        "table": SUPABASE_TABLE,
        "error": db_error,
    }


@app.get("/signal/{symbol_path}")
def get_signal(symbol_path: str) -> Dict[str, Any]:
    normalized = symbol_path.strip().upper()
    if normalized not in SYMBOLS:
        normalized = "BTCUSDT"
    return fetch_klines_signal(normalized)


@app.get("/portfolio")
def get_portfolio() -> Dict[str, Any]:
    return load_portfolio()


@app.post("/portfolio/active-symbol")
def set_active_symbol(payload: SymbolRequest) -> Dict[str, Any]:
    portfolio = load_portfolio()
    sym = payload.symbol.strip().upper()
    if sym not in SYMBOLS:
        raise HTTPException(status_code=400, detail="Symbole non supporté.")
    portfolio["active_symbol"] = sym
    portfolio["last_confirmation"] = f"Actif actif défini sur {sym} (sauvegardé)."
    save_portfolio(portfolio)
    return portfolio


@app.post("/portfolio/validate-amount")
def validate_amount(payload: AmountRequest) -> Dict[str, Any]:
    if payload.amount <= 0:
        raise HTTPException(status_code=400, detail="Montant strictement supérieur à 0 requis.")
    portfolio = load_portfolio()
    amt = round(float(payload.amount), 2)
    portfolio["validated_amount"] = amt
    portfolio["last_confirmation"] = f"Montant d'achat validé à {amt:.2f} USDT (sauvegardé)."
    save_portfolio(portfolio)
    return portfolio


@app.post("/portfolio/buy")
def buy_asset(payload: TradeActionRequest) -> Dict[str, Any]:
    if payload.price <= 0:
        raise HTTPException(status_code=400, detail="Prix du marché invalide.")
    portfolio = load_portfolio()
    sym = (payload.symbol or portfolio.get("active_symbol") or "BTCUSDT").upper()
    if sym not in SYMBOLS:
        sym = "BTCUSDT"

    unit = "ETH" if sym == "ETHUSDT" else "BTC"
    spend = float(portfolio.get("validated_amount", 100.0))
    cash = float(portfolio.get("cash", 0.0))

    if spend <= 0:
        raise HTTPException(status_code=400, detail="Montant validé invalide.")
    if cash < spend:
        raise HTTPException(status_code=400, detail=f"Cash insuffisant ({cash:.2f} USDT disponible).")

    qty = spend / float(payload.price)
    now_str = datetime.now(timezone.utc).strftime("%H:%M:%S")
    portfolio["cash"] = round(cash - spend, 4)

    if sym == "ETHUSDT":
        prev_qty = float(portfolio.get("eth_amount", 0.0))
        prev_avg = float(portfolio.get("eth_avg_price", 0.0))
        new_qty = prev_qty + qty
        new_avg = ((prev_qty * prev_avg) + spend) / new_qty if new_qty > 0 else 0.0
        portfolio["eth_amount"] = round(new_qty, 8)
        portfolio["eth_avg_price"] = round(new_avg, 4)
    else:
        prev_qty = float(portfolio.get("btc_amount", 0.0))
        prev_avg = float(portfolio.get("btc_avg_price", 0.0))
        new_qty = prev_qty + qty
        new_avg = ((prev_qty * prev_avg) + spend) / new_qty if new_qty > 0 else 0.0
        portfolio["btc_amount"] = round(new_qty, 8)
        portfolio["btc_avg_price"] = round(new_avg, 4)
        portfolio["avg_buy_price"] = portfolio["btc_avg_price"]

    entry = {
        "id": f"buy_{int(time.time() * 1000)}",
        "side": "ACHAT",
        "symbol": sym,
        "unit": unit,
        "qty": round(qty, 8),
        "btc": round(qty, 8) if sym == "BTCUSDT" else 0.0,
        "usdt": round(spend, 4),
        "price": round(float(payload.price), 4),
        "pnl": None,
        "time": now_str,
    }
    portfolio["history"].insert(0, entry)
    portfolio["last_confirmation"] = (
        f"Achat {unit} exécuté : {qty:.6f} {unit} pour {spend:.2f} USDT @ {payload.price:.2f}."
    )
    save_portfolio(portfolio)
    return portfolio


@app.post("/portfolio/sell-all")
def sell_all_asset(payload: TradeActionRequest) -> Dict[str, Any]:
    if payload.price <= 0:
        raise HTTPException(status_code=400, detail="Prix du marché invalide.")
    portfolio = load_portfolio()
    sym = (payload.symbol or portfolio.get("active_symbol") or "BTCUSDT").upper()
    if sym not in SYMBOLS:
        sym = "BTCUSDT"

    unit = "ETH" if sym == "ETHUSDT" else "BTC"
    if sym == "ETHUSDT":
        qty = float(portfolio.get("eth_amount", 0.0))
        avg_price = float(portfolio.get("eth_avg_price", 0.0))
    else:
        qty = float(portfolio.get("btc_amount", 0.0))
        avg_price = float(portfolio.get("btc_avg_price", 0.0))

    if qty <= 0:
        raise HTTPException(status_code=400, detail=f"Aucune position {unit} ouverte à vendre.")

    proceeds = qty * float(payload.price)
    cost_basis = qty * avg_price if avg_price > 0 else proceeds
    pnl = proceeds - cost_basis
    now_str = datetime.now(timezone.utc).strftime("%H:%M:%S")

    portfolio["cash"] = round(float(portfolio.get("cash", 0.0)) + proceeds, 4)
    portfolio["realized_pnl"] = round(float(portfolio.get("realized_pnl", 0.0)) + pnl, 4)

    if sym == "ETHUSDT":
        portfolio["eth_amount"] = 0.0
        portfolio["eth_avg_price"] = 0.0
    else:
        portfolio["btc_amount"] = 0.0
        portfolio["btc_avg_price"] = 0.0
        portfolio["avg_buy_price"] = 0.0

    entry = {
        "id": f"sell_{int(time.time() * 1000)}",
        "side": "VENTE",
        "symbol": sym,
        "unit": unit,
        "qty": round(qty, 8),
        "btc": round(qty, 8) if sym == "BTCUSDT" else 0.0,
        "usdt": round(proceeds, 4),
        "price": round(float(payload.price), 4),
        "pnl": round(pnl, 4),
        "time": now_str,
    }
    portfolio["history"].insert(0, entry)
    portfolio["last_confirmation"] = (
        f"Vente {unit} exécutée : {qty:.6f} {unit} pour {proceeds:.2f} USDT (PnL : {pnl:+.2f} USDT)."
    )
    save_portfolio(portfolio)
    return portfolio


@app.post("/portfolio/auto-trade")
def toggle_auto_trade(payload: AutoTradeRequest) -> Dict[str, Any]:
    portfolio = load_portfolio()
    portfolio["auto_trade"] = bool(payload.enabled)
    portfolio["last_worker_run"] = datetime.now(timezone.utc).strftime("%H:%M:%S")
    portfolio["last_confirmation"] = (
        f"Auto-exécution serveur {'activée' if payload.enabled else 'désactivée'} (sauvegardé)."
    )
    save_portfolio(portfolio)
    return portfolio


@app.post("/portfolio/reset")
def reset_portfolio() -> Dict[str, Any]:
    fresh = default_portfolio()
    save_portfolio(fresh)
    return fresh
