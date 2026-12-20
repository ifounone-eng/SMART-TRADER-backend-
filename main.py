import asyncio
import json
import os
import threading
import time
import urllib.error
import urllib.request
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# SMART TRADER AI — backend de simulation uniquement.
# Le moteur automatique ne passe aucun ordre réel sur Binance ou Coinbase.

SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "").strip()
SUPABASE_TABLE = "smart_trader_state"
STATE_ROW_ID = "default"
SYMBOLS = ("BTCUSDT", "ETHUSDT")
STATE_LOCK = threading.RLock()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def now_clock() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S UTC")


def is_supabase_configured() -> bool:
    return bool(SUPABASE_URL and SUPABASE_KEY)


def default_portfolio() -> Dict[str, Any]:
    return {
        "cash": 1000.0,
        "btc_amount": 0.0, "btc_avg_price": 0.0, "avg_buy_price": 0.0,
        "eth_amount": 0.0, "eth_avg_price": 0.0,
        "realized_pnl": 0.0, "history": [],
        "last_worker_run": None, "worker_running": False,
        "worker_last_error": None, "last_worker_action": None,
        "validated_amount": 100.0, "auto_trade": False,
        "sl_tp_enabled": True, "stop_loss_pct": 2.0,
        "take_profit_pct": 4.0, "active_symbol": "BTCUSDT",
        "last_confirmation": f"Portefeuille initialisé à {now_clock()} (simulation).",
        "updated_at": now_iso(),
    }


MEMORY_PORTFOLIO: Dict[str, Any] = default_portfolio()


def _headers(prefer: Optional[str] = None) -> Dict[str, str]:
    h = {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
        "Content-Type": "application/json",
    }
    if prefer:
        h["Prefer"] = prefer
    return h


def load_portfolio() -> Dict[str, Any]:
    global MEMORY_PORTFOLIO
    with STATE_LOCK:
        if not is_supabase_configured():
            return MEMORY_PORTFOLIO
        url = f"{SUPABASE_URL}/rest/v1/{SUPABASE_TABLE}?id=eq.{STATE_ROW_ID}&select=state"
        req = urllib.request.Request(url, headers=_headers(), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=10) as response:
                rows = json.loads(response.read().decode("utf-8"))
            if rows and isinstance(rows, list) and isinstance(rows[0].get("state"), dict):
                merged = default_portfolio()
                merged.update(rows[0]["state"])
                merged["avg_buy_price"] = merged.get("btc_avg_price", 0.0)
                MEMORY_PORTFOLIO = merged
                return MEMORY_PORTFOLIO
            return MEMORY_PORTFOLIO
        except Exception as exc:
            print(f"[Supabase load] {exc}")
            return MEMORY_PORTFOLIO


def save_portfolio(portfolio: Dict[str, Any]) -> bool:
    global MEMORY_PORTFOLIO
    with STATE_LOCK:
        portfolio["avg_buy_price"] = portfolio.get("btc_avg_price", 0.0)
        portfolio["updated_at"] = now_iso()
        if not is_supabase_configured():
            MEMORY_PORTFOLIO = portfolio
            return False
        url = f"{SUPABASE_URL}/rest/v1/{SUPABASE_TABLE}?on_conflict=id"
        payload = json.dumps([{
            "id": STATE_ROW_ID, "state": portfolio,
            "updated_at": portfolio["updated_at"],
        }]).encode("utf-8")
        req = urllib.request.Request(
            url, data=payload,
            headers=_headers("resolution=merge-duplicates,return=minimal"),
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10):
                MEMORY_PORTFOLIO = portfolio
                return True
        except Exception as exc:
            print(f"[Supabase save] {exc}")
            MEMORY_PORTFOLIO = portfolio
            return False


def _build_candle_signal(symbol: str, source: str, closes: List[float]) -> Optional[Dict[str, Any]]:
    if len(closes) < 6 or any(x <= 0 for x in closes[-6:]):
        return None
    last = closes[-1]
    step = (last - closes[-2]) / closes[-2] * 100
    momentum = (last - closes[-6]) / closes[-6] * 100
    short_ma = sum(closes[-5:]) / 5
    long_ma = sum(closes) / len(closes)
    ma_diff = (short_ma - long_ma) / long_ma * 100 if long_ma else 0
    score = momentum * 16 + ma_diff * 24

    if score >= 2.2:
        signal = "ACHAT"
        up = min(89, max(56, round(56 + min(33, score * 1.4))))
        down = max(5, round((100 - up) * .30))
    elif score <= -2.2:
        signal = "VENTE"
        down = min(89, max(56, round(56 + min(33, abs(score) * 1.4))))
        up = max(5, round((100 - down) * .30))
    else:
        signal = "NEUTRE"
        bias = round(max(-12, min(12, score * 3)))
        up = max(18, min(46, 33 + bias))
        down = max(18, min(46, 33 - bias))
    stable = max(0, 100 - up - down)
    return {
        "symbol": symbol, "signal": signal,
        "confidence": max(up, stable, down),
        "probabilities": {"up": up, "stable": stable, "down": down},
        "summary": (
            f"[{source}] {symbol} à {last:.2f} USD | "
            f"Bougie : {step:+.2f}% | évolution 6 bougies : {momentum:+.2f}%."
        ),
    }


def fetch_klines_signal(symbol: str) -> Dict[str, Any]:
    sym = symbol.upper()
    if sym not in SYMBOLS:
        sym = "BTCUSDT"
    unit = "ETH" if sym == "ETHUSDT" else "BTC"
    product = "ETH-USD" if unit == "ETH" else "BTC-USD"
    coin_id = "ethereum" if unit == "ETH" else "bitcoin"

    sources = [
        (f"https://api.binance.com/api/v3/klines?symbol={sym}&interval=15m&limit=25",
         "Binance", lambda d: [float(k[4]) for k in d if isinstance(k, list) and len(k) > 4]),
        (f"https://api.exchange.coinbase.com/products/{product}/candles?granularity=900",
         "Coinbase", lambda d: [float(k[4]) for k in sorted(d, key=lambda x: x[0])[-25:] if isinstance(k, list) and len(k) > 4]),
    ]
    for url, label, parser in sources:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                candles = json.loads(resp.read().decode("utf-8"))
            result = _build_candle_signal(sym, label, parser(candles))
            if result:
                return result
        except Exception as exc:
            print(f"[{label} signal fallback {sym}] {exc}")

    for label, url, parser in [
        ("Binance 24h", f"https://api.binance.com/api/v3/ticker/24hr?symbol={sym}",
         lambda d: (float(d.get("lastPrice", 0)), float(d.get("priceChangePercent", 0)))),
        ("CoinGecko", f"https://api.coingecko.com/api/v3/simple/price?ids={coin_id}&vs_currencies=usd&include_24hr_change=true",
         lambda d: (float(d.get(coin_id, {}).get("usd", 0)), float(d.get(coin_id, {}).get("usd_24h_change", 0)))),
    ]:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            price, change = parser(data)
            if price > 0:
                if change >= .8:
                    signal = "ACHAT"
                    up = min(84, max(56, round(56 + change * 4)))
                    down = max(6, round((100 - up) * .30))
                elif change <= -.8:
                    signal = "VENTE"
                    down = min(84, max(56, round(56 + abs(change) * 4)))
                    up = max(6, round((100 - down) * .30))
                else:
                    signal = "NEUTRE"
                    shift = round(max(-10, min(10, change * 8)))
                    up, down = max(20, min(45, 33 + shift)), max(20, min(45, 33 - shift))
                stable = max(0, 100 - up - down)
                return {
                    "symbol": sym, "signal": signal,
                    "confidence": max(up, stable, down),
                    "probabilities": {"up": up, "stable": stable, "down": down},
                    "summary": f"[{label}] {unit} à {price:.2f} USD | variation 24h : {change:+.2f}%.",
                }
        except Exception as exc:
            print(f"[{label} fallback {sym}] {exc}")

    return {
        "symbol": sym, "signal": "NEUTRE", "confidence": 50,
        "probabilities": {"up": 33, "stable": 34, "down": 33},
        "summary": f"Analyse {unit} indisponible : signal neutre de secours.",
    }


def fetch_market_price(symbol: str) -> float:
    sym = symbol if symbol in SYMBOLS else "BTCUSDT"
    product = "ETH-USD" if sym == "ETHUSDT" else "BTC-USD"
    urls = [
        f"https://api.binance.com/api/v3/ticker/price?symbol={sym}",
        f"https://api.exchange.coinbase.com/products/{product}/ticker",
    ]
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            price = float(data.get("price", 0))
            if price > 0:
                return price
        except Exception as exc:
            print(f"[Price {sym}] {exc}")
    raise RuntimeError(f"Prix {sym} indisponible auprès des fournisseurs.")


def _position(portfolio: Dict[str, Any], sym: str):
    prefix = "eth" if sym == "ETHUSDT" else "btc"
    return float(portfolio.get(f"{prefix}_amount", 0)), float(portfolio.get(f"{prefix}_avg_price", 0))


def _sell_internal(portfolio: Dict[str, Any], sym: str, price: float, reason: str = "VENTE"):
    unit = "ETH" if sym == "ETHUSDT" else "BTC"
    qty, avg = _position(portfolio, sym)
    if qty <= 0:
        raise HTTPException(status_code=400, detail=f"Aucune position {unit} ouverte.")
    proceeds = qty * price
    pnl = proceeds - (qty * avg if avg > 0 else proceeds)
    portfolio["cash"] = round(float(portfolio.get("cash", 0)) + proceeds, 4)
    portfolio["realized_pnl"] = round(float(portfolio.get("realized_pnl", 0)) + pnl, 4)
    prefix = "eth" if sym == "ETHUSDT" else "btc"
    portfolio[f"{prefix}_amount"] = 0.0
    portfolio[f"{prefix}_avg_price"] = 0.0
    portfolio["avg_buy_price"] = portfolio.get("btc_avg_price", 0.0)
    entry = {
        "id": f"sell_{int(time.time() * 1000)}", "side": reason,
        "symbol": sym, "unit": unit, "qty": round(qty, 8),
        "btc": round(qty, 8) if sym == "BTCUSDT" else 0.0,
        "usdt": round(proceeds, 4), "price": round(price, 4),
        "pnl": round(pnl, 4), "time": now_clock(),
    }
    portfolio.setdefault("history", []).insert(0, entry)
    portfolio["last_confirmation"] = (
        f"{reason} {unit} simulée : {qty:.6f} {unit} pour {proceeds:.2f} USDT "
        f"(PnL : {pnl:+.2f} USDT)."
    )
    save_portfolio(portfolio)
    return portfolio


def check_risk_for_symbol(sym: str, price: float):
    portfolio = load_portfolio()
    if not portfolio.get("sl_tp_enabled", True):
        return portfolio
    qty, avg = _position(portfolio, sym)
    if qty <= 0 or avg <= 0:
        return portfolio
    sl = float(portfolio.get("stop_loss_pct", 2))
    tp = float(portfolio.get("take_profit_pct", 4))
    if price >= avg * (1 + tp / 100):
        return _sell_internal(portfolio, sym, price, f"VENTE TP +{tp:.1f}%")
    if price <= avg * (1 - sl / 100):
        return _sell_internal(portfolio, sym, price, f"VENTE SL -{sl:.1f}%")
    return portfolio


def buy_simulated(sym: str, price: float):
    portfolio = load_portfolio()
    amount = float(portfolio.get("validated_amount", 100))
    cash = float(portfolio.get("cash", 0))
    if amount <= 0 or cash < amount:
        return None
    unit = "ETH" if sym == "ETHUSDT" else "BTC"
    qty = amount / price
    prefix = "eth" if sym == "ETHUSDT" else "btc"
    old_qty, old_avg = _position(portfolio, sym)
    new_qty = old_qty + qty
    portfolio["cash"] = round(cash - amount, 4)
    portfolio[f"{prefix}_amount"] = round(new_qty, 8)
    portfolio[f"{prefix}_avg_price"] = round(
        ((old_qty * old_avg) + amount) / new_qty, 4
    )
    portfolio["avg_buy_price"] = portfolio.get("btc_avg_price", 0.0)
    portfolio.setdefault("history", []).insert(0, {
        "id": f"buy_{int(time.time() * 1000)}", "side": "ACHAT AUTO",
        "symbol": sym, "unit": unit, "qty": round(qty, 8),
        "btc": round(qty, 8) if sym == "BTCUSDT" else 0.0,
        "usdt": round(amount, 4), "price": round(price, 4),
        "pnl": None, "time": now_clock(),
    })
    portfolio["last_confirmation"] = f"Achat automatique simulé {unit} : {qty:.6f} pour {amount:.2f} USDT."
    save_portfolio(portfolio)
    return portfolio


def sell_simulated(sym: str, price: float):
    return _sell_internal(load_portfolio(), sym, price, "VENTE AUTO")


class SymbolRequest(BaseModel):
    symbol: str


class AmountRequest(BaseModel):
    amount: float


class TradeActionRequest(BaseModel):
    price: float
    symbol: Optional[str] = None


class AutoTradeRequest(BaseModel):
    enabled: bool


class RiskConfigRequest(BaseModel):
    sl_tp_enabled: Optional[bool] = None
    stop_loss_pct: Optional[float] = None
    take_profit_pct: Optional[float] = None


class CheckRiskRequest(BaseModel):
    symbol: str
    price: float


class HistoryDeleteRequest(BaseModel):
    entry_id: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = None
    if is_supabase_configured():
        from worker import worker_loop
        task = asyncio.create_task(worker_loop())
        print("[SMART TRADER AI] Worker lancé.")
    else:
        print("[SMART TRADER AI] Worker non lancé : configure Supabase.")
    try:
        yield
    finally:
        if task:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass


app = FastAPI(title="Smart Trader AI Backend", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=False,
    allow_methods=["*"], allow_headers=["*"],
)


@app.get("/")
def root():
    return {"service": "Smart Trader AI Backend", "status": "running",
            "supabase_configured": is_supabase_configured()}


@app.get("/health")
def health():
    connected, error = False, None
    if is_supabase_configured():
        try:
            url = f"{SUPABASE_URL}/rest/v1/{SUPABASE_TABLE}?select=id&limit=1"
            req = urllib.request.Request(url, headers=_headers(), method="GET")
            with urllib.request.urlopen(req, timeout=8) as resp:
                connected = 200 <= resp.status < 300
        except urllib.error.HTTPError as exc:
            error = f"HTTP {exc.code}: {exc.reason}"
        except Exception as exc:
            error = str(exc)
    p = load_portfolio()
    return {
        "status": "ok", "supabase_configured": is_supabase_configured(),
        "supabase_connected": connected, "table": SUPABASE_TABLE,
        "worker_enabled": is_supabase_configured(),
        "worker_last_run": p.get("last_worker_run"),
        "worker_last_error": p.get("worker_last_error"),
        "error": error,
    }


@app.get("/signal/{symbol_path}")
def get_signal(symbol_path: str):
    sym = symbol_path.strip().upper()
    return fetch_klines_signal(sym if sym in SYMBOLS else "BTCUSDT")


@app.get("/portfolio")
def get_portfolio():
    return load_portfolio()


@app.post("/portfolio/active-symbol")
def set_active_symbol(payload: SymbolRequest):
    p = load_portfolio()
    sym = payload.symbol.strip().upper()
    if sym not in SYMBOLS:
        raise HTTPException(400, "Symbole non supporté.")
    p["active_symbol"] = sym
    p["last_confirmation"] = f"Actif sélectionné : {sym}."
    save_portfolio(p)
    return p


@app.post("/portfolio/validate-amount")
def validate_amount(payload: AmountRequest):
    if payload.amount <= 0 or payload.amount > 1000000:
        raise HTTPException(400, "Montant invalide (doit être supérieur à 0).")
    p = load_portfolio()
    p["validated_amount"] = round(float(payload.amount), 2)
    p["last_confirmation"] = f"Montant d'achat validé : {p['validated_amount']:.2f} USDT."
    save_portfolio(p)
    return p


@app.post("/portfolio/risk-config")
def update_risk_config(payload: RiskConfigRequest):
    p = load_portfolio()
    if payload.sl_tp_enabled is not None:
        p["sl_tp_enabled"] = bool(payload.sl_tp_enabled)
    if payload.stop_loss_pct is not None:
        if not 0.1 <= payload.stop_loss_pct <= 90:
            raise HTTPException(400, "Stop-Loss doit être entre 0.1 et 90.")
        p["stop_loss_pct"] = round(float(payload.stop_loss_pct), 2)
    if payload.take_profit_pct is not None:
        if not 0.1 <= payload.take_profit_pct <= 500:
            raise HTTPException(400, "Take-Profit doit être entre 0.1 et 500.")
        p["take_profit_pct"] = round(float(payload.take_profit_pct), 2)
    p["last_confirmation"] = (
        f"SL/TP {'ACTIF' if p['sl_tp_enabled'] else 'INACTIF'} : "
        f"SL -{p['stop_loss_pct']:.2f}% | TP +{p['take_profit_pct']:.2f}%."
    )
    save_portfolio(p)
    return p


@app.post("/portfolio/check-risk")
def check_risk(payload: CheckRiskRequest):
    sym = payload.symbol.strip().upper()
    if sym not in SYMBOLS or payload.price <= 0:
        return load_portfolio()
    return check_risk_for_symbol(sym, float(payload.price))


@app.post("/portfolio/buy")
def buy_asset(payload: TradeActionRequest):
    if payload.price <= 0:
        raise HTTPException(400, "Prix du marché invalide.")
    p = load_portfolio()
    sym = (payload.symbol or p.get("active_symbol") or "BTCUSDT").upper()
    if sym not in SYMBOLS:
        sym = "BTCUSDT"
    unit = "ETH" if sym == "ETHUSDT" else "BTC"
    spend = float(p.get("validated_amount", 100))
    if spend <= 0 or float(p.get("cash", 0)) < spend:
        raise HTTPException(400, f"Cash insuffisant ou montant invalide ({p.get('cash', 0):.2f} USDT).")
    qty = spend / float(payload.price)
    prefix = "eth" if sym == "ETHUSDT" else "btc"
    old_qty, old_avg = _position(p, sym)
    new_qty = old_qty + qty
    p["cash"] = round(float(p.get("cash", 0)) - spend, 4)
    p[f"{prefix}_amount"] = round(new_qty, 8)
    p[f"{prefix}_avg_price"] = round(((old_qty * old_avg) + spend) / new_qty, 4)
    p["avg_buy_price"] = p.get("btc_avg_price", 0.0)
    p.setdefault("history", []).insert(0, {
        "id": f"buy_{int(time.time() * 1000)}", "side": "ACHAT",
        "symbol": sym, "unit": unit, "qty": round(qty, 8),
        "btc": round(qty, 8) if sym == "BTCUSDT" else 0.0,
        "usdt": round(spend, 4), "price": round(float(payload.price), 4),
        "pnl": None, "time": now_clock(),
    })
    p["last_confirmation"] = f"Achat {unit} simulé : {qty:.6f} pour {spend:.2f} USDT."
    save_portfolio(p)
    return p


@app.post("/portfolio/sell-all")
def sell_all_asset(payload: TradeActionRequest):
    if payload.price <= 0:
        raise HTTPException(400, "Prix du marché invalide.")
    p = load_portfolio()
    sym = (payload.symbol or p.get("active_symbol") or "BTCUSDT").upper()
    if sym not in SYMBOLS:
        sym = "BTCUSDT"
    return _sell_internal(p, sym, float(payload.price), "VENTE")


@app.post("/portfolio/history/delete")
def delete_history_entry(payload: HistoryDeleteRequest):
    p = load_portfolio()
    p["history"] = [x for x in p.get("history", []) if x.get("id") != payload.entry_id]
    p["last_confirmation"] = "Ligne d'historique supprimée."
    save_portfolio(p)
    return p


@app.post("/portfolio/history/clear")
def clear_history():
    p = load_portfolio()
    p["history"] = []
    p["last_confirmation"] = "Historique effacé."
    save_portfolio(p)
    return p


@app.post("/portfolio/auto-trade")
def toggle_auto_trade(payload: AutoTradeRequest):
    p = load_portfolio()
    p["auto_trade"] = bool(payload.enabled)
    p["last_confirmation"] = (
        f"Auto-exécution simulée {'activée' if payload.enabled else 'désactivée'}."
    )
    save_portfolio(p)
    return p


@app.post("/portfolio/reset")
def reset_portfolio():
    p = default_portfolio()
    save_portfolio(p)
    return p
