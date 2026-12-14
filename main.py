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
        "sl_tp_enabled": True,
        "stop_loss_pct": 2.0,
        "take_profit_pct": 4.0,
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


def _build_candle_signal(
    clean_symbol: str,
    unit: str,
    source_label: str,
    closes: List[float],
) -> Optional[Dict[str, Any]]:
    if len(closes) < 6:
        return None

    last_price = closes[-1]
    prev_price = closes[-2]
    if last_price <= 0 or prev_price <= 0 or closes[-6] <= 0:
        return None

    short_ma = sum(closes[-5:]) / 5.0
    long_ma = sum(closes) / len(closes)
    ma_diff_pct = ((short_ma - long_ma) / long_ma) * 100.0 if long_ma > 0 else 0.0
    momentum_pct = ((last_price - closes[-6]) / closes[-6]) * 100.0
    step_pct = ((last_price - prev_price) / prev_price) * 100.0

    # Score combinant momentum récent et écart de moyennes mobiles
    score = (momentum_pct * 16.0) + (ma_diff_pct * 24.0)

    if score >= 2.2:
        signal = "ACHAT"
        up_prob = min(89, max(56, int(round(56 + min(33.0, score * 1.4)))))
        down_prob = max(5, int(round((100 - up_prob) * 0.30)))
    elif score <= -2.2:
        signal = "VENTE"
        down_prob = min(89, max(56, int(round(56 + min(33.0, abs(score) * 1.4)))))
        up_prob = max(5, int(round((100 - down_prob) * 0.30)))
    else:
        signal = "NEUTRE"
        bias = int(round(max(-12.0, min(12.0, score * 3.0))))
        up_prob = max(18, min(46, 33 + bias))
        down_prob = max(18, min(46, 33 - bias))

    stable_prob = max(0, 100 - up_prob - down_prob)
    total = up_prob + stable_prob + down_prob
    if total != 100:
        stable_prob = max(0, stable_prob + (100 - total))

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
            f"[{source_label}] {unit} à {last_price:.2f} USDT | "
            f"Var. bougie : {step_pct:+.2f}% | Tendance 6 bougies : {momentum_pct:+.2f}%."
        ),
    }


def fetch_klines_signal(symbol: str) -> Dict[str, Any]:
    clean_symbol = symbol.upper()
    if clean_symbol not in SYMBOLS:
        clean_symbol = "BTCUSDT"

    unit = "ETH" if clean_symbol == "ETHUSDT" else "BTC"
    coinbase_product = "ETH-USD" if clean_symbol == "ETHUSDT" else "BTC-USD"
    coingecko_id = "ethereum" if clean_symbol == "ETHUSDT" else "bitcoin"

    # 1. Source principale : bougies 15m Binance
    try:
        url = f"https://api.binance.com/api/v3/klines?symbol={clean_symbol}&interval=15m&limit=25"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            klines = json.loads(resp.read().decode("utf-8"))

        closes = [float(k[4]) for k in klines if isinstance(k, list) and len(k) > 4]
        built = _build_candle_signal(clean_symbol, unit, "Binance", closes)
        if built:
            return built
    except Exception as exc:
        print(f"[Binance klines fallback for {clean_symbol}] {exc}")

    # 2. Repli 1 : bougies 15m Coinbase
    try:
        cb_candles_url = (
            f"https://api.exchange.coinbase.com/products/{coinbase_product}/candles?granularity=900"
        )
        req = urllib.request.Request(
            cb_candles_url,
            headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            raw_candles = json.loads(resp.read().decode("utf-8"))

        valid = [c for c in raw_candles if isinstance(c, list) and len(c) >= 5]
        valid.sort(key=lambda c: c[0])
        recent = valid[-25:]
        closes = [float(c[4]) for c in recent if float(c[4]) > 0]
        built = _build_candle_signal(clean_symbol, unit, "Coinbase", closes)
        if built:
            return built
    except Exception as exc:
        print(f"[Coinbase candles fallback for {clean_symbol}] {exc}")

    # 3. Repli 2 : ticker 24h Binance réel
    try:
        ticker_url = f"https://api.binance.com/api/v3/ticker/24hr?symbol={clean_symbol}"
        req = urllib.request.Request(
            ticker_url,
            headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            t_data = json.loads(resp.read().decode("utf-8"))

        price = float(t_data.get("lastPrice", 0.0))
        change_pct = float(t_data.get("priceChangePercent", 0.0))
        if price > 0:
            if change_pct >= 0.8:
                signal = "ACHAT"
                up_prob = min(84, max(56, int(round(56 + change_pct * 4))))
                down_prob = max(6, int(round((100 - up_prob) * 0.30)))
            elif change_pct <= -0.8:
                signal = "VENTE"
                down_prob = min(84, max(56, int(round(56 + abs(change_pct) * 4))))
                up_prob = max(6, int(round((100 - down_prob) * 0.30)))
            else:
                signal = "NEUTRE"
                shift = int(round(max(-10.0, min(10.0, change_pct * 8.0))))
                up_prob = max(20, min(45, 33 + shift))
                down_prob = max(20, min(45, 33 - shift))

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
                    f"[Binance 24h] {unit} à {price:.2f} USDT | Variation 24h : {change_pct:+.2f}%."
                ),
            }
    except Exception as exc:
        print(f"[Binance ticker fallback for {clean_symbol}] {exc}")

    # 4. Repli 3 : CoinGecko réel
    try:
        cg_url = (
            f"https://api.coingecko.com/api/v3/simple/price"
            f"?ids={coingecko_id}&vs_currencies=usd&include_24hr_change=true"
        )
        req = urllib.request.Request(
            cg_url,
            headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            cg_data = json.loads(resp.read().decode("utf-8"))

        coin_info = cg_data.get(coingecko_id, {})
        price = float(coin_info.get("usd", 0.0))
        change_pct = float(coin_info.get("usd_24h_change", 0.0))
        if price > 0:
            if change_pct >= 0.8:
                signal = "ACHAT"
                up_prob = min(84, max(56, int(round(56 + change_pct * 4))))
                down_prob = max(6, int(round((100 - up_prob) * 0.30)))
            elif change_pct <= -0.8:
                signal = "VENTE"
                down_prob = min(84, max(56, int(round(56 + abs(change_pct) * 4))))
                up_prob = max(6, int(round((100 - down_prob) * 0.30)))
            else:
                signal = "NEUTRE"
                shift = int(round(max(-10.0, min(10.0, change_pct * 8.0))))
                up_prob = max(20, min(45, 33 + shift))
                down_prob = max(20, min(45, 33 - shift))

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
                    f"[CoinGecko] {unit} à {price:.2f} USD | Variation 24h : {change_pct:+.2f}%."
                ),
            }
    except Exception as exc:
        print(f"[CoinGecko signal fallback for {clean_symbol}] {exc}")

    return {
        "symbol": clean_symbol,
        "signal": "NEUTRE",
        "confidence": 50,
        "probabilities": {"up": 33, "stable": 34, "down": 33},
        "summary": f"Analyse {unit} ({clean_symbol}) en mode neutre de secours.",
    }


def _execute_sell_internal(
    portfolio: Dict[str, Any], sym: str, price: float, reason: str = "VENTE"
) -> Dict[str, Any]:
    unit = "ETH" if sym == "ETHUSDT" else "BTC"
    if sym == "ETHUSDT":
        qty = float(portfolio.get("eth_amount", 0.0))
        avg_price = float(portfolio.get("eth_avg_price", 0.0))
    else:
        qty = float(portfolio.get("btc_amount", 0.0))
        avg_price = float(portfolio.get("btc_avg_price", 0.0))

    if qty <= 0:
        raise HTTPException(status_code=400, detail=f"Aucune position {unit} ouverte à vendre.")

    proceeds = qty * float(price)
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
        "side": reason,
        "symbol": sym,
        "unit": unit,
        "qty": round(qty, 8),
        "btc": round(qty, 8) if sym == "BTCUSDT" else 0.0,
        "usdt": round(proceeds, 4),
        "price": round(float(price), 4),
        "pnl": round(pnl, 4),
        "time": now_str,
    }
    portfolio["history"].insert(0, entry)
    portfolio["last_confirmation"] = (
        f"{reason} {unit} exécutée : {qty:.6f} {unit} pour {proceeds:.2f} USDT (PnL : {pnl:+.2f} USDT)."
    )
    save_portfolio(portfolio)
    return portfolio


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


@app.post("/portfolio/risk-config")
def update_risk_config(payload: RiskConfigRequest) -> Dict[str, Any]:
    portfolio = load_portfolio()
    if payload.sl_tp_enabled is not None:
        portfolio["sl_tp_enabled"] = bool(payload.sl_tp_enabled)
    if payload.stop_loss_pct is not None:
        if payload.stop_loss_pct <= 0 or payload.stop_loss_pct > 90:
            raise HTTPException(status_code=400, detail="Stop-Loss % doit être entre 0.1 et 90.")
        portfolio["stop_loss_pct"] = round(float(payload.stop_loss_pct), 2)
    if payload.take_profit_pct is not None:
        if payload.take_profit_pct <= 0 or payload.take_profit_pct > 500:
            raise HTTPException(status_code=400, detail="Take-Profit % doit être entre 0.1 et 500.")
        portfolio["take_profit_pct"] = round(float(payload.take_profit_pct), 2)

    portfolio["last_confirmation"] = (
        f"SL/TP {'ACTIF' if portfolio['sl_tp_enabled'] else 'INACTIF'} : "
        f"SL -{portfolio['stop_loss_pct']:.2f}% | TP +{portfolio['take_profit_pct']:.2f}% (sauvegardé)."
    )
    save_portfolio(portfolio)
    return portfolio


@app.post("/portfolio/check-risk")
def check_risk(payload: CheckRiskRequest) -> Dict[str, Any]:
    portfolio = load_portfolio()
    sym = payload.symbol.strip().upper()
    price = float(payload.price)
    if sym not in SYMBOLS or price <= 0:
        return portfolio

    if not portfolio.get("sl_tp_enabled", True):
        return portfolio

    if sym == "ETHUSDT":
        qty = float(portfolio.get("eth_amount", 0.0))
        avg_price = float(portfolio.get("eth_avg_price", 0.0))
    else:
        qty = float(portfolio.get("btc_amount", 0.0))
        avg_price = float(portfolio.get("btc_avg_price", 0.0))

    if qty <= 0 or avg_price <= 0:
        return portfolio

    sl_pct = float(portfolio.get("stop_loss_pct", 2.0))
    tp_pct = float(portfolio.get("take_profit_pct", 4.0))
    sl_price = avg_price * (1.0 - sl_pct / 100.0)
    tp_price = avg_price * (1.0 + tp_pct / 100.0)

    if price >= tp_price:
        return _execute_sell_internal(portfolio, sym, price, reason=f"VENTE TP +{tp_pct:.1f}%")
    if price <= sl_price:
        return _execute_sell_internal(portfolio, sym, price, reason=f"VENTE SL -{sl_pct:.1f}%")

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
    return _execute_sell_internal(portfolio, sym, float(payload.price), reason="VENTE")


@app.post("/portfolio/history/delete")
def delete_history_entry(payload: HistoryDeleteRequest) -> Dict[str, Any]:
    portfolio = load_portfolio()
    current_history = portfolio.get("history", [])
    portfolio["history"] = [item for item in current_history if item.get("id") != payload.entry_id]
    portfolio["last_confirmation"] = "Ligne d'historique supprimée (sauvegardé)."
    save_portfolio(portfolio)
    return portfolio


@app.post("/portfolio/history/clear")
def clear_history() -> Dict[str, Any]:
    portfolio = load_portfolio()
    portfolio["history"] = []
    portfolio["last_confirmation"] = "Historique de sauvegarde effacé (sauvegardé)."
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
