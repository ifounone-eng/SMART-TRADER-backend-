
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


def is_supabase_configured() -> bool:
    return bool(SUPABASE_URL and SUPABASE_KEY)


def default_state() -> Dict[str, Any]:
    return {
        "balance": 10000.0,
        "initial_balance": 10000.0,
        "total_profit": 0.0,
        "win_count": 0,
        "loss_count": 0,
        "open_positions": [],
        "history": [],
        "bot_active": False,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }


MEMORY_STATE: Dict[str, Any] = default_state()


def _supabase_headers(prefer: Optional[str] = None) -> Dict[str, str]:
    headers = {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
        "Content-Type": "application/json",
    }
    if prefer:
        headers["Prefer"] = prefer
    return headers


def load_state() -> Dict[str, Any]:
    global MEMORY_STATE
    if not is_supabase_configured():
        return MEMORY_STATE

    endpoint = f"{SUPABASE_URL}/rest/v1/{SUPABASE_TABLE}?id=eq.{STATE_ROW_ID}&select=state"
    req = urllib.request.Request(endpoint, headers=_supabase_headers(), method="GET")

    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read().decode("utf-8")
            rows = json.loads(raw)
            if rows and isinstance(rows, list) and "state" in rows[0]:
                loaded = rows[0]["state"]
                if isinstance(loaded, dict):
                    merged = default_state()
                    merged.update(loaded)
                    MEMORY_STATE = merged
                    return MEMORY_STATE
            # Si aucune ligne n'existe encore, on initialise la ligne dans Supabase
            save_state(MEMORY_STATE)
            return MEMORY_STATE
    except Exception as exc:
        print(f"[Supabase load_state error] {exc}")
        return MEMORY_STATE


def save_state(state: Dict[str, Any]) -> bool:
    global MEMORY_STATE
    state["updated_at"] = datetime.now(timezone.utc).isoformat()
    MEMORY_STATE = state

    if not is_supabase_configured():
        return False

    endpoint = f"{SUPABASE_URL}/rest/v1/{SUPABASE_TABLE}?on_conflict=id"
    payload = json.dumps(
        [
            {
                "id": STATE_ROW_ID,
                "state": state,
                "updated_at": state["updated_at"],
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
        print(f"[Supabase save_state error] {exc}")
        return False


class TradeRequest(BaseModel):
    symbol: str = "BTC/USDT"
    side: str = "BUY"
    amount: float = 100.0
    entry_price: float = 0.0
    take_profit: Optional[float] = None
    stop_loss: Optional[float] = None


class CloseTradeRequest(BaseModel):
    trade_id: str
    exit_price: float
    pnl: Optional[float] = None


class StateUpdateRequest(BaseModel):
    balance: Optional[float] = None
    initial_balance: Optional[float] = None
    total_profit: Optional[float] = None
    win_count: Optional[int] = None
    loss_count: Optional[int] = None
    open_positions: Optional[List[Dict[str, Any]]] = None
    history: Optional[List[Dict[str, Any]]] = None
    bot_active: Optional[bool] = None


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


@app.get("/state")
def get_state() -> Dict[str, Any]:
    state = load_state()
    return {
        "ok": True,
        "persisted": is_supabase_configured(),
        "state": state,
    }


@app.post("/state")
def update_state(payload: StateUpdateRequest) -> Dict[str, Any]:
    state = load_state()
    updates = payload.model_dump(exclude_none=True)
    state.update(updates)
    persisted = save_state(state)
    return {
        "ok": True,
        "persisted": persisted,
        "state": state,
    }


@app.post("/trade/open")
def open_trade(trade: TradeRequest) -> Dict[str, Any]:
    state = load_state()
    if trade.amount <= 0:
        raise HTTPException(status_code=400, detail="Le montant doit être positif.")
    if trade.amount > state["balance"]:
        raise HTTPException(status_code=400, detail="Solde insuffisant.")

    position = {
        "id": f"trade_{int(time.time() * 1000)}",
        "symbol": trade.symbol,
        "side": trade.side.upper(),
        "amount": trade.amount,
        "entry_price": trade.entry_price,
        "take_profit": trade.take_profit,
        "stop_loss": trade.stop_loss,
        "opened_at": datetime.now(timezone.utc).isoformat(),
    }

    state["balance"] = round(state["balance"] - trade.amount, 4)
    state["open_positions"].append(position)
    persisted = save_state(state)

    return {
        "ok": True,
        "persisted": persisted,
        "position": position,
        "state": state,
    }


@app.post("/trade/close")
def close_trade(req: CloseTradeRequest) -> Dict[str, Any]:
    state = load_state()
    positions = state.get("open_positions", [])
    target = next((p for p in positions if p.get("id") == req.trade_id), None)

    if not target:
        raise HTTPException(status_code=404, detail="Position introuvable.")

    if req.pnl is not None:
        pnl = round(req.pnl, 4)
    elif target.get("entry_price", 0) > 0 and req.exit_price > 0:
        ratio = (req.exit_price - target["entry_price"]) / target["entry_price"]
        if target.get("side") == "SELL":
            ratio = -ratio
        pnl = round(target["amount"] * ratio, 4)
    else:
        pnl = 0.0

    closed_record = {
        **target,
        "exit_price": req.exit_price,
        "pnl": pnl,
        "closed_at": datetime.now(timezone.utc).isoformat(),
    }

    state["open_positions"] = [p for p in positions if p.get("id") != req.trade_id]
    state["history"].insert(0, closed_record)
    state["balance"] = round(state["balance"] + target["amount"] + pnl, 4)
    state["total_profit"] = round(state.get("total_profit", 0.0) + pnl, 4)

    if pnl >= 0:
        state["win_count"] = int(state.get("win_count", 0)) + 1
    else:
        state["loss_count"] = int(state.get("loss_count", 0)) + 1

    persisted = save_state(state)

    return {
        "ok": True,
        "persisted": persisted,
        "closed": closed_record,
        "state": state,
    }


@app.post("/reset")
def reset_state() -> Dict[str, Any]:
    fresh = default_state()
    persisted = save_state(fresh)
    return {
        "ok": True,
        "persisted": persisted,
        "state": fresh,
    }
