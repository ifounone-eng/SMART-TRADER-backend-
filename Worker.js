"""
SMART TRADER AI — worker de trading SIMULÉ.
Vérifie BTC/ETH toutes les 60 secondes lorsque le service Render reste actif.
Aucun ordre réel n'est envoyé à une plateforme d'échange.
"""
import asyncio
from datetime import datetime, timezone

import main as backend

INTERVAL_SECONDS = 60
MIN_CONFIDENCE = 65


def run_worker_cycle():
    if not backend.is_supabase_configured():
        raise RuntimeError("Supabase n'est pas configuré : moteur automatique suspendu.")

    actions = []
    # Vérification SL/TP même si l'auto-trading directionnel est désactivé.
    for symbol in backend.SYMBOLS:
        try:
            price = backend.fetch_market_price(symbol)

            before = backend.load_portfolio()
            qty_before, _ = backend._position(before, symbol)

            backend.check_risk_for_symbol(symbol, price)

            after_risk = backend.load_portfolio()
            qty_after, _ = backend._position(after_risk, symbol)
            if qty_before > 0 and qty_after <= 0:
                actions.append(f"{symbol} : sortie déclenchée par Stop-Loss/Take-Profit")
                continue

            portfolio = backend.load_portfolio()
            if not portfolio.get("auto_trade", False):
                continue

            signal_data = backend.fetch_klines_signal(symbol)
            signal = signal_data.get("signal", "NEUTRE")
            confidence = float(signal_data.get("confidence", 0))
            current_qty, _ = backend._position(portfolio, symbol)

            if signal == "ACHAT" and confidence >= MIN_CONFIDENCE and current_qty <= 0:
                result = backend.buy_simulated(symbol, price)
                if result:
                    actions.append(
                        f"ACHAT SIMULÉ {symbol} à {price:.2f} "
                        f"(confiance {confidence:.0f}%)"
                    )
            elif signal == "VENTE" and confidence >= MIN_CONFIDENCE and current_qty > 0:
                backend.sell_simulated(symbol, price)
                actions.append(
                    f"VENTE SIMULÉE {symbol} à {price:.2f} "
                    f"(confiance {confidence:.0f}%)"
                )

        except Exception as exc:
            actions.append(f"{symbol} : erreur — {exc}")
            print(f"[Worker {symbol}] {exc}")

    portfolio = backend.load_portfolio()
    portfolio["last_worker_run"] = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
    portfolio["worker_running"] = True
    portfolio["worker_last_error"] = None
    portfolio["last_worker_action"] = " | ".join(actions) if actions else "Aucune opération ce cycle."
    if not backend.save_portfolio(portfolio):
        raise RuntimeError("Sauvegarde Supabase non confirmée pour le dernier état du worker.")


async def worker_loop():
    print("[SMART TRADER AI] Boucle worker démarrée (simulation).")
    while True:
        try:
            await asyncio.to_thread(run_worker_cycle)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            print(f"[SMART TRADER AI Worker] {exc}")
            try:
                p = backend.load_portfolio()
                p["worker_last_error"] = str(exc)
                p["worker_running"] = False
                backend.save_portfolio(p)
            except Exception as save_exc:
                print(f"[Worker status save] {save_exc}")
        await asyncio.sleep(INTERVAL_SECONDS)

