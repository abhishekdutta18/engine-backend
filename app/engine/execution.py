"""Upstox order execution: account view, guarded order placement, kill switch, decision-to-order sizing."""

from __future__ import annotations

import logging
import logging
import uuid
from typing import Any

from app.data.timeframes import is_crypto_symbol
from app.engine.base import EngineState
from app.engine.constants import TRADING_HALTED_FLAG, BRACKET_WARNING
from app.errors import TradingHaltedError
from app.execution_guards import available_delivery_quantity, open_order_ids
from app.schemas import AlgoOrderRequest, ExecuteDecisionRequest

logger = logging.getLogger(__name__)


def _assert_upstox_tradeable(symbol: str) -> None:
    """Upstox routes only NSE/BSE instruments; crypto spot and Deribit options are USD-quoted and unroutable."""
    if is_crypto_symbol(symbol):
        raise ValueError(
            f"{symbol} is a crypto instrument and cannot be ordered through Upstox; "
            "track it in the paper journal or the autopilot crypto sleeve instead"
        )


class ExecutionMixin(EngineState):
    """Upstox order execution: account view, guarded order placement, kill switch, decision-to-order sizing."""

    @property
    def runtime_trading_halted(self) -> bool:
        """Kill-switch state, stored in SQLite so the API, timers, and CLI scripts all honour it."""
        return self.storage.get_runtime_flag(TRADING_HALTED_FLAG, "0") == "1"

    def get_algo_account(self) -> dict[str, Any]:
        """Return Upstox funds/margin, positions, holdings, order book, and kill-switch state."""
        upstox = self.feed_router.upstox
        errors: dict[str, str] = {}

        def _safe(key: str, fn: Any, default: Any) -> Any:
            try:
                return fn()
            except Exception as exc:
                errors[key] = str(exc)
                return default

        res = {
            "algo_live_trading": self.settings.algo_live_trading,
            "trading_halted": self.runtime_trading_halted,
            "max_order_value_inr": self.settings.algo_max_order_value_inr,
            "upstox_configured": self.settings.upstox_access_token is not None,
            "funds": _safe("funds", upstox.fetch_funds_and_margin, {}),
            "positions": _safe("positions", upstox.fetch_positions, []),
            "holdings": _safe("holdings", upstox.fetch_holdings, []),
            "orders": _safe("orders", upstox.fetch_order_book, []),
            "errors": errors,
        }
        if errors and any("401" in v for v in errors.values()):
            res["auth_note"] = (
                "Current Upstox token is a Market-Data/Analytics token (valid for quotes, option chains, and WebSocket ticks). "
                "Upstox portfolio/margin & live order endpoints require a daily interactive OAuth trading token."
            )
        return res

    def _estimate_order_value(
        self, instrument_token: str, quantity: int, order_type: str, price: float, trigger_price: float
    ) -> float:
        """Fail-closed order value estimator using limit/trigger price or live/stored reference close."""
        if order_type in ("LIMIT", "SL") and price > 0:
            return float(price * quantity)

        ref_price = 0.0
        if self.settings.upstox_access_token:
            try:
                quotes = self.feed_router.upstox.fetch_market_quote([instrument_token])
                for q in quotes.values():
                    lp = float(
                        q.get("last_price")
                        or (q.get("live_ohlc") or {}).get("close")
                        or (q.get("prev_ohlc") or {}).get("close")
                        or (q.get("ohlc") or {}).get("close")
                        or 0.0
                    )
                    if lp > 0:
                        ref_price = lp
                        break
            except Exception:
                ref_price = 0.0
        if ref_price <= 0:
            df = self.storage.load_bars(instrument_token, limit=1)
            if not df.empty:
                ref_price = float(df["close"].iloc[-1])

        if ref_price <= 0 and order_type == "SL-M" and trigger_price > 0:
            ref_price = float(trigger_price)
        if ref_price <= 0:
            raise ValueError(f"Cannot verify order value: no reference price available for {instrument_token}")
        return float(ref_price * quantity)

    def place_algo_order(
        self,
        req: AlgoOrderRequest,
        planned_stop_loss: float | None = None,
        planned_target: float | None = None,
    ) -> dict[str, Any]:
        """Validate, risk-cap, and dry-run or execute an Upstox V3 order."""
        token = req.instrument_token.strip()
        if not token:
            raise ValueError("instrument_token must not be empty")
        _assert_upstox_tradeable(token)
        if req.disclosed_quantity > req.quantity:
            raise ValueError("disclosed_quantity cannot exceed quantity")
        if req.order_type in ("MARKET", "SL-M") and req.price > 0:
            raise ValueError(f"price must be 0 for {req.order_type} orders")
        if req.order_type in ("LIMIT", "SL") and req.price <= 0:
            raise ValueError(f"price > 0 is required for {req.order_type} orders")
        if req.order_type in ("SL", "SL-M") and req.trigger_price <= 0:
            raise ValueError(f"trigger_price > 0 is required for {req.order_type} orders")

        est_value = self._estimate_order_value(
            token, req.quantity, req.order_type, req.price, req.trigger_price
        )
        if est_value > self.settings.algo_max_order_value_inr:
            raise ValueError(
                f"Estimated order value ₹{est_value:,.2f} exceeds ALGO_MAX_ORDER_VALUE_INR (₹{self.settings.algo_max_order_value_inr:,.2f})"
            )

        payload = {
            "quantity": int(req.quantity),
            "product": req.product,
            "validity": req.validity,
            "price": float(req.price),
            "tag": req.tag,
            "instrument_token": token,
            "order_type": req.order_type,
            "transaction_type": req.transaction_type,
            "disclosed_quantity": int(req.disclosed_quantity),
            "trigger_price": float(req.trigger_price),
            "is_amo": bool(req.is_amo),
            "slice": bool(req.slice_order),
        }

        if req.dry_run:
            return {
                "mode": "DRY_RUN",
                "executed": False,
                "algo_live_trading": self.settings.algo_live_trading,
                "trading_halted": self.runtime_trading_halted,
                "estimated_value_inr": round(est_value, 2),
                "payload": payload,
            }

        self._assert_trading_not_halted()
        if not self.settings.algo_live_trading or not req.confirm_live:
            raise ValueError("Live trading blocked: requires ALGO_LIVE_TRADING=true and confirm_live=true")

        # Claim the idempotency key BEFORE contacting the broker so a retried or double-clicked request
        # can never produce a second live order, even if the first broker call timed out ambiguously.
        idem_key = req.idempotency_key or f"auto-{uuid.uuid4().hex}"
        audit = self.storage.reserve_algo_order(idem_key, payload, planned_stop_loss, planned_target)
        try:
            broker_resp = self.feed_router.upstox.place_order_v3(payload)
        except Exception as exc:
            self.storage.finalize_algo_order(audit["id"], "FAILED", {"error": str(exc)})
            raise
        self.storage.finalize_algo_order(audit["id"], "SUBMITTED", broker_resp)
        return {
            "mode": "LIVE",
            "executed": True,
            "idempotency_key": idem_key,
            "audit_id": audit["id"],
            "estimated_value_inr": round(est_value, 2),
            "payload": payload,
            "broker_response": broker_resp,
        }

    def _assert_trading_not_halted(self) -> None:
        if self.runtime_trading_halted:
            raise TradingHaltedError("Trading halted by kill switch; POST /algo/kill-switch {\"halted\": false} to resume")

    def set_trading_halted(self, halted: bool, cancel_open: bool = False) -> dict[str, Any]:
        """Engage or release the kill switch; when engaging, optionally cancel all working broker orders."""
        self.storage.set_runtime_flag(TRADING_HALTED_FLAG, "1" if halted else "0")
        cancelled: list[str] = []
        errors: dict[str, str] = {}
        if halted and cancel_open:
            try:
                order_ids = open_order_ids(self.feed_router.upstox.fetch_order_book())
            except Exception as exc:
                order_ids = []
                errors["order_book"] = str(exc)
            for oid in order_ids:
                try:
                    self.feed_router.upstox.cancel_order_v3(oid)
                    cancelled.append(oid)
                except Exception as exc:
                    errors[oid] = str(exc)
        logger.warning("Kill switch set: trading_halted=%s cancel_open=%s cancelled=%s", halted, cancel_open, cancelled)
        return {"trading_halted": halted, "cancelled_order_ids": cancelled, "cancel_errors": errors}

    def cancel_algo_order(self, order_id: str, confirm_live: bool = False) -> dict[str, Any]:
        """Cancel an open Upstox V3 order when live trading kill-switch is enabled."""
        if not self.settings.algo_live_trading or not confirm_live:
            raise ValueError("Live order cancellation blocked: requires ALGO_LIVE_TRADING=true and confirm_live=true")
        return self.feed_router.upstox.cancel_order_v3(order_id)

    def execute_decision_order(self, req: ExecuteDecisionRequest) -> dict[str, Any]:
        """Convert a Decision Engine signal into an auto-sized Upstox V3 order (dry-run by default)."""
        _assert_upstox_tradeable(req.symbol.strip())
        dec = self.make_decision(
            symbol=req.symbol, horizon=req.horizon, timeframe=req.timeframe, include_fno=True
        )
        action = str(dec.get("action", "HOLD"))
        if action == "HOLD":
            if req.dry_run:
                return {
                    "decision": dec,
                    "order": {
                        "mode": "SKIPPED_HOLD",
                        "executed": False,
                        "reason": f"Decision for {req.symbol} is HOLD; no order generated",
                    },
                }
            raise ValueError(f"Decision for {req.symbol} is HOLD; no order generated")

        tx_type = "BUY" if action in ("STRONG BUY", "BUY") else "SELL"
        entry = float(dec.get("entry_price") or 0.0)
        if entry <= 0:
            raise ValueError(f"Invalid entry_price for {req.symbol}")

        size_pct = float(dec.get("position_size_pct") or 0.0)
        if tx_type == "SELL" and size_pct <= 0:
            # Derive risk-gated intraday/exit allocation from confidence when long-only Kelly is 0%
            size_pct = min(float(dec.get("confidence_pct") or 0) * 0.25, self.settings.max_position_weight * 100.0)
        if size_pct <= 0:
            raise ValueError(f"Position size is 0% for {req.symbol} ({action}); no order generated")

        alloc_inr = min(req.capital_inr * (size_pct / 100.0), self.settings.algo_max_order_value_inr)
        qty = int(alloc_inr // entry)
        if qty < 1:
            raise ValueError(
                f"Computed quantity < 1 share (alloc ₹{alloc_inr:,.2f} < entry ₹{entry:,.2f})"
            )

        warnings: list[str] = []
        if tx_type == "SELL" and req.product == "D":
            warnings.extend(self._check_delivery_sell(req.symbol, qty, strict=not req.dry_run))

        order_req = AlgoOrderRequest(
            instrument_token=req.symbol,
            transaction_type=tx_type,
            quantity=qty,
            order_type=req.order_type,
            product=req.product,
            price=entry if req.order_type == "LIMIT" else 0.0,
            dry_run=req.dry_run,
            confirm_live=req.confirm_live,
            idempotency_key=req.idempotency_key,
        )
        order_res = self.place_algo_order(
            order_req, planned_stop_loss=dec.get("stop_loss"), planned_target=dec.get("target_price")
        )
        return {
            "decision": dec,
            "order": order_res,
            "planned_stop_loss": dec.get("stop_loss"),
            "planned_target": dec.get("target_price"),
            "bracket_warning": BRACKET_WARNING,
            "warnings": warnings,
        }

    def _check_delivery_sell(self, instrument_token: str, qty: int, strict: bool) -> list[str]:
        """Block product-D sells larger than held shares (no naked delivery shorts).

        Live orders (`strict`) fail closed when holdings cannot be verified; dry-runs report a warning.
        """
        try:
            available = available_delivery_quantity(
                instrument_token,
                self.feed_router.upstox.fetch_holdings(),
                self.feed_router.upstox.fetch_positions(),
            )
        except Exception as exc:
            if strict:
                raise ValueError(f"Cannot verify holdings for delivery SELL of {instrument_token}: {exc}") from exc
            return [f"Holdings unverified ({exc}); a live delivery SELL would be blocked until they can be checked"]
        if qty > available:
            raise ValueError(
                f"Naked delivery short blocked: SELL {qty} {instrument_token} on product D exceeds held quantity {available}"
            )
        return []
