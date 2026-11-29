"""Autonomous paper-trading cycle and budgeted Stock + F&O portfolio construction."""

from __future__ import annotations

from typing import Any

from app.data.crypto_feed import fetch_deribit_atm_option
from app.data.timeframes import instrument_currency
from app.engine.base import EngineState
from app.engine.constants import NON_ENTRY_ACTIONS, NSE_OPTION_SL_FRACTION, NSE_OPTION_TARGET_MULTIPLE
from app.schemas import AutopilotPortfolioRequest, AutopilotRunRequest, OptimizeRequest, ScreenRequest


class AutopilotMixin(EngineState):
    """Autonomous paper-trading cycle and budgeted Stock + F&O portfolio construction."""

    def _autopilot_symbols(self, market: str, symbols: list[str] | None) -> list[str]:
        if symbols:
            return symbols
        crypto = list(self.settings.crypto_ws_symbols) or ["BTC-USD", "ETH-USD", "SOL-USD"]
        if market == "crypto":
            return crypto
        nse = self._default_watchlist()
        if market == "all":
            return nse + [c for c in crypto if c not in nse]
        return nse

    def run_autopilot_cycle(self, req: AutopilotRunRequest) -> dict[str, Any]:
        """Reconcile open trades, scan NSE/Crypto watchlist, and open non-duplicate directional paper trades."""
        rec = self.reconcile_paper_trades()
        open_pairs = {(t["symbol"], t["timeframe"]) for t in self.storage.list_paper_trades(status="OPEN", limit=200)}
        target_syms = self._autopilot_symbols(req.market, req.symbols)
        scan = self.screen_universe(
            ScreenRequest(symbols=target_syms, horizon=req.horizon, timeframe=req.timeframe, top_n=20)
        )
        opened: list[dict[str, Any]] = []
        for row in scan.get("results", []):
            act = str(row.get("action", "HOLD"))
            if act == "HOLD" or (row["symbol"], req.timeframe) in open_pairs:
                continue
            size_pct = float(row.get("position_size_pct") or 0.0)
            if size_pct <= 0 and act in ("SELL", "REDUCE"):
                size_pct = min(float(row.get("confidence_pct") or 0) * 0.25, self.settings.max_position_weight * 100.0)
            if size_pct <= 0:
                continue
            alloc_inr = req.budget_inr * (size_pct / 100.0)
            trade = self.storage.log_paper_trade(
                symbol=row["symbol"],
                timeframe=req.timeframe,
                horizon=req.horizon,
                action=act,
                entry_price=row["entry_price"],
                stop_loss=row["stop_loss"],
                target_price=row["target_price"],
                position_size_pct=size_pct,
                confidence_pct=row["confidence_pct"],
                z_score=row["z_score"],
                notes=f"autopilot|alloc_inr={alloc_inr:.2f}",
                currency=instrument_currency(row["symbol"]),
            )
            opened.append(trade)
            open_pairs.add((row["symbol"], req.timeframe))

        journal = self.get_paper_journal()
        return {
            "timeframe": req.timeframe,
            "horizon": req.horizon,
            "market": req.market,
            "budget_inr": req.budget_inr,
            "reconciled_now": rec.get("reconciled_now", 0),
            "opened_now": len(opened),
            "opened_trades": opened,
            "signals": [
                {"symbol": r["symbol"], "action": r["action"], "z_score": r["z_score"]}
                for r in scan.get("results", [])
            ],
            "journal_summary": journal["summary"],
        }

    def build_autonomous_portfolio(self, req: AutopilotPortfolioRequest) -> dict[str, Any]:
        """Autonomously allocate a set budget across optimized Stocks/Crypto + F&O/Crypto option legs."""
        if req.symbols:
            eq_syms = req.symbols
        elif req.market == "crypto":
            eq_syms = list(self.settings.crypto_ws_symbols) or ["BTC-USD", "ETH-USD", "SOL-USD"]
        elif req.market == "all":
            eq_syms = [s for s in self._default_watchlist() if not s.startswith("NSE_INDEX|")] + list(self.settings.crypto_ws_symbols)
        else:
            eq_syms = [s for s in self._default_watchlist() if not s.startswith("NSE_INDEX|")]
        if len(eq_syms) < 2:
            eq_syms = ["NSE_EQ|INE002A01018", "NSE_EQ|INE467B01029", "NSE_EQ|INE040A01034", "NSE_EQ|INE009A01021"]

        eq_budget = round(req.budget_inr * req.equity_split, 2)
        fno_budget = round(req.budget_inr - eq_budget, 2)
        open_pairs = {(t["symbol"], t["timeframe"]) for t in self.storage.list_paper_trades(status="OPEN", limit=200)}

        equity_legs = self._build_equity_legs(req, eq_syms, eq_budget, open_pairs) if eq_budget > 0 else []

        fno_legs: list[dict[str, Any]] = []
        notes: list[str] = []
        if fno_budget > 0:
            sleeves = [m for m in ("crypto", "nse") if req.market in (m, "all")]
            sleeve_budget = fno_budget / max(len(sleeves), 1)
            for sleeve in sleeves:
                builder = self._build_crypto_option_leg if sleeve == "crypto" else self._build_nse_option_leg
                try:
                    leg, note = builder(req, sleeve_budget, open_pairs)
                except Exception as exc:
                    leg, note = None, f"{sleeve.upper()} option sleeve skipped: {exc}"
                if leg is not None:
                    fno_legs.append(leg)
                if note:
                    notes.append(note)

        return {
            "budget_inr": req.budget_inr,
            "equity_budget_inr": eq_budget,
            "fno_budget_inr": fno_budget,
            "usd_inr_rate": self.settings.usd_inr_rate,
            "equity_allocated_inr": round(sum(l["allocated_inr"] for l in equity_legs), 2),
            "fno_allocated_inr": round(sum(l["allocated_inr"] for l in fno_legs), 2),
            "equity_legs": equity_legs,
            "fno_legs": fno_legs,
            "fno_note": " ".join(notes),
            "journal_summary": self.get_paper_journal()["summary"],
        }

    def _log_portfolio_trade(
        self,
        req: AutopilotPortfolioRequest,
        open_pairs: set[tuple[str, str]],
        symbol: str,
        action: str,
        entry: float,
        stop_loss: float,
        target: float,
        cost_inr: float,
        dec: dict[str, Any],
        tag: str,
        currency: str,
    ) -> None:
        if not req.log_paper_trades or (symbol, req.timeframe) in open_pairs:
            return
        self.storage.log_paper_trade(
            symbol=symbol,
            timeframe=req.timeframe,
            horizon=req.horizon,
            action=action,
            entry_price=entry,
            stop_loss=stop_loss,
            target_price=target,
            position_size_pct=round((cost_inr / req.budget_inr) * 100.0, 2),
            confidence_pct=dec["confidence_pct"],
            z_score=dec["z_score"],
            notes=f"{tag}|alloc_inr={cost_inr:.2f}",
            currency=currency,
        )
        open_pairs.add((symbol, req.timeframe))

    def _build_equity_legs(
        self,
        req: AutopilotPortfolioRequest,
        symbols: list[str],
        budget_inr: float,
        open_pairs: set[tuple[str, str]],
    ) -> list[dict[str, Any]]:
        """Size BUY-only stock/crypto legs from optimizer weights; USD prices are converted to INR."""
        opt = self.optimize(
            OptimizeRequest(symbols=symbols, horizon=req.horizon, timeframe=req.timeframe, use_timesfm=True)
        )
        legs: list[dict[str, Any]] = []
        for sym, w in (opt.get("weights") or {}).items():
            w_val = float(w)
            if w_val <= 0.01:
                continue
            dec = self.make_decision(symbol=sym, horizon=req.horizon, timeframe=req.timeframe, include_fno=False)
            if str(dec["action"]) in NON_ENTRY_ACTIONS:
                continue
            currency = instrument_currency(sym)
            entry = float(dec["entry_price"])
            entry_inr = self._to_inr(entry, currency)
            alloc_inr = budget_inr * w_val
            if entry_inr <= 0:
                continue
            qty: float = round(alloc_inr / entry_inr, 6) if currency == "USD" else int(alloc_inr // entry_inr)
            if qty <= 0:
                continue
            cost_inr = round(qty * entry_inr, 2)
            legs.append(
                {
                    "symbol": sym,
                    "weight": round(w_val, 4),
                    "quantity": qty,
                    "currency": currency,
                    "entry_price": entry,
                    "stop_loss": dec["stop_loss"],
                    "target_price": dec["target_price"],
                    "allocated_inr": cost_inr,
                    "action": dec["action"],
                }
            )
            self._log_portfolio_trade(
                req, open_pairs, sym, str(dec["action"]), entry, dec["stop_loss"], dec["target_price"],
                cost_inr, dec, "portfolio_eq", currency,
            )
        return legs

    def _build_crypto_option_leg(
        self, req: AutopilotPortfolioRequest, budget_inr: float, open_pairs: set[tuple[str, str]]
    ) -> tuple[dict[str, Any] | None, str]:
        """Buy whole units of the ATM Deribit BTC option (USD premium converted to INR)."""
        dec = self.make_decision(symbol="BTC-USD", horizon=req.horizon, timeframe=req.timeframe, include_fno=False)
        if str(dec["action"]) == "HOLD":
            return None, "Crypto option sleeve skipped: BTC decision is HOLD."
        bias = "CE" if float(dec.get("z_score") or 0.0) >= 0 else "PE"
        opt = fetch_deribit_atm_option("BTC", bias=bias)
        if not opt or opt["premium"] <= 0:
            return None, "Crypto option sleeve skipped: no live Deribit ATM premium."
        premium_inr = self._to_inr(opt["premium"], "USD")
        units = int(budget_inr // premium_inr)
        if units < 1:
            return None, f"Crypto option sleeve skipped: budget ₹{budget_inr:,.0f} < 1 contract (₹{premium_inr:,.0f})."
        cost_inr = round(units * premium_inr, 2)
        leg = {**opt, "currency": "USD", "units": units, "allocated_inr": cost_inr}
        self._log_portfolio_trade(
            req, open_pairs, opt["instrument"], f"BUY {bias}", opt["premium"],
            round(opt["premium"] * NSE_OPTION_SL_FRACTION, 2), round(opt["premium"] * NSE_OPTION_TARGET_MULTIPLE, 2),
            cost_inr, dec, "portfolio_crypto_opt", "USD",
        )
        return leg, ""

    def _build_nse_option_leg(
        self, req: AutopilotPortfolioRequest, budget_inr: float, open_pairs: set[tuple[str, str]]
    ) -> tuple[dict[str, Any] | None, str]:
        """Buy whole lots of the ATM NSE option, keyed by its real Upstox instrument_key."""
        dec = self.make_decision(symbol=req.fno_underlying, horizon=req.horizon, timeframe=req.timeframe, include_fno=True)
        if str(dec["action"]) == "HOLD":
            return None, "NSE F&O sleeve skipped: underlying decision is HOLD."
        chain = self.get_option_chain(req.fno_underlying, window_strikes=3)
        atm_strike = float(chain["atm_strike"])
        strikes = chain.get("strikes") or []
        atm_row = next((r for r in strikes if float(r["strike"]) == atm_strike), None)
        if atm_row is None:
            return None, "NSE F&O sleeve skipped: ATM strike missing from chain."
        bias = "CE" if float(dec.get("z_score") or 0.0) >= 0 else "PE"
        side = bias.lower()
        opt_px = float(atm_row[f"{side}_ltp"])
        inst_key = atm_row.get(f"{side}_instrument_key")
        if opt_px <= 0:
            return None, "NSE F&O sleeve skipped: ATM option premium is 0 outside market hours."
        if not inst_key:
            return None, "NSE F&O sleeve skipped: option instrument_key missing from chain payload."
        lot_size = self.feed_router.upstox.fetch_option_lot_size(req.fno_underlying, str(chain.get("expiry", "")), inst_key)
        if not lot_size:
            return None, f"NSE F&O sleeve skipped: lot size unavailable for {inst_key}."
        lot_cost = opt_px * lot_size
        lots = int(budget_inr // lot_cost)
        if lots < 1:
            return None, f"NSE F&O sleeve skipped: budget ₹{budget_inr:,.0f} < 1 lot (₹{lot_cost:,.0f} = {lot_size} x ₹{opt_px:,.2f})."
        units = lots * lot_size
        cost_inr = round(units * opt_px, 2)
        leg = {
            "instrument": inst_key,
            "instrument_key": inst_key,
            "label": f"{req.fno_underlying}:{int(atm_strike)}{bias}:{chain.get('expiry', '')}",
            "currency": "INR",
            "option_type": bias,
            "strike": atm_strike,
            "expiry": chain.get("expiry"),
            "premium": opt_px,
            "lot_size": lot_size,
            "lots": lots,
            "units": units,
            "allocated_inr": cost_inr,
            "delta": atm_row[f"{side}_delta"],
            "iv": atm_row[f"{side}_iv"],
            "pcr_oi": chain.get("pcr_oi"),
            "max_pain": chain.get("max_pain"),
        }
        self._log_portfolio_trade(
            req, open_pairs, inst_key, f"BUY {bias}", opt_px,
            round(opt_px * NSE_OPTION_SL_FRACTION, 2), round(opt_px * NSE_OPTION_TARGET_MULTIPLE, 2),
            cost_inr, dec, "portfolio_fno", "INR",
        )
        return leg, ""
