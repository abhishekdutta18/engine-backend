"""FIFO tax-lot ledger for delivery holdings (spec Section 9).

Selling q shares consumes lots oldest-first, as demat sales are matched for capital gains. The
tax of a sale is incremental: tax(this FY's realised gains + this sale) - tax(realised so far),
so the annual LTCG exemption, loss set-off and "a loss is worth only what it offsets this year"
all fall out of one function, `fy_tax`.

The ledger is immutable: `apply_sale` and `add_lot` return new ledgers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta

from app.tax.config import (
    CESS,
    DEFERRAL_WINDOW_DAYS,
    LONG_TERM_MONTHS,
    LTCG_EXEMPTION_SCHEDULE,
    RATE_SCHEDULE,
    VERIFIED_THROUGH_FY,
)


@dataclass(frozen=True)
class TaxRates:
    stcg: float
    ltcg: float
    ltcg_exemption: float
    cess: float


@dataclass(frozen=True)
class TaxLot:
    symbol: str
    qty: int
    cost: float  # per share, including buy-side charges that form part of the cost of acquisition
    acquired: date

    def __post_init__(self) -> None:
        if self.qty <= 0:
            raise ValueError(f"{self.symbol}: lot quantity must be positive")
        if not math.isfinite(self.cost) or self.cost < 0:
            raise ValueError(f"{self.symbol}: lot cost must be finite and >= 0")


@dataclass(frozen=True)
class FyRealised:
    """Net gains already realised in the current financial year (negative = net loss)."""

    st: float = 0.0
    lt: float = 0.0


@dataclass(frozen=True)
class ConsumedLot:
    qty: int
    cost: float
    acquired: date
    gain: float
    long_term: bool


@dataclass(frozen=True)
class SaleTax:
    consumed: tuple[ConsumedLot, ...]
    st_gain: float
    lt_gain: float
    tax: float  # incremental tax for this financial year; negative when the loss offsets gains
    deferral_penalty: float  # extra cost for selling lots about to turn long-term
    rates_unverified: bool

    @property
    def total_cost(self) -> float:
        return self.tax + self.deferral_penalty


def financial_year(d: date) -> int:
    """Indian FY (April-March), identified by its starting calendar year."""
    return d.year if d.month >= 4 else d.year - 1


def _add_months(d: date, months: int) -> date:
    years, month0 = divmod(d.month - 1 + months, 12)
    year, month = d.year + years, month0 + 1
    next_month = date(year + month // 12, month % 12 + 1, 1)
    return date(year, month, min(d.day, (next_month - timedelta(days=1)).day))


def long_term_from(acquired: date) -> date:
    """First sale date on which the lot counts as long-term (held more than 12 months)."""
    return _add_months(acquired, LONG_TERM_MONTHS) + timedelta(days=1)


def is_long_term(acquired: date, sold: date) -> bool:
    return sold >= long_term_from(acquired)


def rates_for(sale_date: date) -> TaxRates:
    stcg = ltcg = None
    for start, st, lt in RATE_SCHEDULE:
        if sale_date >= start:
            stcg, ltcg = st, lt
    if stcg is None or ltcg is None:
        raise ValueError(f"no capital-gains rates configured for {sale_date}")
    fy = financial_year(sale_date)
    exemption = next((ex for first_fy, ex in reversed(LTCG_EXEMPTION_SCHEDULE) if fy >= first_fy), 0.0)
    return TaxRates(stcg=stcg, ltcg=ltcg, ltcg_exemption=exemption, cess=CESS)


def fy_tax(realised: FyRealised, rates: TaxRates) -> float:
    """Tax on a financial year's net gains.

    Short-term losses offset short-term gains (already netted in `st`) and then long-term gains;
    long-term losses offset only long-term gains. The exemption applies after set-off.
    Prior-year carried-forward losses are not modelled.
    """
    st, lt = realised.st, realised.lt
    if st < 0 and lt > 0:
        lt, st = max(lt + st, 0.0), 0.0
    taxable_st = max(st, 0.0)
    taxable_lt = max(lt - rates.ltcg_exemption, 0.0)
    return (taxable_st * rates.stcg + taxable_lt * rates.ltcg) * (1.0 + rates.cess)


class TaxLedger:
    """Open delivery lots per symbol, oldest first."""

    def __init__(self, lots: dict[str, tuple[TaxLot, ...]]) -> None:
        self._lots = dict(lots)

    @classmethod
    def from_lots(cls, lots: list[TaxLot] | tuple[TaxLot, ...]) -> TaxLedger:
        by_symbol: dict[str, list[TaxLot]] = {}
        for lot in lots:
            by_symbol.setdefault(lot.symbol, []).append(lot)
        return cls({sym: tuple(sorted(ls, key=lambda lot: lot.acquired)) for sym, ls in by_symbol.items()})

    def lots(self, symbol: str) -> tuple[TaxLot, ...]:
        return self._lots.get(symbol, ())

    def quantity(self, symbol: str) -> int:
        return sum(lot.qty for lot in self.lots(symbol))

    def add_lot(self, lot: TaxLot) -> TaxLedger:
        return TaxLedger.from_lots([*self._all(), lot])

    def _all(self) -> list[TaxLot]:
        return [lot for lots in self._lots.values() for lot in lots]

    def _consume(self, symbol: str, qty: int) -> tuple[list[tuple[TaxLot, int]], tuple[TaxLot, ...]]:
        """FIFO split into (lot, qty taken) pairs and the lots left over."""
        if qty <= 0:
            raise ValueError("sale quantity must be positive")
        held = self.quantity(symbol)
        if qty > held:
            raise ValueError(f"{symbol}: cannot sell {qty}, ledger holds {held}")
        taken, remaining, left = [], qty, []
        for lot in self.lots(symbol):
            take = min(lot.qty, remaining)
            if take:
                taken.append((lot, take))
                remaining -= take
            if lot.qty > take:
                left.append(TaxLot(lot.symbol, lot.qty - take, lot.cost, lot.acquired))
        return taken, tuple(left)

    def apply_sale(self, symbol: str, qty: int) -> TaxLedger:
        _, left = self._consume(symbol, qty)
        lots = {**self._lots, symbol: left}
        return TaxLedger({s: ls for s, ls in lots.items() if ls})

    def sale_tax(self, symbol: str, qty: int, price: float, sale_date: date,
                 fy: FyRealised = FyRealised()) -> SaleTax:
        """Exact FIFO tax of selling `qty` at `price` on `sale_date`, given this FY's realised gains."""
        if not math.isfinite(price) or price <= 0:
            raise ValueError("sale price must be finite and positive")
        rates = rates_for(sale_date)
        taken, _ = self._consume(symbol, qty)
        consumed = tuple(
            ConsumedLot(q, lot.cost, lot.acquired, (price - lot.cost) * q, is_long_term(lot.acquired, sale_date))
            for lot, q in taken
        )
        st_gain = sum(c.gain for c in consumed if not c.long_term)
        lt_gain = sum(c.gain for c in consumed if c.long_term)
        after = FyRealised(st=fy.st + st_gain, lt=fy.lt + lt_gain)
        tax = fy_tax(after, rates) - fy_tax(fy, rates)
        return SaleTax(consumed, st_gain, lt_gain, tax, _deferral_penalty(consumed, sale_date, rates),
                       financial_year(sale_date) > VERIFIED_THROUGH_FY)

    def marginal_rate(self, symbol: str, price: float, sale_date: date, fy: FyRealised = FyRealised()) -> float:
        """Tax cost per rupee of sale value for the first lot that would be sold: the linear
        TaxCost slope used inside the convex solve (the rounding stage uses `sale_tax`)."""
        lots = self.lots(symbol)
        if not lots:
            return 0.0
        first = lots[0]
        result = self.sale_tax(symbol, first.qty, price, sale_date, fy)
        return result.total_cost / (first.qty * price)


def _deferral_penalty(consumed: tuple[ConsumedLot, ...], sale_date: date, rates: TaxRates) -> float:
    window = timedelta(days=DEFERRAL_WINDOW_DAYS)
    gap = (rates.stcg - rates.ltcg) * (1.0 + rates.cess)
    return sum(
        gap * c.gain
        for c in consumed
        if not c.long_term and c.gain > 0 and long_term_from(c.acquired) - sale_date <= window
    )
