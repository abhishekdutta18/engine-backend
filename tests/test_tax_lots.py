"""Delivery tax-lot ledger (spec Section 9): FIFO matching, STCG/LTCG split, set-off, exemption,
LTCG-boundary deferral and the marginal rate handed to the optimizer."""

from __future__ import annotations

from datetime import date

import pytest

from app.tax.lots import FyRealised, TaxLedger, TaxLot, fy_tax, is_long_term, rates_for

POST_2024 = rates_for(date(2025, 6, 1))  # STCG 20%, LTCG 12.5% above 1.25L, plus 4% cess


def test_holding_must_exceed_twelve_months_to_be_long_term() -> None:
    assert not is_long_term(date(2025, 1, 1), date(2026, 1, 1))  # exactly 12 months: short-term
    assert is_long_term(date(2025, 1, 1), date(2026, 1, 2))
    assert not is_long_term(date(2024, 2, 29), date(2025, 2, 28))  # leap-day anniversary


def test_rate_schedule_switches_on_23_july_2024() -> None:
    before, after = rates_for(date(2024, 7, 22)), rates_for(date(2024, 7, 23))
    assert (before.stcg, before.ltcg) == (0.15, 0.10)
    assert (after.stcg, after.ltcg) == (0.20, 0.125)
    assert after.ltcg_exemption == 125_000


def test_fy_tax_applies_set_off_rules_and_exemption() -> None:
    cess = 1 + POST_2024.cess
    # gains only: LTCG above the exemption is taxed
    assert fy_tax(FyRealised(st=100_000, lt=225_000), POST_2024) == pytest.approx(
        (100_000 * 0.20 + 100_000 * 0.125) * cess)
    # short-term loss offsets long-term gain
    assert fy_tax(FyRealised(st=-50_000, lt=225_000), POST_2024) == pytest.approx(50_000 * 0.125 * cess)
    # long-term loss never offsets short-term gain
    assert fy_tax(FyRealised(st=100_000, lt=-80_000), POST_2024) == pytest.approx(100_000 * 0.20 * cess)


def _ledger() -> TaxLedger:
    return TaxLedger.from_lots([
        TaxLot("INFY", 10, 1_000.0, date(2024, 1, 10)),   # long-term by mid-2025
        TaxLot("INFY", 10, 1_500.0, date(2025, 3, 1)),    # short-term in mid-2025
    ])


def test_sale_consumes_lots_fifo_and_splits_gain_by_holding_period() -> None:
    result = _ledger().sale_tax("INFY", 15, 2_000.0, date(2025, 6, 1))
    assert [(c.qty, c.long_term) for c in result.consumed] == [(10, True), (5, False)]
    assert result.lt_gain == pytest.approx(10 * 1_000.0)
    assert result.st_gain == pytest.approx(5 * 500.0)
    # LTCG of 10k sits inside the exemption; only the STCG is taxed
    assert result.tax == pytest.approx(5 * 500.0 * 0.20 * (1 + POST_2024.cess))


def test_sale_tax_is_incremental_to_gains_already_realised_this_year() -> None:
    used_exemption = FyRealised(st=0.0, lt=125_000.0)
    result = _ledger().sale_tax("INFY", 10, 2_000.0, date(2025, 6, 1), fy=used_exemption)
    assert result.tax == pytest.approx(10 * 1_000.0 * 0.125 * (1 + POST_2024.cess))


def test_a_loss_is_a_negative_cost_only_when_it_offsets_something_this_year() -> None:
    ledger = TaxLedger.from_lots([TaxLot("TCS", 10, 4_000.0, date(2025, 3, 1))])
    alone = ledger.sale_tax("TCS", 10, 3_000.0, date(2025, 6, 1))
    with_gains = ledger.sale_tax("TCS", 10, 3_000.0, date(2025, 6, 1), fy=FyRealised(st=50_000.0, lt=0.0))
    assert alone.tax == pytest.approx(0.0)
    assert with_gains.tax == pytest.approx(-10_000.0 * 0.20 * (1 + POST_2024.cess))


def test_lot_close_to_turning_long_term_carries_a_deferral_penalty() -> None:
    ledger = TaxLedger.from_lots([TaxLot("HDFC", 10, 1_000.0, date(2024, 7, 1))])
    near = ledger.sale_tax("HDFC", 10, 1_200.0, date(2025, 6, 20))   # 11 days before LT
    far = ledger.sale_tax("HDFC", 10, 1_200.0, date(2025, 4, 1))     # ~3 months before LT
    assert near.deferral_penalty == pytest.approx((0.20 - 0.125) * 2_000.0 * (1 + POST_2024.cess))
    assert far.deferral_penalty == 0.0


def test_cannot_sell_more_than_held() -> None:
    with pytest.raises(ValueError, match="holds 20"):
        _ledger().sale_tax("INFY", 21, 2_000.0, date(2025, 6, 1))


def test_apply_sale_returns_a_new_ledger_and_leaves_the_original_untouched() -> None:
    ledger = _ledger()
    after = ledger.apply_sale("INFY", 15)
    assert ledger.quantity("INFY") == 20
    assert after.quantity("INFY") == 5
    assert after.lots("INFY")[0].cost == 1_500.0


def test_marginal_rate_uses_the_first_lot_that_would_be_sold() -> None:
    rate = _ledger().marginal_rate("INFY", 2_000.0, date(2025, 6, 1))
    # first lot is long-term and inside the exemption: selling it costs nothing at the margin
    assert rate == pytest.approx(0.0)
    used = _ledger().marginal_rate("INFY", 2_000.0, date(2025, 6, 1), fy=FyRealised(st=0.0, lt=200_000.0))
    assert used == pytest.approx(10_000.0 * 0.125 * (1 + POST_2024.cess) / 20_000.0)


def test_sales_after_the_verified_fiscal_year_are_flagged() -> None:
    result = _ledger().sale_tax("INFY", 1, 2_000.0, date(2026, 6, 1))
    assert result.rates_unverified
    assert not _ledger().sale_tax("INFY", 1, 2_000.0, date(2025, 6, 1)).rates_unverified


def test_invalid_lots_are_rejected() -> None:
    with pytest.raises(ValueError):
        TaxLot("X", 0, 100.0, date(2025, 1, 1))
    with pytest.raises(ValueError):
        TaxLot("X", 5, -1.0, date(2025, 1, 1))
