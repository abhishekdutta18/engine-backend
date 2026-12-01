"""Listed-equity capital-gains rates for the tax-lot ledger (spec Sections 9 and 12).

Rates are dated config, never literals in the maths. They are the statutory rates for listed
equity with STT paid (Income-tax Act s.111A STCG, s.112A LTCG) plus health-and-education cess.
Surcharge depends on the account holder's total income and is not modelled.

VERIFY BEFORE LIVE: rates here were checked through FY 2025-26. Sales in a later financial year
are flagged `rates_unverified` until a newer schedule is added below.
"""

from __future__ import annotations

from datetime import date

# (effective from, STCG rate, LTCG rate). Finance (No. 2) Act 2024 changed both from 23 Jul 2024.
RATE_SCHEDULE: tuple[tuple[date, float, float], ...] = (
    (date(2018, 4, 1), 0.15, 0.10),
    (date(2024, 7, 23), 0.20, 0.125),
)
# (first financial year, annual LTCG exemption in rupees). FY is identified by its starting year.
LTCG_EXEMPTION_SCHEDULE: tuple[tuple[int, float], ...] = (
    (2018, 100_000.0),
    (2024, 125_000.0),
)
CESS = 0.04
VERIFIED_THROUGH_FY = 2025  # FY 2025-26

LONG_TERM_MONTHS = 12  # listed equity: long-term when held MORE than 12 months
DEFERRAL_WINDOW_DAYS = 30  # lots this close to turning long-term carry the STCG-LTCG gap as a penalty
