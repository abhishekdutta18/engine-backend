"""Black-Scholes-Merton Greeks and Upstox Option Chain quantitative analytics."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import norm


def black_scholes_greeks(
    spot: float,
    strike: float,
    t_years: float,
    r: float = 0.065,
    sigma: float = 0.15,
    option_type: str = "CE",
) -> dict[str, float]:
    """Compute Black-Scholes price and analytical Greeks for European options."""
    s = max(float(spot), 1e-6)
    k = max(float(strike), 1e-6)
    t = max(float(t_years), 1e-5)
    vol = max(float(sigma), 1e-4)

    sqrt_t = float(np.sqrt(t))
    d1 = (np.log(s / k) + (r + 0.5 * vol**2) * t) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t
    pdf_d1 = float(norm.pdf(d1))
    disc = float(np.exp(-r * t))

    is_call = option_type.upper() in ("CE", "CALL", "C")
    if is_call:
        price = float(s * norm.cdf(d1) - k * disc * norm.cdf(d2))
        delta = float(norm.cdf(d1))
        theta = float((-(s * pdf_d1 * vol) / (2.0 * sqrt_t) - r * k * disc * norm.cdf(d2)) / 365.0)
    else:
        price = float(k * disc * norm.cdf(-d2) - s * norm.cdf(-d1))
        delta = float(norm.cdf(d1) - 1.0)
        theta = float((-(s * pdf_d1 * vol) / (2.0 * sqrt_t) + r * k * disc * norm.cdf(-d2)) / 365.0)

    gamma = float(pdf_d1 / (s * vol * sqrt_t))
    vega = float((s * pdf_d1 * sqrt_t) / 100.0)  # per 1% IV move
    return {
        "price": price,
        "delta": delta,
        "gamma": gamma,
        "theta": theta,
        "vega": vega,
    }


def analyze_option_chain(chain_rows: list[dict[str, Any]], window_strikes: int = 10) -> dict[str, Any]:
    """Compute PCR, Max Pain, ATM straddle implied move, and strike-level analytics."""
    if not chain_rows:
        raise ValueError("Option chain is empty")

    spot = float(chain_rows[0].get("underlying_spot_price") or 0.0)
    strikes: list[float] = []
    ce_oi_list: list[float] = []
    pe_oi_list: list[float] = []
    total_ce_oi = 0.0
    total_pe_oi = 0.0
    total_ce_vol = 0.0
    total_pe_vol = 0.0

    parsed_rows: list[dict[str, Any]] = []
    for row in chain_rows:
        strike = float(row.get("strike_price") or 0.0)
        ce = row.get("call_options") or {}
        pe = row.get("put_options") or {}
        ce_md = ce.get("market_data") or {}
        pe_md = pe.get("market_data") or {}
        ce_gk = ce.get("option_greeks") or {}
        pe_gk = pe.get("option_greeks") or {}

        ce_oi = float(ce_md.get("oi") or 0.0)
        pe_oi = float(pe_md.get("oi") or 0.0)
        ce_vol = float(ce_md.get("volume") or 0.0)
        pe_vol = float(pe_md.get("volume") or 0.0)
        ce_ltp = float(ce_md.get("ltp") or 0.0)
        pe_ltp = float(pe_md.get("ltp") or 0.0)

        total_ce_oi += ce_oi
        total_pe_oi += pe_oi
        total_ce_vol += ce_vol
        total_pe_vol += pe_vol

        strikes.append(strike)
        ce_oi_list.append(ce_oi)
        pe_oi_list.append(pe_oi)

        parsed_rows.append(
            {
                "strike": strike,
                "ce_instrument_key": ce.get("instrument_key"),
                "pe_instrument_key": pe.get("instrument_key"),
                "ce_ltp": ce_ltp,
                "ce_oi": ce_oi,
                "ce_iv": float(ce_gk.get("iv") or 0.0),
                "ce_delta": float(ce_gk.get("delta") or 0.0),
                "pe_ltp": pe_ltp,
                "pe_oi": pe_oi,
                "pe_iv": float(pe_gk.get("iv") or 0.0),
                "pe_delta": float(pe_gk.get("delta") or 0.0),
            }
        )

    parsed_rows.sort(key=lambda r: r["strike"])
    k_arr = np.asarray(strikes, dtype=float)
    ce_arr = np.asarray(ce_oi_list, dtype=float)
    pe_arr = np.asarray(pe_oi_list, dtype=float)

    # Max Pain: strike K minimizing total option buyer payout at expiry
    pains = [
        float(np.sum(ce_arr * np.maximum(k - k_arr, 0.0) + pe_arr * np.maximum(k_arr - k, 0.0)))
        for k in k_arr
    ]
    max_pain = float(k_arr[int(np.argmin(pains))])

    # ATM strike & straddle implied move
    atm_idx = min(range(len(parsed_rows)), key=lambda i: abs(parsed_rows[i]["strike"] - spot))
    atm_row = parsed_rows[atm_idx]
    straddle = atm_row["ce_ltp"] + atm_row["pe_ltp"]
    implied_move_pct = float(straddle / spot) if spot > 0 else 0.0

    lo = max(0, atm_idx - window_strikes)
    hi = min(len(parsed_rows), atm_idx + window_strikes + 1)

    return {
        "spot": spot,
        "expiry": str(chain_rows[0].get("expiry") or ""),
        "pcr_oi": float(total_pe_oi / max(total_ce_oi, 1.0)),
        "pcr_volume": float(total_pe_vol / max(total_ce_vol, 1.0)),
        "max_pain": max_pain,
        "atm_strike": atm_row["strike"],
        "atm_straddle": float(straddle),
        "atm_implied_move_pct": implied_move_pct,
        "strikes": parsed_rows[lo:hi],
    }
