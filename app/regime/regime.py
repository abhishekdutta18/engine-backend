"""Regime map: state -> delta corridor (spec Section 4).

The map sets the corridor, not weights. When a condition cannot be confirmed (for example VTS
is unknown) the regime falls through to UNDETERMINED instead of assuming the favourable case.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.regime.config import DEFAULT_STRESS_POLICY, STRESS_POLICIES
from app.regime.persistence import MEAN_REVERT, TREND

CORRIDORS: dict[str, tuple[float, float]] = {
    "broad_bull": (0.85, 1.15),
    "narrow_rally": (0.60, 0.85),
    "sideways_dispersion": (-0.10, 0.25),
    "undetermined": (0.40, 0.80),
    "stress_warning": (0.40, 0.80),  # collapse signal while the index holds its trend: warn, don't de-risk
}
COLLAPSE_CORRIDORS: dict[str, tuple[float, float]] = {
    "spec": (-0.30, 0.10),
    "trim": (0.20, 0.60),
    "trend_gated": (-0.30, 0.10),
}
STRESS_BREADTH = -0.4
BULL_BREADTH = 0.3
NARROW_BREADTH = -0.1
SIDEWAYS_BREADTH = 0.2


@dataclass(frozen=True)
class RegimeCall:
    name: str
    corridor: tuple[float, float]
    reasons: tuple[str, ...]


def _call(name: str, *reasons: str) -> RegimeCall:
    return RegimeCall(name=name, corridor=CORRIDORS[name], reasons=reasons)


def _stress_call(policy: str, index_trend_up: bool, reasons: tuple[str, ...]) -> RegimeCall:
    """Apply the stress-policy gate to a confirmed breadth collapse."""
    if policy == "trend_gated" and index_trend_up:
        return _call("stress_warning", *reasons, "index above EMA50: warning only (trend_gated)")
    return RegimeCall(name="breadth_collapse", corridor=COLLAPSE_CORRIDORS[policy],
                      reasons=(*reasons, f"stress_policy={policy}"))


def classify_regime(
    breadth: float,
    persistence: str,
    vts: float | None,
    rho_high: bool,
    rho_low: bool,
    dispersion_high: bool,
    index_trend_up: bool,
    stress_policy: str = DEFAULT_STRESS_POLICY,
) -> RegimeCall:
    """First matching rule wins, checked from most to least defensive.

    Correlation enters as flags relative to its own trailing distribution (rho_high / rho_low):
    the level of average pairwise correlation depends on universe size and composition, so an
    absolute threshold does not transfer between universes.

    stress_policy picks the corridor for a breadth collapse: "spec" always de-risks, "trim"
    de-risks mildly, "trend_gated" de-risks only when the index is also below its EMA50.
    """
    if stress_policy not in STRESS_POLICIES:
        raise ValueError(f"stress_policy must be one of {STRESS_POLICIES}, got {stress_policy!r}")
    if breadth < STRESS_BREADTH and vts is not None and vts < 0 and rho_high:
        reasons = (f"B={breadth:.2f}<{STRESS_BREADTH}", f"VTS={vts:.3f}<0", "correlation high vs trailing history")
        return _stress_call(stress_policy, index_trend_up, reasons)
    if breadth > BULL_BREADTH and persistence == TREND and vts is not None and vts > 0:
        return _call("broad_bull", f"B={breadth:.2f}>{BULL_BREADTH}", "persistence=TREND", f"VTS={vts:.3f}>0")
    if breadth < NARROW_BREADTH and index_trend_up and rho_low:
        return _call("narrow_rally", f"B={breadth:.2f}<{NARROW_BREADTH}", "index above trend", "correlation low")
    if abs(breadth) <= SIDEWAYS_BREADTH and persistence == MEAN_REVERT and dispersion_high:
        return _call("sideways_dispersion", f"|B|={abs(breadth):.2f}<={SIDEWAYS_BREADTH}",
                     "persistence=MEAN_REVERT", "dispersion high")
    return _call("undetermined", "no regime confirmed" if vts is not None else "no regime confirmed; VTS unknown")
