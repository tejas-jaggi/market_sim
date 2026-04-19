"""
demand_engine.py
================
Calibrated Demand Engine for the Reusable Bags Market Simulator.

All parameters are derived from real regression on the Online Retail dataset
(26,342 transactions, R² = 0.516).

Reference model:
    D(t) = 33,743 − 17,641 × Price + 203 × t + ε,  ε ~ N(0, 2386)
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Optional

# ─────────────────────────────────────────────
# Seasonal multipliers derived from monthly
# average weekly demand in the real dataset.
# Base demand = 7,121 units/week (mean).
# ─────────────────────────────────────────────
SEASONAL_MULTIPLIERS = {
    1:  0.536,   # January   — post-holiday slump
    2:  0.478,   # February  — lowest demand
    3:  0.958,   # March     — spring recovery
    4:  0.885,   # April     — steady spring
    5:  0.885,   # May       — steady spring
    6:  1.208,   # June      — summer peak
    7:  1.208,   # July      — summer peak
    8:  1.208,   # August    — summer peak
    9:  1.264,   # September — back-to-school
    10: 1.264,   # October   — autumn shopping
    11: 1.395,   # November  — pre-Christmas surge
    12: 0.513,   # December  — late-month slowdown
}


@dataclass
class DemandParams:
    """
    Holds demand-model parameters.  Shocks modify these at runtime —
    keeping them in one struct makes the shock engine clean and auditable.
    """
    a:     float = 33_743.0    # baseline intercept (market size)
    b:     float = -17_641.0   # price coefficient  (elasticity slope)
    c:     float = 203.0       # time trend
    sigma: float = 2_386.0     # weekly demand noise std-dev
    # supply / shock state
    cost_floor:  float = 0.80  # minimum viable unit cost  (£)
    shock_label: str   = "normal"

    def clone(self) -> "DemandParams":
        import copy
        return copy.deepcopy(self)


class DemandEngine:
    """
    Generates total market demand each week.

    Supports:
        • Linear baseline (from real-data OLS)
        • Seasonal multipliers (from monthly averages)
        • Plug-in DemandParams object for runtime shock injection
        • Optional log-demand mode (non-linear at extremes)
    """

    def __init__(
        self,
        params: Optional[DemandParams] = None,
        seed: int = 42,
        log_demand: bool = False,
    ):
        self.params = params or DemandParams()
        self.rng    = np.random.default_rng(seed)
        self.log_demand = log_demand

    # ── public API ──────────────────────────────────────────────────────

    def total_demand(
        self,
        avg_price: float,
        week: int,
        month: int,
    ) -> float:
        """
        Compute total market demand for one week.

        Parameters
        ----------
        avg_price : float  — market-average price across all sellers (£)
        week      : int    — simulation week index (0-based, drives trend)
        month     : int    — calendar month 1-12 (drives seasonality)

        Returns
        -------
        float  — demand in units (≥ 0)
        """
        p = self.params
        seasonal = SEASONAL_MULTIPLIERS.get(month, 1.0)
        noise    = self.rng.normal(0.0, p.sigma)

        if self.log_demand:
            # Log-linear: more realistic at price extremes
            # ln(D) = ln(a) + (b/a)*Price + (c/a)*t + ε/a
            log_base = np.log(max(p.a, 1.0))
            log_d    = log_base + (p.b / p.a) * avg_price + (p.c / p.a) * week
            raw      = np.exp(log_d) + noise / p.sigma * 500
        else:
            raw = p.a + p.b * avg_price + p.c * week + noise

        return float(max(0.0, raw * seasonal))

    def demand_at_price(self, price: float, week: int = 26, month: int = 6) -> float:
        """Deterministic demand (no noise) — used for calibration checks."""
        p = self.params
        seasonal = SEASONAL_MULTIPLIERS.get(month, 1.0)
        raw = p.a + p.b * price + p.c * week
        return float(max(0.0, raw * seasonal))

    def optimal_price(self, week: int = 26, month: int = 6) -> float:
        """
        Analytically solve for the monopoly revenue-maximising price
        (∂Revenue/∂p = 0  →  p* = (a + c*t) / (2 * |b|)).
        Useful as a sanity check and upper-bound benchmark.
        """
        p = self.params
        seasonal = SEASONAL_MULTIPLIERS.get(month, 1.0)
        # Revenue = p * D(p) = p*(a + b*p + c*t)*seasonal
        # dR/dp = (a + 2b*p + c*t)*seasonal = 0
        # p* = -(a + c*t) / (2b)
        numerator = -(p.a + p.c * week)
        denominator = 2 * p.b  # p.b is negative → denominator negative → p* positive
        p_star = numerator / denominator
        return float(max(p.cost_floor, p_star))

    # ── allocation ───────────────────────────────────────────────────────

    @staticmethod
    def allocate_demand(
        prices: np.ndarray,
        total_demand: float,
        alpha: float = 2.5,
    ) -> np.ndarray:
        """
        Logit demand-share model.

        share_i = exp(-α * p_i) / Σ exp(-α * p_j)

        α calibrated from data:  higher α → buyers more price sensitive.
        Returns units allocated to each seller (float array).
        """
        prices   = np.asarray(prices, dtype=float)
        exp_vals = np.exp(-alpha * prices)
        shares   = exp_vals / exp_vals.sum()
        return shares * total_demand
