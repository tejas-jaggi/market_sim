"""
shock_engine.py
===============
Research-grade Shock Engine for the Market Simulator.

Design principle:
    Shocks are modelled as *parameter shifts* to the DemandParams struct —
    NOT as ad-hoc demand multipliers.  This is the correct economic approach:

        D(t) = a_t − b_t · Price + c_t · t + ε_t

    where each subscript _t means the parameter can change under a shock.

Publishable novelty:
    The shock system is composable — multiple shocks can stack,
    decay over time, and be injected at any week in the simulation.
    This supports the "robustness of RL pricing under structural market
    shocks" angle described in the blueprint.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Callable
from core.demand_engine import DemandParams


# ═══════════════════════════════════════════════════════════
#  Shock Specification
# ═══════════════════════════════════════════════════════════

@dataclass
class ShockSpec:
    """
    Defines one market shock event.

    Parameters
    ----------
    name        : human-readable label
    start_week  : simulation week when the shock begins
    duration    : how many weeks the shock persists (None = permanent)
    apply_fn    : function(params: DemandParams, week_in_shock: int) -> DemandParams
                  receives a CLONE of the current params; mutates and returns it.
    description : academic description for paper / presentation
    """
    name:        str
    start_week:  int
    apply_fn:    Callable[[DemandParams, int], DemandParams]
    duration:    Optional[int] = None        # None → permanent
    description: str = ""
    # runtime state
    _active: bool = field(default=False, init=False, repr=False)

    def is_active(self, current_week: int) -> bool:
        if current_week < self.start_week:
            return False
        if self.duration is None:
            return True
        return current_week < self.start_week + self.duration


# ═══════════════════════════════════════════════════════════
#  Pre-built Shock Factory
# ═══════════════════════════════════════════════════════════

class ShockFactory:
    """
    Factory that creates research-grade shock specifications.
    Each shock modifies DemandParams correctly — not superficially.

    Economic justification for every parameter shift is documented inline.
    """

    # ── 1. Inflation ──────────────────────────────────────────────────
    @staticmethod
    def inflation(start_week: int, severity: float = 1.0, duration: int = 26) -> ShockSpec:
        """
        Inflation shock.

        Real effects (from economic literature):
          • Price sensitivity (|b|) ↑  — consumers become more elastic
          • Cost floor ↑              — input costs rise
          • Baseline demand (a) ↓     — real income effect squeezes buyers

        severity=1.0 → moderate inflation;  2.0 → high inflation
        """
        def apply(params: DemandParams, week_in_shock: int) -> DemandParams:
            # Ramp up over first 4 weeks, then hold
            ramp = min(1.0, week_in_shock / 4.0)
            params.b         *= (1.0 + 0.60 * severity * ramp)   # more price sensitive
            params.cost_floor *= (1.0 + 0.30 * severity * ramp)  # cost rises
            params.a         *= (1.0 - 0.10 * severity * ramp)   # fewer buyers
            params.shock_label = f"inflation_sev{severity:.1f}"
            return params

        return ShockSpec(
            name=f"Inflation (severity={severity})",
            start_week=start_week,
            duration=duration,
            apply_fn=apply,
            description=(
                "Inflation raises price sensitivity, compresses margins, "
                "and reduces real purchasing power (income effect)."
            ),
        )

    # ── 2. Recession ──────────────────────────────────────────────────
    @staticmethod
    def recession(start_week: int, depth: float = 1.0, duration: int = 52) -> ShockSpec:
        """
        Recession / demand contraction.

        Real effects:
          • Baseline demand (a) ↓↓   — fewer buyers in the market
          • Demand volatility (σ) ↑  — more uncertainty / erratic purchases
          • Time trend (c) reverses  — growth halts or contracts
        """
        def apply(params: DemandParams, week_in_shock: int) -> DemandParams:
            ramp = min(1.0, week_in_shock / 8.0)
            params.a      *= (1.0 - 0.40 * depth * ramp)
            params.sigma  *= (1.0 + 0.50 * depth * ramp)
            params.c      *= max(-1.0, 1.0 - 2.0 * depth * ramp)  # trend weakens/reverses
            params.shock_label = f"recession_depth{depth:.1f}"
            return params

        return ShockSpec(
            name=f"Recession (depth={depth})",
            start_week=start_week,
            duration=duration,
            apply_fn=apply,
            description=(
                "Recession contracts market size, increases demand volatility, "
                "and stalls/reverses the growth trend."
            ),
        )

    # ── 3. Demand Surge (COVID / panic buying) ─────────────────────────
    @staticmethod
    def demand_surge(start_week: int, multiplier: float = 1.5, duration: int = 8) -> ShockSpec:
        """
        Sudden demand surge (e.g. panic buying, viral trend).

        Real effects:
          • Baseline demand (a) ↑↑
          • Price sensitivity (|b|) ↓  — buyers less price-sensitive when panicking
        """
        def apply(params: DemandParams, week_in_shock: int) -> DemandParams:
            params.a *= multiplier
            params.b *= 0.6    # less price sensitive under urgency
            params.shock_label = f"demand_surge_x{multiplier:.1f}"
            return params

        return ShockSpec(
            name=f"Demand Surge (×{multiplier})",
            start_week=start_week,
            duration=duration,
            apply_fn=apply,
            description=(
                "Demand surge expands market size and reduces price sensitivity "
                "as buyers prioritise availability over price."
            ),
        )

    # ── 4. Supply Shock ────────────────────────────────────────────────
    @staticmethod
    def supply_shock(start_week: int, stock_fraction: float = 0.5, duration: int = 12) -> ShockSpec:
        """
        Supply disruption — does NOT touch demand params directly.
        Instead it flags a supply multiplier that MarketEnv applies to
        each seller's stock.

        Real effects:
          • Inventory constrained → lost sales
          • Prices naturally rise as scarcity sets in (RL must adapt)
        """
        def apply(params: DemandParams, week_in_shock: int) -> DemandParams:
            # We store supply state in a special attribute on params
            params.supply_multiplier = stock_fraction
            params.shock_label = f"supply_shock_{int(stock_fraction*100)}pct"
            return params

        return ShockSpec(
            name=f"Supply Shock ({int(stock_fraction*100)}% of normal stock)",
            start_week=start_week,
            duration=duration,
            apply_fn=apply,
            description=(
                "Supply shock constrains inventory, creating lost sales and "
                "natural price pressure without artificially touching demand."
            ),
        )

    # ── 5. Competitive Shock ───────────────────────────────────────────
    @staticmethod
    def competitor_entry(start_week: int, aggression: float = 0.15) -> ShockSpec:
        """
        New aggressive undercutter enters the market.
        The env reads this flag and spawns an extra competitor.
        """
        def apply(params: DemandParams, week_in_shock: int) -> DemandParams:
            params.new_competitor_aggression = aggression
            params.shock_label = f"competitor_entry_agg{aggression:.2f}"
            return params

        return ShockSpec(
            name=f"Competitor Entry (aggression={aggression})",
            start_week=start_week,
            duration=None,  # permanent
            apply_fn=apply,
            description=(
                "A new aggressive undercutter enters, testing the RL agent's "
                "strategic adaptability under intensified competition."
            ),
        )

    # ── 6. Stagflation (composite) ────────────────────────────────────
    @staticmethod
    def stagflation(start_week: int, duration: int = 40) -> List[ShockSpec]:
        """
        Stagflation = inflation + recession simultaneously.
        Returns a LIST of two shocks that stack on top of each other.
        This tests whether the RL agent can navigate the worst-case
        scenario (rising costs + falling demand).
        """
        return [
            ShockFactory.inflation(start_week, severity=0.8, duration=duration),
            ShockFactory.recession(start_week, depth=0.6,    duration=duration),
        ]


# ═══════════════════════════════════════════════════════════
#  Shock Manager — applies shocks to params each week
# ═══════════════════════════════════════════════════════════

class ShockManager:
    """
    Manages a schedule of shock events and applies them
    to DemandParams each week.

    Usage:
        manager = ShockManager(base_params)
        manager.schedule(ShockFactory.inflation(start_week=10))
        ...
        # inside simulation loop:
        params_this_week = manager.step(current_week)
    """

    def __init__(self, base_params: DemandParams):
        self._base   = base_params
        self._shocks: List[ShockSpec] = []
        self._log: List[dict] = []

    def schedule(self, shock_or_list):
        """Accept a single ShockSpec or a list of them (composite shocks)."""
        if isinstance(shock_or_list, list):
            for s in shock_or_list:
                self._shocks.append(s)
        else:
            self._shocks.append(shock_or_list)

    def step(self, current_week: int) -> DemandParams:
        """
        Return the effective DemandParams for this week.
        Applies all active shocks in schedule order (order matters for
        multiplicative interactions).
        """
        params = self._base.clone()
        # Ensure supply_multiplier default exists
        if not hasattr(params, 'supply_multiplier'):
            params.supply_multiplier = 1.0
        if not hasattr(params, 'new_competitor_aggression'):
            params.new_competitor_aggression = None

        active_shocks = []
        for shock in self._shocks:
            if shock.is_active(current_week):
                week_in_shock = current_week - shock.start_week
                params = shock.apply_fn(params, week_in_shock)
                active_shocks.append(shock.name)

        self._log.append({
            "week": current_week,
            "active_shocks": active_shocks,
            "a": params.a,
            "b": params.b,
            "sigma": params.sigma,
        })
        return params

    @property
    def shock_log(self) -> List[dict]:
        return self._log

    def active_shock_names(self, week: int) -> List[str]:
        return [s.name for s in self._shocks if s.is_active(week)]
