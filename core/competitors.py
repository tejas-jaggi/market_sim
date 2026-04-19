"""
competitors.py  —  IS557 Market Simulator
==========================================
Seven competitor archetypes (5 in the Market Simulator Bible + SmartHeuristic baseline).
All expose the same interface:
    agent.act(state: CompetitorState) -> float
    agent.reset()
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass


@dataclass
class CompetitorState:
    own_price:           float
    avg_market_price:    float
    own_demand:          float
    total_market_demand: float
    own_revenue:         float
    week:                int
    cost_floor:          float = 0.80
    shock_label:         str   = "normal"


# ── 1. Fixed Price Seller ─────────────────────────────────────────────
class FixedPriceSeller:
    """
    Brand-anchor: holds a fixed price regardless of conditions.
    Slightly raises during inflation — even brand sellers pass on costs.
    Real-world parallel: brand-loyal retailer who rarely discounts.
    """
    def __init__(self, price: float = 1.80, name: str = "FixedSeller"):
        self.price = price; self._init = price; self.name = name

    def act(self, s: CompetitorState) -> float:
        if "inflation" in s.shock_label:
            return float(min(self.price * 1.05, 2.20))
        return float(self.price)

    def reset(self): self.price = self._init


# ── 2. Undercutter ────────────────────────────────────────────────────
class Undercutter:
    """
    Always prices 90-97% of our current price (from teammate's engine).
    Aggressive loss-leader strategy — always chasing the cheapest slot.
    Real-world parallel: discount retailer / Amazon third-party undercutter.
    """
    def __init__(self, name: str = "Undercutter"):
        self.name = name

    def act(self, s: CompetitorState) -> float:
        target = s.own_price * np.random.uniform(0.90, 0.97)
        return float(np.clip(target, s.cost_floor + 0.05, 2.20))

    def reset(self): pass


# ── 3. Premium Seller ─────────────────────────────────────────────────
class PremiumSeller:
    """
    Positions 105-115% of our current price (from teammate's engine).
    Never discounts — bets on quality perception over price competition.
    Real-world parallel: John Lewis / premium brand refusing to race to bottom.
    """
    def __init__(self, name: str = "Premium"):
        self.name = name

    def act(self, s: CompetitorState) -> float:
        target = s.own_price * np.random.uniform(1.05, 1.15)
        return float(np.clip(target, s.cost_floor + 0.05, 2.20))

    def reset(self): pass


# ── 4. Chaotic Random ─────────────────────────────────────────────────
class ChaoticRandom:
    """
    Ignores market — prices 70-130% of a fixed base price randomly (teammate's engine).
    Simulates an irrational / malfunctioning algorithmic seller.
    Real-world parallel: broken repricer bot, liquidation seller.
    """
    def __init__(self, base_price: float = 1.75, name: str = "Chaotic"):
        self.base_price = base_price; self.name = name

    def act(self, s: CompetitorState) -> float:
        target = self.base_price * np.random.uniform(0.70, 1.30)
        return float(np.clip(target, s.cost_floor + 0.05, 2.20))

    def reset(self): pass


# ── 5. Reactive Agent ─────────────────────────────────────────────────
class ReactiveAgent:
    """
    Raises price when demand is strong, lowers when weak.
    Naive algorithmic pricing — like a basic rule-based repricer.
    Real-world parallel: simple Amazon repricer using sales velocity.
    """
    def __init__(self, initial_price: float = 1.80,
                 demand_target: float = 2000.0,
                 step: float = 0.05, name: str = "Reactive"):
        self.price = initial_price; self._init = initial_price
        self.demand_target = demand_target; self.step = step; self.name = name

    def act(self, s: CompetitorState) -> float:
        if s.own_demand < self.demand_target:
            self.price = max(s.cost_floor + 0.05, self.price - self.step)
        else:
            self.price = min(2.20, self.price + self.step)
        return float(self.price)

    def reset(self): self.price = self._init


# ── 6. Tit-for-Tat ───────────────────────────────────────────────────
class TitForTat:
    """
    Mirrors the RL agent's last price ± tiny jitter.
    Game-theoretically grounded in repeated Prisoner's Dilemma literature.
    Real-world parallel: sophisticated competitor monitoring & copying.
    """
    def __init__(self, initial_price: float = 1.80, name: str = "TitForTat"):
        self.price = initial_price; self._init = initial_price
        self._last_rl = initial_price; self.name = name

    def observe_rl_price(self, p: float): self._last_rl = p

    def act(self, s: CompetitorState) -> float:
        jitter = np.random.uniform(-0.02, 0.02)
        self.price = float(np.clip(self._last_rl + jitter, s.cost_floor + 0.05, 2.20))
        return self.price

    def reset(self): self.price = self._init; self._last_rl = self._init


# ── 7. Aggressive Entrant (shock-spawned) ─────────────────────────────
class AggressiveEntrant:
    """
    Spawned by competitive shock. Deep undercuts for 12 weeks then rises.
    Real-world parallel: VC-funded startup burning cash for market share.
    """
    def __init__(self, aggression: float = 0.15,
                 establishment_weeks: int = 12, name: str = "Entrant"):
        self.aggression = aggression
        self.est_weeks = establishment_weeks
        self.name = name; self._active = 0

    def act(self, s: CompetitorState) -> float:
        self._active += 1
        mult = 1.0 if self._active <= self.est_weeks else 0.5
        return float(max(s.avg_market_price - self.aggression * mult,
                         s.cost_floor + 0.05))

    def reset(self): self._active = 0


# ── SmartHeuristic — the strong RL benchmark ──────────────────────────
class SmartHeuristic:
    """
    Research-grade adaptive baseline the RL agent must convincingly beat.
    Reacts to demand signals, season, and active shock type.
    Much harder to beat than FixedPriceSeller — makes RL wins credible.
    """
    def __init__(self, name: str = "SmartHeuristic"):
        self.name = name; self.price = 1.70

    def act(self, s: CompetitorState) -> float:
        target = s.avg_market_price - 0.05          # default: slight undercut
        if s.own_demand > 2500:   target += 0.08    # strong demand → push up
        elif s.own_demand < 800:  target -= 0.08    # weak demand → pull back
        shock = s.shock_label.lower()
        if   "recession"  in shock: target -= 0.12
        elif "inflation"  in shock: target += 0.10
        elif "surge"      in shock: target += 0.18
        elif "supply"     in shock: target += 0.15
        self.price = float(np.clip(target, s.cost_floor + 0.05, 2.20))
        return self.price

    def reset(self): self.price = 1.70


# ── Factory functions ─────────────────────────────────────────────────

def build_default_competitors(rng_seed: int = 42) -> list:
    """Original 3-competitor set (used in run_demo.py baseline)."""
    np.random.seed(rng_seed)
    return [
        FixedPriceSeller(price=1.80),
        Undercutter(),
        ReactiveAgent(initial_price=1.75, demand_target=1800),
    ]


def build_full_competitors(rng_seed: int = 42) -> list:
    """
    All 5 Bible competitors used for RL training and evaluation.
    FixedSeller + Undercutter + Premium + Chaotic + Reactive
    """
    np.random.seed(rng_seed)
    return [
        FixedPriceSeller(price=1.80),
        Undercutter(),
        PremiumSeller(),
        ChaoticRandom(base_price=1.75),
        ReactiveAgent(initial_price=1.75, demand_target=1800),
    ]
