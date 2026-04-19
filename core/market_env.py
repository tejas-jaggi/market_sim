"""
market_env.py
=============
Research-Grade Market Environment — OpenAI Gymnasium Compatible.

Architecture:
    [Shock Manager] → [Demand Engine] → [Market Allocator]
           ↓                                    ↓
    [Supply Constraints]  ←→  [Competitor Agents]
           ↓
    [Reward Signal] → [RL Agent]

State space  : Discrete bins for own price, avg competitor price,
               demand level, season, and shock flag.
Action space : Discrete price levels between cost floor and price ceiling.

Compatible with stable-baselines3, RLlib, and manual RL loops.
"""

from __future__ import annotations

import sys
import os

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Optional, List, Dict, Any

from core.demand_engine import DemandEngine, DemandParams, SEASONAL_MULTIPLIERS
from core.shock_engine   import ShockManager, ShockFactory
from core.competitors    import (
    CompetitorState, build_default_competitors,
    TitForTat, AggressiveEntrant,
)


# ═══════════════════════════════════════════════════════════
#  Price Grid (action space)
# ═══════════════════════════════════════════════════════════

PRICE_MIN  = 0.80    # cost floor (£)
PRICE_MAX  = 2.20    # demand near-zero above this (per blueprint)
N_ACTIONS  = 29      # 29 discrete prices: £0.80, £0.85, … £2.20 (step £0.05)

PRICE_GRID = np.round(
    np.linspace(PRICE_MIN, PRICE_MAX, N_ACTIONS), 2
)


# ═══════════════════════════════════════════════════════════
#  Observation Encoder
# ═══════════════════════════════════════════════════════════

def encode_state(
    own_price:        float,
    avg_comp_price:   float,
    demand_level:     float,
    month:            int,
    shock_label:      str,
) -> np.ndarray:
    """
    Encode raw market state into a normalised continuous observation
    vector (for neural-network policies in stable-baselines3).

    obs[0] : own_price            normalised to [0, 1]
    obs[1] : avg_competitor_price normalised to [0, 1]
    obs[2] : demand_level         normalised by max expected demand
    obs[3] : seasonal factor      directly from lookup table
    obs[4] : shock_flag           0=normal, 0.33=inflation, 0.67=recession, 1.0=surge
    obs[5] : price_spread         (avg_comp - own) normalised
    """
    shock_map = {
        "normal": 0.0,
        "inflation": 0.33,
        "recession": 0.67,
        "demand_surge": 1.0,
        "supply_shock": 0.5,
        "stagflation": 0.9,
    }
    shock_key = next(
        (k for k in shock_map if k in shock_label.lower()),
        "normal"
    )

    own_norm  = (own_price - PRICE_MIN) / (PRICE_MAX - PRICE_MIN)
    comp_norm = (avg_comp_price - PRICE_MIN) / (PRICE_MAX - PRICE_MIN)
    dem_norm  = np.clip(demand_level / 35_000.0, 0.0, 1.0)
    seasonal  = SEASONAL_MULTIPLIERS.get(month, 1.0)
    shock_val = shock_map.get(shock_key, 0.0)
    spread    = np.clip((avg_comp_price - own_price) / (PRICE_MAX - PRICE_MIN), -1.0, 1.0)

    return np.array([own_norm, comp_norm, dem_norm, seasonal, shock_val, spread],
                    dtype=np.float32)


# ═══════════════════════════════════════════════════════════
#  Market Environment
# ═══════════════════════════════════════════════════════════

class MarketEnv(gym.Env):
    """
    Multi-seller market environment for RL pricing research.

    The RL agent is 'Seller 0'.  It competes against N competitor agents
    whose strategies range from simple rules to sophisticated imitation.

    Episode structure:
        • Default: 52 weeks (one simulated year)
        • Shocks can be injected at any week via ShockManager

    Reward:
        Economic profit = (price − cost) × units_sold − stockout_penalty
        Training reward = profit − λ × |price_t − price_(t-1)|
        The stability term merges Team B's smoother-pricing objective into
        the unified simulator without changing the profit metrics we report.
    """

    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(
        self,
        n_weeks: int                 = 52,
        base_params: Optional[DemandParams] = None,
        shock_manager: Optional[ShockManager] = None,
        competitors: Optional[list]  = None,
        alpha: float                 = 2.5,     # demand allocation sensitivity
        initial_stock: int           = 50_000,  # units per seller per week (replenished)
        stockout_penalty: float      = 0.02,    # £ penalty per lost unit
        stability_penalty_lambda: float = 2_500.0,  # Team B merge: penalty per £ price jump
        render_mode: Optional[str]   = None,
        seed: int                    = 42,
    ):
        super().__init__()

        # Env config
        self.n_weeks          = n_weeks
        self.alpha            = alpha
        self.initial_stock    = initial_stock
        self.stockout_penalty = stockout_penalty
        self.stability_penalty_lambda = stability_penalty_lambda
        self.render_mode      = render_mode
        self._seed            = seed

        # Core modules
        self.base_params   = base_params or DemandParams()
        self.shock_manager = shock_manager or ShockManager(self.base_params)
        self.demand_engine = DemandEngine(seed=seed)
        self.competitors   = competitors or build_default_competitors(seed)

        # Extra competitors spawned by competitive shock
        self._entrant: Optional[AggressiveEntrant] = None

        # Gymnasium spaces
        self.action_space      = spaces.Discrete(N_ACTIONS)
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(6,), dtype=np.float32
        )

        # Episode state
        self._week      = 0
        self._own_price = 1.80
        self._history: List[Dict[str, Any]] = []
        self._last_avg_market_price = 1.80
        self._last_total_demand = 7121.0
        self._last_comp_demands: List[float] = []
        self._last_comp_revenues: List[float] = []

    # ── Gymnasium API ────────────────────────────────────────────────

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._week      = 0
        self._own_price = 1.80
        self._history   = []
        self._entrant   = None
        self._last_avg_market_price = 1.80
        self._last_total_demand = 7121.0
        self._sync_competitor_state_buffers(len(self.competitors))
        for comp in self.competitors:
            comp.reset()
        obs = self._get_obs(
            own_price=self._own_price,
            avg_comp=1.80,
            demand=7121.0,
            month=1,
            shock_label="normal",
        )
        return obs, {}

    def step(self, action: int):
        assert 0 <= action < N_ACTIONS, f"Invalid action {action}"

        # 1. Set RL agent's price
        prev_own_price = float(self._own_price)
        own_price = PRICE_GRID[action]

        # 2. Get effective demand params for this week
        params = self.shock_manager.step(self._week)
        self.demand_engine.params = params

        # 3. Calendar
        month = (self._week % 52) // 4 + 1   # rough month index 1-12
        month = min(12, max(1, month))

        # 4. Handle competitive shock (new entrant)
        all_competitors = list(self.competitors)
        if getattr(params, 'new_competitor_aggression', None) is not None:
            if self._entrant is None:
                self._entrant = AggressiveEntrant(
                    aggression=params.new_competitor_aggression
                )
            all_competitors.append(self._entrant)
        self._sync_competitor_state_buffers(len(all_competitors))

        # 5. Competitor prices
        # TitForTat observes RL price
        for comp in all_competitors:
            if isinstance(comp, TitForTat):
                comp.observe_rl_price(self._own_price)

        comp_prices = []
        for idx, comp in enumerate(all_competitors):
            comp_state_prev = CompetitorState(
                own_price=own_price,
                avg_market_price=self._last_avg_market_price,
                own_demand=self._last_comp_demands[idx],
                total_market_demand=self._last_total_demand,
                own_revenue=self._last_comp_revenues[idx],
                week=self._week,
                cost_floor=params.cost_floor,
                shock_label=params.shock_label,
            )
            comp_prices.append(comp.act(comp_state_prev))
        comp_prices = np.asarray(comp_prices, dtype=float)
        all_prices  = np.concatenate([[own_price], comp_prices])

        # 6. Total market demand
        avg_price    = float(all_prices.mean())
        total_demand = self.demand_engine.total_demand(avg_price, self._week, month)

        # 7. Demand allocation (logit shares)
        allocations = DemandEngine.allocate_demand(all_prices, total_demand, self.alpha)
        own_demand  = allocations[0]

        # 8. Supply constraints
        supply_mult = getattr(params, 'supply_multiplier', 1.0)
        stock            = float(self.initial_stock * supply_mult)
        seller_units     = np.minimum(allocations, stock)
        seller_lost      = np.maximum(0.0, allocations - seller_units)
        units_sold       = float(seller_units[0])
        lost_sales       = float(seller_lost[0])

        # 9. Economic profit + Team B stability-aware reward
        unit_cost  = params.cost_floor
        seller_revenues = all_prices * seller_units
        seller_margins  = all_prices - unit_cost
        seller_profits  = seller_margins * seller_units - self.stockout_penalty * seller_lost
        revenue         = float(seller_revenues[0])
        profit          = float(seller_profits[0])
        price_change    = abs(float(own_price) - prev_own_price)
        stability_penalty = float(self.stability_penalty_lambda * price_change)
        reward_basis    = float(profit - stability_penalty)

        # Normalise reward to [-1, 1] range for stable RL training
        # Approx max weekly profit ≈ £1.40 margin × 15,000 units ≈ £21,000
        reward = float(np.clip(reward_basis / 21_000.0, -2.0, 2.0))

        seller_names = ["RL Agent"] + [comp.name for comp in all_competitors]
        seller_prices = [float(x) for x in all_prices]
        seller_demands = [float(x) for x in allocations]
        seller_units_sold = [float(x) for x in seller_units]
        seller_lost_sales = [float(x) for x in seller_lost]
        seller_revenue_list = [float(x) for x in seller_revenues]
        seller_profit_list = [float(x) for x in seller_profits]
        market_revenue = float(np.sum(seller_revenues))

        # 10. Record history
        self._history.append({
            "week":          self._week,
            "month":         month,
            "own_price":     float(own_price),
            "prev_own_price": prev_own_price,
            "avg_comp_price":float(comp_prices.mean()),
            "avg_mkt_price": float(avg_price),
            "total_demand":  float(total_demand),
            "own_demand":    float(own_demand),
            "units_sold":    float(units_sold),
            "lost_sales":    float(lost_sales),
            "price_change":  float(price_change),
            "stability_penalty": stability_penalty,
            "revenue":       float(revenue),
            "profit":        float(profit),
            "reward_basis":  reward_basis,
            "reward":        float(reward),
            "shock_label":   params.shock_label,
            "a":             params.a,
            "b":             params.b,
            "seller_names":  seller_names,
            "seller_prices": seller_prices,
            "seller_demands": seller_demands,
            "seller_units_sold": seller_units_sold,
            "seller_lost_sales": seller_lost_sales,
            "seller_revenues": seller_revenue_list,
            "seller_profits": seller_profit_list,
            "market_revenue": market_revenue,
        })

        # 11. Advance week
        self._own_price = float(own_price)
        self._last_avg_market_price = avg_price
        self._last_total_demand = float(total_demand)
        self._last_comp_demands = seller_demands[1:]
        self._last_comp_revenues = seller_revenue_list[1:]
        self._week     += 1
        done            = self._week >= self.n_weeks

        obs = self._get_obs(
            own_price=float(own_price),
            avg_comp=float(comp_prices.mean()),
            demand=float(own_demand),
            month=month,
            shock_label=params.shock_label,
        )

        info = {
            "week": self._week,
            "total_demand": total_demand,
            "revenue": revenue,
            "profit": profit,
            "prev_own_price": prev_own_price,
            "price_change": price_change,
            "stability_penalty": stability_penalty,
            "reward_basis": reward_basis,
            "active_shocks": self.shock_manager.active_shock_names(self._week - 1),
            "seller_names": seller_names,
            "seller_prices": seller_prices,
            "seller_units_sold": seller_units_sold,
            "seller_revenues": seller_revenue_list,
            "seller_profits": seller_profit_list,
            "market_revenue": market_revenue,
        }

        return obs, reward, done, False, info

    def render(self):
        if not self._history:
            return
        last = self._history[-1]
        print(
            f"Week {last['week']:3d} | "
            f"Price £{last['own_price']:.2f} | "
            f"Units {last['units_sold']:6.0f} | "
            f"Rev £{last['revenue']:8.2f} | "
            f"Profit £{last['profit']:8.2f} | "
            f"Shock: {last['shock_label']}"
        )

    # ── helpers ──────────────────────────────────────────────────────

    def _get_obs(
        self,
        own_price: float,
        avg_comp: float,
        demand: float,
        month: int,
        shock_label: str,
    ) -> np.ndarray:
        return encode_state(own_price, avg_comp, demand, month, shock_label)

    def _sync_competitor_state_buffers(self, n_competitors: int) -> None:
        if len(self._last_comp_demands) < n_competitors:
            missing = n_competitors - len(self._last_comp_demands)
            self._last_comp_demands.extend([0.0] * missing)
            self._last_comp_revenues.extend([0.0] * missing)
        elif len(self._last_comp_demands) > n_competitors:
            self._last_comp_demands = self._last_comp_demands[:n_competitors]
            self._last_comp_revenues = self._last_comp_revenues[:n_competitors]

    @property
    def history(self) -> List[Dict[str, Any]]:
        return self._history

    # ── convenience factory ───────────────────────────────────────────

    @classmethod
    def with_shocks(
        cls,
        shock_schedule: List[tuple],   # list of (ShockSpec, start_week)
        n_weeks: int = 104,
        **kwargs,
    ) -> "MarketEnv":
        """
        Factory to create a pre-configured shocked environment.

        Example:
            env = MarketEnv.with_shocks([
                (ShockFactory.inflation(20), None),
                (ShockFactory.recession(40), None),
            ], n_weeks=104)
        """
        base = DemandParams()
        mgr  = ShockManager(base)
        for spec in shock_schedule:
            mgr.schedule(spec)
        return cls(n_weeks=n_weeks, base_params=base, shock_manager=mgr, **kwargs)
