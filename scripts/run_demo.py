"""
run_demo.py
===========
Progress Update Demo — IS557 Market Simulator

Runs the full simulation pipeline and generates 4 publication-ready figures.

Usage:
    cd market_sim
    python run_demo.py

Output:
    fig1_demand_calibration.png
    fig2_base_simulation.png
    fig3_shock_comparison.png
    fig4_shock_parameter_shifts.png
    simulation_summary.txt
"""

from __future__ import annotations

import sys, os

import numpy as np
import pandas as pd

from core.demand_engine import DemandEngine, DemandParams
from core.shock_engine import ShockManager, ShockFactory
from core.market_env import MarketEnv, PRICE_GRID, N_ACTIONS
from core.competitors import build_default_competitors
from utils.visualization import (
    plot_demand_calibration,
    plot_simulation_dashboard,
    plot_shock_comparison,
    plot_shock_parameter_shifts,
    summary_stats,
)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ═══════════════════════════════════════════════════════════
#  Helper: Random Baseline Agent
#  (Stand-in for RL until stable-baselines3 is trained)
# ═══════════════════════════════════════════════════════════

class HeuristicAgent:
    """
    Heuristic pricing agent for baseline comparison.
    Prices near the midpoint of market range, adjusts on shock.
    Acts as the 'before RL' baseline for the presentation.
    """
    def __init__(self, target_price: float = 1.70):
        self.target   = target_price
        self._last_profit = 0.0

    def act(self, obs: np.ndarray, info: dict) -> int:
        # Simple heuristic: maintain target price, pull back slightly if shocked
        shock = info.get("active_shocks", [])
        price = self.target
        if any("recession" in s.lower() for s in shock):
            price = max(0.90, self.target - 0.10)
        elif any("inflation" in s.lower() for s in shock):
            price = min(2.10, self.target + 0.15)
        elif any("surge" in s.lower() for s in shock):
            price = min(2.20, self.target + 0.20)
        # Find nearest grid price
        idx = int(np.argmin(np.abs(PRICE_GRID - price)))
        return idx

    def reset(self):
        pass


# ═══════════════════════════════════════════════════════════
#  Run 1: Baseline — no shocks, sanity check
# ═══════════════════════════════════════════════════════════

def run_baseline(n_weeks: int = 52, seed: int = 42) -> list:
    print("▶ Running baseline simulation (52 weeks, no shocks)...")
    env   = MarketEnv(n_weeks=n_weeks, seed=seed)
    agent = HeuristicAgent(target_price=1.70)
    obs, info = env.reset()
    done = False
    while not done:
        action = agent.act(obs, info)
        obs, reward, done, _, info = env.step(action)
    stats = summary_stats(env.history)
    print(f"   Total Profit: £{stats['total_profit']:,.2f}")
    print(f"   Avg Weekly Profit: £{stats['avg_weekly_profit']:,.2f}")
    print(f"   Avg Units Sold: {stats['avg_units_sold']:,.0f}/week")
    return env.history


# ═══════════════════════════════════════════════════════════
#  Run 2: Shocked scenario — 2-year run with multiple shocks
# ═══════════════════════════════════════════════════════════

def run_shocked(n_weeks: int = 104, seed: int = 42) -> list:
    print("▶ Running shocked simulation (104 weeks, 4 shock events)...")
    base_params = DemandParams()
    mgr         = ShockManager(base_params)

    # Schedule 4 shocks across 2 years
    mgr.schedule(ShockFactory.inflation(start_week=15, severity=1.0,  duration=20))
    mgr.schedule(ShockFactory.recession(start_week=40, depth=1.0,     duration=25))
    mgr.schedule(ShockFactory.demand_surge(start_week=70, multiplier=1.4, duration=10))
    mgr.schedule(ShockFactory.supply_shock(start_week=85, stock_fraction=0.45, duration=12))

    env   = MarketEnv(n_weeks=n_weeks, base_params=base_params,
                      shock_manager=mgr, seed=seed)
    agent = HeuristicAgent(target_price=1.70)
    obs, info = env.reset()
    done = False
    while not done:
        action = agent.act(obs, info)
        obs, reward, done, _, info = env.step(action)

    stats = summary_stats(env.history)
    print(f"   Total Profit: £{stats['total_profit']:,.2f}")
    print(f"   Avg Weekly Profit: £{stats['avg_weekly_profit']:,.2f}")
    print(f"   Profitable Weeks: {stats['weeks_profitable']}/104")
    return env.history


# ═══════════════════════════════════════════════════════════
#  Run 3: Shock Comparison — robustness study
# ═══════════════════════════════════════════════════════════

def run_shock_comparison(n_weeks: int = 52, seed: int = 42) -> dict:
    """
    Run the SAME heuristic agent under 5 different shock scenarios.
    This demonstrates the robustness analysis.
    """
    print("▶ Running shock comparison (5 scenarios × 52 weeks)...")
    scenarios = {}

    def _run_scenario(shock_specs, name):
        base = DemandParams()
        mgr  = ShockManager(base)
        for spec in (shock_specs if isinstance(shock_specs, list) else [shock_specs]):
            mgr.schedule(spec)
        env   = MarketEnv(n_weeks=n_weeks, base_params=base,
                          shock_manager=mgr, seed=seed)
        agent = HeuristicAgent(target_price=1.70)
        obs, info = env.reset()
        done = False
        while not done:
            action = agent.act(obs, info)
            obs, reward, done, _, info = env.step(action)
        stats = summary_stats(env.history)
        print(f"   [{name}] Total Profit: £{stats['total_profit']:,.2f}")
        return env.history

    scenarios["Normal (No Shock)"]   = _run_scenario([], "Normal")
    scenarios["Inflation Shock"]      = _run_scenario(
        ShockFactory.inflation(start_week=10, severity=1.0, duration=40), "Inflation")
    scenarios["Recession Shock"]      = _run_scenario(
        ShockFactory.recession(start_week=10, depth=1.0,    duration=40), "Recession")
    scenarios["Demand Surge"]         = _run_scenario(
        ShockFactory.demand_surge(start_week=10, multiplier=1.5, duration=40), "DemandSurge")
    scenarios["Stagflation"]          = _run_scenario(
        ShockFactory.stagflation(start_week=10, duration=40), "Stagflation")

    return scenarios


# ═══════════════════════════════════════════════════════════
#  Summary Report
# ═══════════════════════════════════════════════════════════

def write_summary(baseline_history, shocked_history, comparison_histories):
    lines = []
    lines.append("=" * 60)
    lines.append("  IS557 — Market Simulator Progress Report")
    lines.append("  Reusable Bags Category | Online Retail Dataset")
    lines.append("=" * 60)

    lines.append("\n── Demand Model (Calibrated from Real Data) ──")
    lines.append("  D(t) = 33,743 − 17,641 × Price + 203 × t + ε")
    lines.append("  ε ~ N(0, 2386)   |   R² = 0.516")
    lines.append("  Training data: 26,342 transactions, 56 SKUs")

    lines.append("\n── Baseline Simulation (52 weeks, no shocks) ──")
    s = summary_stats(baseline_history)
    for k, v in s.items():
        lines.append(f"  {k:<28}: £{v:,.2f}" if "£" in k.lower() or "profit" in k.lower() or "revenue" in k.lower()
                     else f"  {k:<28}: {v:,.0f}")

    lines.append("\n── Shocked Simulation (104 weeks, 4 shocks) ──")
    s = summary_stats(shocked_history)
    lines.append(f"  Total Profit : £{s['total_profit']:,.2f}")
    lines.append(f"  Avg Price    : £{s['avg_price']:.2f}")
    lines.append(f"  Profitable Weeks: {s['weeks_profitable']}/104")

    lines.append("\n── Shock Robustness Comparison ──")
    for name, hist in comparison_histories.items():
        s = summary_stats(hist)
        lines.append(f"  {name:<22}: £{s['total_profit']:>10,.2f} total profit")

    lines.append("\n── Architecture ──")
    lines.append("  • DemandEngine  : Linear OLS + seasonal multipliers")
    lines.append("  • ShockEngine   : Parameter-shift model (aₜ, bₜ, cₜ, σₜ)")
    lines.append("  • Competitors   : FixedSeller | Undercutter | Reactive")
    lines.append("  • Supply        : Inventory constraints + lost-sales penalty")
    lines.append("  • Reward        : Profit minus stability penalty λ·|Δprice|")
    lines.append("  • RL Interface  : OpenAI Gymnasium (Discrete 29-action space)")
    lines.append("  • State Space   : [price, comp_price, demand, season, shock, spread]")

    lines.append("\n── Next Steps (post-demo) ──")
    lines.append("  1. Train PPO/DQN agent via stable-baselines3")
    lines.append("  2. Compare RL vs heuristic under all shock scenarios")
    lines.append("  3. Cross-validate demand model on Dataset 2")
    lines.append("  4. Add TitForTat competitor for strategic depth")
    lines.append("=" * 60)

    report = "\n".join(lines)
    path   = os.path.join(OUTPUT_DIR, "simulation_summary.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(report)
    print("\n" + report)
    return path


# ═══════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════

def main():
    print("\n🏪 IS557 Market Simulator — Progress Update Demo")
    print("=" * 50)

    # ── Figure 1: Demand Calibration ──
    print("\n📊 Figure 1: Demand Calibration...")
    fig1 = plot_demand_calibration(
        save_path=os.path.join(OUTPUT_DIR, "fig1_demand_calibration.png")
    )
    plt.close(fig1)
    print("   Saved fig1_demand_calibration.png")

    # ── Simulations ──
    baseline_history  = run_baseline(n_weeks=52)
    shocked_history   = run_shocked(n_weeks=104)
    comparison        = run_shock_comparison(n_weeks=52)

    # ── Figure 2: Base Simulation Dashboard ──
    print("\n📊 Figure 2: Simulation Dashboard...")
    fig2 = plot_simulation_dashboard(
        baseline_history,
        title="Market Simulation — Baseline (52 Weeks, Heuristic Agent)",
        save_path=os.path.join(OUTPUT_DIR, "fig2_base_simulation.png"),
    )
    plt.close(fig2)

    # ── Figure 3: Shocked Dashboard ──
    print("📊 Figure 3: Shock Comparison...")
    fig3 = plot_shock_comparison(
        comparison,
        metric="profit",
        save_path=os.path.join(OUTPUT_DIR, "fig3_shock_comparison.png"),
    )
    plt.close(fig3)

    # ── Figure 4: Parameter Shifts ──
    print("📊 Figure 4: Shock Parameter Shifts...")
    fig4 = plot_shock_parameter_shifts(
        save_path=os.path.join(OUTPUT_DIR, "fig4_shock_parameter_shifts.png"),
    )
    plt.close(fig4)

    # ── Shocked simulation dashboard ──
    fig5 = plot_simulation_dashboard(
        shocked_history,
        title="Market Simulation — 4 Shock Events (104 Weeks)",
        save_path=os.path.join(OUTPUT_DIR, "fig5_shocked_simulation.png"),
    )
    plt.close(fig5)
    print("   Saved all figures to output/")

    # ── Summary ──
    write_summary(baseline_history, shocked_history, comparison)

    print(f"\n✅ Demo complete.  All outputs in: {OUTPUT_DIR}")
    print("   Files:")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        print(f"   • {f}")


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    main()
