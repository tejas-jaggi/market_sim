"""
visualization.py
================
Research-grade plots for the Market Simulator.

All figures are publication-ready (300 dpi, tight layout, proper labels).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import warnings
warnings.filterwarnings("ignore")

# Global style
plt.rcParams.update({
    "font.family":   "DejaVu Sans",
    "font.size":     11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "figure.dpi":    120,
    "savefig.dpi":   300,
    "savefig.bbox":  "tight",
})

SHOCK_COLORS = {
    "normal":       "#2196F3",
    "inflation":    "#FF5722",
    "recession":    "#9C27B0",
    "demand_surge": "#4CAF50",
    "supply_shock": "#FF9800",
    "stagflation":  "#F44336",
    "competitor":   "#795548",
}


def _shock_color(label: str) -> str:
    for key, color in SHOCK_COLORS.items():
        if key in label.lower():
            return color
    return SHOCK_COLORS["normal"]


# ═══════════════════════════════════════════════════════════
#  Figure 1 — Demand Calibration Overview
# ═══════════════════════════════════════════════════════════

def plot_demand_calibration(save_path: str = None) -> plt.Figure:
    """
    Shows the calibrated demand model: price vs demand curve,
    seasonal multipliers, and revenue surface.
    """
    from core.demand_engine import DemandEngine, DemandParams, SEASONAL_MULTIPLIERS

    engine = DemandEngine(DemandParams())
    prices = np.linspace(0.80, 2.20, 100)
    months = list(SEASONAL_MULTIPLIERS.keys())

    fig = plt.figure(figsize=(16, 5))
    gs  = GridSpec(1, 3, figure=fig, wspace=0.35)

    # — Plot 1: Price vs Demand at various seasons —
    ax1 = fig.add_subplot(gs[0])
    for m, label, ls in [(2, "Feb (low)", "--"), (6, "Jun (peak)", "-"), (11, "Nov (surge)", "-.")]:
        demand = [engine.demand_at_price(p, week=26, month=m) for p in prices]
        ax1.plot(prices, demand, ls=ls, label=f"Month {m} ({label})", linewidth=2)

    ax1.axvline(1.80, color="gray", linestyle=":", alpha=0.6, label="Hist. avg price")
    ax1.set_xlabel("Price (£)")
    ax1.set_ylabel("Weekly Demand (units)")
    ax1.set_title("Calibrated Demand Curve\n(D = 33,743 − 17,641·P + 203·t)")
    ax1.legend(fontsize=9)
    ax1.set_xlim(0.80, 2.20)

    # — Plot 2: Seasonal Multipliers —
    ax2 = fig.add_subplot(gs[1])
    month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    mults = [SEASONAL_MULTIPLIERS[m] for m in months]
    bars  = ax2.bar(month_names, mults, color=[
        "#EF5350" if v < 0.6 else "#42A5F5" if v < 1.1 else "#66BB6A" for v in mults
    ], edgecolor="white", linewidth=0.8)
    ax2.axhline(1.0, color="black", linestyle="--", linewidth=1, label="Baseline")
    ax2.set_title("Seasonal Demand Multipliers\n(Extracted from Real Data)")
    ax2.set_ylabel("Multiplier")
    ax2.set_ylim(0, 1.6)
    ax2.legend(fontsize=9)

    # — Plot 3: Revenue Surface (price × demand) —
    ax3 = fig.add_subplot(gs[2])
    revenue = [p * engine.demand_at_price(p, week=26, month=6) for p in prices]
    ax3.plot(prices, revenue, color="#1976D2", linewidth=2.5)
    opt_p = engine.optimal_price(week=26, month=6)
    opt_r = opt_p * engine.demand_at_price(opt_p, week=26, month=6)
    ax3.axvline(opt_p, color="red", linestyle="--", label=f"Opt price £{opt_p:.2f}")
    ax3.scatter([opt_p], [opt_r], color="red", zorder=5, s=80)
    ax3.set_xlabel("Price (£)")
    ax3.set_ylabel("Weekly Revenue (£)")
    ax3.set_title("Revenue Surface\n(June, Week 26)")
    ax3.legend(fontsize=9)

    fig.suptitle("Market Simulator — Demand Calibration (Reusable Bags, Online Retail Dataset)",
                 fontsize=13, fontweight="bold", y=1.02)

    if save_path:
        fig.savefig(save_path)
    return fig


# ═══════════════════════════════════════════════════════════
#  Figure 2 — Simulation Run Dashboard
# ═══════════════════════════════════════════════════════════

def plot_simulation_dashboard(
    history: list,
    title: str = "Market Simulation Run",
    save_path: str = None,
) -> plt.Figure:
    """
    4-panel dashboard for a completed simulation episode.
    """
    df = pd.DataFrame(history)
    weeks = df["week"].values

    fig = plt.figure(figsize=(16, 10))
    gs  = GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.32)

    shock_col = [_shock_color(s) for s in df["shock_label"]]

    # — Panel 1: Prices over time —
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(weeks, df["own_price"],     label="RL Agent",     linewidth=2.5, color="#1565C0")
    ax1.plot(weeks, df["avg_comp_price"],label="Avg Competitor",linewidth=1.8, color="#E65100", linestyle="--")
    ax1.plot(weeks, df["avg_mkt_price"], label="Mkt Average",   linewidth=1.2, color="#37474F", linestyle=":")
    _add_shock_bands(ax1, df)
    ax1.set_xlabel("Week"); ax1.set_ylabel("Price (£)")
    ax1.set_title("Pricing Strategy Over Time")
    ax1.legend(fontsize=9); ax1.set_xlim(weeks[0], weeks[-1])

    # — Panel 2: Demand & Units Sold —
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.fill_between(weeks, df["total_demand"], alpha=0.15, color="#1976D2", label="Total Market Demand")
    ax2.plot(weeks, df["total_demand"], color="#1976D2", linewidth=1.5)
    ax2.plot(weeks, df["own_demand"],   color="#E53935", linewidth=2, label="RL Agent Demand")
    ax2.plot(weeks, df["units_sold"],   color="#43A047", linewidth=1.5, linestyle="--", label="Units Sold")
    _add_shock_bands(ax2, df)
    ax2.set_xlabel("Week"); ax2.set_ylabel("Units / week")
    ax2.set_title("Market Demand & Allocation")
    ax2.legend(fontsize=9); ax2.set_xlim(weeks[0], weeks[-1])

    # — Panel 3: Revenue & Profit —
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(weeks, df["revenue"], linewidth=2,   color="#1565C0", label="Revenue (£)")
    ax3.plot(weeks, df["profit"],  linewidth=2,   color="#2E7D32", label="Profit (£)")
    ax3.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax3.fill_between(weeks, df["profit"], 0,
                     where=df["profit"] >= 0, alpha=0.12, color="#2E7D32")
    ax3.fill_between(weeks, df["profit"], 0,
                     where=df["profit"] < 0,  alpha=0.12, color="#C62828")
    _add_shock_bands(ax3, df)
    ax3.set_xlabel("Week"); ax3.set_ylabel("£")
    ax3.set_title("Revenue & Profit")
    ax3.legend(fontsize=9); ax3.set_xlim(weeks[0], weeks[-1])

    # — Panel 4: Cumulative Profit —
    ax4 = fig.add_subplot(gs[1, 1])
    cumprofit = df["profit"].cumsum()
    ax4.plot(weeks, cumprofit, linewidth=2.5, color="#6A1B9A")
    ax4.fill_between(weeks, cumprofit, 0, alpha=0.12, color="#6A1B9A")
    ax4.axhline(0, color="black", linewidth=0.8, linestyle="--")
    _add_shock_bands(ax4, df)
    ax4.set_xlabel("Week"); ax4.set_ylabel("£")
    ax4.set_title("Cumulative Profit")
    ax4.set_xlim(weeks[0], weeks[-1])

    # Shock legend
    unique_shocks = df["shock_label"].unique()
    patches = [
        mpatches.Patch(color=_shock_color(s), alpha=0.25, label=s)
        for s in unique_shocks
    ]
    if len(patches) > 1:
        fig.legend(handles=patches, loc="upper right", fontsize=9,
                   title="Shock Phases", bbox_to_anchor=(1.0, 1.0))

    fig.suptitle(title, fontsize=14, fontweight="bold")

    if save_path:
        fig.savefig(save_path)
    return fig


# ═══════════════════════════════════════════════════════════
#  Figure 3 — Shock Comparison
# ═══════════════════════════════════════════════════════════

def plot_shock_comparison(
    histories: dict,   # {shock_name: history_list}
    metric: str = "profit",
    save_path: str = None,
) -> plt.Figure:
    """
    Overlays cumulative profit curves across multiple shock scenarios.
    Essential for the 'robustness under market shocks' publishable angle.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    colors = ["#1565C0", "#E65100", "#6A1B9A", "#2E7D32", "#C62828", "#F57F17"]

    for i, (name, history) in enumerate(histories.items()):
        df     = pd.DataFrame(history)
        weeks  = df["week"].values
        color  = colors[i % len(colors)]
        values = df[metric].values
        cumval = values.cumsum()

        ax1.plot(weeks, values,  linewidth=1.8, color=color, label=name, alpha=0.85)
        ax2.plot(weeks, cumval,  linewidth=2.0, color=color, label=name)

    ax1.axhline(0, color="black", linewidth=0.7, linestyle="--")
    ax1.set_xlabel("Week"); ax1.set_ylabel(f"Weekly {metric.capitalize()} (£)")
    ax1.set_title(f"Weekly {metric.capitalize()} — Shock Comparison")
    ax1.legend(fontsize=9)

    ax2.axhline(0, color="black", linewidth=0.7, linestyle="--")
    ax2.set_xlabel("Week"); ax2.set_ylabel(f"Cumulative {metric.capitalize()} (£)")
    ax2.set_title(f"Cumulative {metric.capitalize()} — Shock Robustness")
    ax2.legend(fontsize=9)

    fig.suptitle("RL Pricing Agent — Robustness Under Market Shocks",
                 fontsize=13, fontweight="bold")

    if save_path:
        fig.savefig(save_path)
    return fig


# ═══════════════════════════════════════════════════════════
#  Figure 4 — Demand Parameter Shift Visualization
# ═══════════════════════════════════════════════════════════

def plot_shock_parameter_shifts(save_path: str = None) -> plt.Figure:
    """
    Visualises how each shock shifts the demand function parameters.
    This is the 'academic insight' figure for the presentation.
    """
    from core.demand_engine import DemandParams
    from core.shock_engine  import ShockFactory, ShockManager

    prices   = np.linspace(0.80, 2.20, 100)
    week, mo = 26, 6

    scenarios = {
        "Normal":      DemandParams(),
        "Inflation":   None,
        "Recession":   None,
        "Demand Surge":None,
        "Stagflation": None,
    }

    def _get_params(factory_fn):
        base = DemandParams()
        mgr  = ShockManager(base)
        mgr.schedule(factory_fn)
        return mgr.step(10)   # 10 weeks into shock

    scenarios["Inflation"]    = _get_params(ShockFactory.inflation(0))
    scenarios["Recession"]    = _get_params(ShockFactory.recession(0))
    scenarios["Demand Surge"] = _get_params(ShockFactory.demand_surge(0))
    shocks = ShockFactory.stagflation(0)
    base2  = DemandParams()
    mgr2   = ShockManager(base2)
    for s in shocks:
        mgr2.schedule(s)
    scenarios["Stagflation"]  = mgr2.step(10)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    colors_map = {
        "Normal":      "#2196F3",
        "Inflation":   "#FF5722",
        "Recession":   "#9C27B0",
        "Demand Surge":"#4CAF50",
        "Stagflation": "#F44336",
    }

    for name, params in scenarios.items():
        from core.demand_engine import DemandEngine, SEASONAL_MULTIPLIERS
        eng = DemandEngine(params)
        demand  = [eng.demand_at_price(p, week=week, month=mo) for p in prices]
        revenue = [p * d for p, d in zip(prices, demand)]
        c       = colors_map[name]
        ls      = "--" if name == "Normal" else "-"
        lw      = 1.5 if name == "Normal" else 2.0

        axes[0].plot(prices, demand,  color=c, linestyle=ls, linewidth=lw, label=name)
        axes[1].plot(prices, revenue, color=c, linestyle=ls, linewidth=lw, label=name)

    for ax, ylabel, title in zip(
        axes,
        ["Weekly Demand (units)", "Weekly Revenue (£)"],
        ["Demand Curves Under Market Shocks", "Revenue Curves Under Market Shocks"],
    ):
        ax.set_xlabel("Price (£)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=9)

    fig.suptitle("Shock Engine — Parameter-Shift Model\n"
                 "D(t) = aₜ − bₜ·Price + cₜ·t + εₜ",
                 fontsize=13, fontweight="bold")

    if save_path:
        fig.savefig(save_path)
    return fig


# ═══════════════════════════════════════════════════════════
#  Helpers
# ═══════════════════════════════════════════════════════════

def _add_shock_bands(ax: plt.Axes, df: pd.DataFrame):
    """Shade background based on shock_label column."""
    prev_label = df["shock_label"].iloc[0]
    start_w    = df["week"].iloc[0]

    for i, row in df.iterrows():
        label = row["shock_label"]
        if label != prev_label or i == len(df) - 1:
            color = _shock_color(prev_label)
            if prev_label != "normal":
                ax.axvspan(start_w, row["week"], alpha=0.08, color=color)
            start_w    = row["week"]
            prev_label = label


def summary_stats(history: list) -> dict:
    """Return a dict of summary statistics for a simulation run."""
    df = pd.DataFrame(history)
    return {
        "total_revenue":         float(df["revenue"].sum()),
        "total_profit":          float(df["profit"].sum()),
        "avg_weekly_profit":     float(df["profit"].mean()),
        "avg_price":             float(df["own_price"].mean()),
        "avg_units_sold":        float(df["units_sold"].mean()),
        "total_lost_sales":      float(df["lost_sales"].sum()),
        "profit_per_unit":       float(df["profit"].sum() / df["units_sold"].sum()),
        "weeks_profitable":      int((df["profit"] > 0).sum()),
    }
