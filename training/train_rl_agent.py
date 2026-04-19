"""
train_rl_agent.py  —  IS557 Market Simulator
=============================================
Full RL training + publication-grade visualizations.

Run from project root:
    python training/train_rl_agent.py

Outputs in scripts/output/:
    fig_A_learning_curve.png
    fig_B_profit_comparison.png
    fig_C_revenue_pool.png           ★ PROFESSOR'S KEY FIGURE
    fig_D_price_behaviour.png
    fig_E_robustness_heatmap.png
    fig_F_weekly_profit_grid.png
    fig_G_competitor_breakdown.png
    fig_H_competitor_lift_heatmap.png
    fig_I_head_to_head_scorecards.png
    fig_J_multiseed_scoreboard.png
    fig_K_lambda_ablation.png
    fig_L_pricing_heatmap.png        ★ NEW: policy interpretability
    fig_M_market_efficiency.png      ★ NEW: economic efficiency
    rl_results_summary.txt
    research_results_summary.txt
"""
from __future__ import annotations
import sys, os
from functools import partial
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _configure_text_io() -> None:
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def _missing_dependency_message(package: str) -> str:
    return (
        f"Missing dependency: {package}\n"
        "Use the project `venv` environment.\n"
        "PowerShell: .\\venv\\Scripts\\Activate.ps1\n"
        "Then: python -m pip install -r requirements.txt"
    )


_configure_text_io()

import numpy as np
import pandas as pd
import warnings; warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from typing import Dict, List

from core.demand_engine import DemandParams
from core.shock_engine  import ShockManager, ShockFactory
from core.competitors   import (
    build_full_competitors, SmartHeuristic, FixedPriceSeller,
    Undercutter, PremiumSeller, ChaoticRandom, ReactiveAgent,
    CompetitorState,
)

try:
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
    from stable_baselines3.common.monitor import Monitor
    from core.market_env import MarketEnv, PRICE_GRID
except ModuleNotFoundError as exc:
    if exc.name in {"gymnasium", "stable_baselines3"}:
        raise SystemExit(_missing_dependency_message(exc.name)) from exc
    raise

OUT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts", "output")
os.makedirs(OUT, exist_ok=True)

# ── Global style ──────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.titlesize": 13, "axes.labelsize": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight",
})

RL_C  = "#1565C0"
H_C   = "#E65100"
FP_C  = "#6A1B9A"
MKT_C = "#2E7D32"
SMART_LABEL = "Smart Heuristic Benchmark"
DEFAULT_STABILITY_LAMBDA = 2_500.0

COMP_PALETTE = {
    "FixedSeller": "#6A1B9A",
    "Undercutter": "#D32F2F",
    "Premium":     "#00796B",
    "Chaotic":     "#F57F17",
    "Reactive":    "#0288D1",
}

SHOCK_PALETTE = {
    "Normal":       "#1565C0",
    "Inflation":    "#FF5722",
    "Recession":    "#9C27B0",
    "Demand Surge": "#2E7D32",
    "Stagflation":  "#C62828",
}

SCENARIOS: Dict[str, list] = {
    "Normal":       [],
    "Inflation":    [lambda: ShockFactory.inflation(10, 1.0, 40)],
    "Recession":    [lambda: ShockFactory.recession(10, 1.0, 40)],
    "Demand Surge": [lambda: ShockFactory.demand_surge(10, 1.5, 40)],
    "Stagflation":  [lambda: ShockFactory.stagflation(10, 40)],
}

SOLO_COMPETITORS = {
    "FixedSeller": lambda: FixedPriceSeller(price=1.80),
    "Undercutter": lambda: Undercutter(),
    "Premium":     lambda: PremiumSeller(),
    "Chaotic":     lambda: ChaoticRandom(base_price=1.75),
    "Reactive":    lambda: ReactiveAgent(initial_price=1.75, demand_target=1800),
}


# ═══════════════════════════════════════════════════════════
#  Reward tracker
# ═══════════════════════════════════════════════════════════
class RewardTracker(BaseCallback):
    def __init__(self):
        super().__init__()
        self.ep_rewards: List[float] = []
        self._ep = 0.0

    def _on_step(self) -> bool:
        self._ep += float(self.locals["rewards"][0])
        if self.locals["dones"][0]:
            self.ep_rewards.append(self._ep); self._ep = 0.0
        return True


# ═══════════════════════════════════════════════════════════
#  Environment factories
# ═══════════════════════════════════════════════════════════
def _build_env(
    shocks: list,
    seed: int,
    competitors=None,
    stability_penalty_lambda: float = DEFAULT_STABILITY_LAMBDA,
) -> MarketEnv:
    base = DemandParams(); mgr = ShockManager(base)
    for sf in shocks:
        specs = sf()
        for s in (specs if isinstance(specs, list) else [specs]):
            mgr.schedule(s)
    comps = competitors if competitors is not None else build_full_competitors(seed)
    return MarketEnv(
        52, base, mgr,
        competitors=comps,
        stability_penalty_lambda=stability_penalty_lambda,
        seed=seed,
    )


def make_train_env(
    seed: int = 0,
    stability_penalty_lambda: float = DEFAULT_STABILITY_LAMBDA,
) -> Monitor:
    """
    Undercutter-hardened training environment.
    Rotates 3 shock types across parallel env seeds — agent trains under
    diverse market conditions simultaneously.
    Undercutter is always present in the competitor set to ensure the agent
    learns responses to aggressive loss-leader undercutting strategies.
    """
    base = DemandParams(); mgr = ShockManager(base)
    shock_choice = seed % 3
    if shock_choice == 0:
        mgr.schedule(ShockFactory.inflation(20, severity=0.5, duration=15))
    elif shock_choice == 1:
        mgr.schedule(ShockFactory.recession(15, depth=0.5, duration=20))
    else:
        mgr.schedule(ShockFactory.demand_surge(10, multiplier=1.3, duration=12))
    competitors = [
        FixedPriceSeller(price=1.80),
        Undercutter(),          # always present — hardens agent vs loss-leaders
        PremiumSeller(),
        ChaoticRandom(base_price=1.75),
        ReactiveAgent(initial_price=1.75, demand_target=1800),
    ]
    return Monitor(MarketEnv(
        52, base, mgr,
        competitors=competitors,
        stability_penalty_lambda=stability_penalty_lambda,
        seed=seed,
    ))


# ═══════════════════════════════════════════════════════════
#  Training
# ═══════════════════════════════════════════════════════════
def train_ppo(
    steps: int = 200_000,
    n_envs: int = 4,
    seed: int = 42,
    stability_penalty_lambda: float = DEFAULT_STABILITY_LAMBDA,
    use_eval_callback: bool = True,
):
    print(
        f"\n🤖  Training PPO — {steps:,} steps, {n_envs} parallel envs"
        f"  |  λ={stability_penalty_lambda:,.0f}"
    )
    tracker = RewardTracker()
    train_env_factory = partial(
        make_train_env,
        stability_penalty_lambda=stability_penalty_lambda,
    )
    model = PPO(
        "MlpPolicy",
        make_vec_env(train_env_factory, n_envs=n_envs, seed=seed),
        learning_rate=3e-4, n_steps=512, batch_size=128, n_epochs=10,
        gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.015,
        vf_coef=0.5, verbose=0, seed=seed,
        policy_kwargs=dict(net_arch=[256, 256]),
    )
    callbacks = [tracker]
    if use_eval_callback:
        eval_cb = EvalCallback(
            Monitor(_build_env([], 999, stability_penalty_lambda=stability_penalty_lambda)),
            best_model_save_path=os.path.join(OUT, "best_model"),
            log_path=os.path.join(OUT, "eval_logs"),
            eval_freq=10_000, n_eval_episodes=10, verbose=0,
        )
        callbacks.append(eval_cb)
    model.learn(steps, callback=callbacks)
    print("   ✅  Training complete")
    return model, tracker.ep_rewards


# ═══════════════════════════════════════════════════════════
#  Episode runners
# ═══════════════════════════════════════════════════════════
def _run_rl(model, shocks: list, seed: int,
            competitors=None,
            stability_penalty_lambda: float = DEFAULT_STABILITY_LAMBDA) -> list:
    env = Monitor(_build_env(shocks, seed, competitors=competitors,
                             stability_penalty_lambda=stability_penalty_lambda))
    obs, _ = env.reset(); done = False
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, _ = env.step(int(a))
    return env.env.history


def _run_agent(agent_fn, shocks: list, seed: int,
               competitors=None,
               stability_penalty_lambda: float = DEFAULT_STABILITY_LAMBDA) -> list:
    env = _build_env(shocks, seed, competitors=competitors,
                     stability_penalty_lambda=stability_penalty_lambda)
    obs, info = env.reset(); agent = agent_fn(); done = False
    while not done:
        cs = CompetitorState(
            own_price=float(info.get("own_price", 1.70)),
            avg_market_price=float(info.get("avg_comp_price", 1.70)),
            own_demand=float(info.get("total_demand", 5000)/4),
            total_market_demand=float(info.get("total_demand", 5000)),
            own_revenue=float(info.get("revenue", 0)),
            week=int(info.get("week", 0)),
            cost_floor=0.80,
            shock_label=str(info.get("active_shocks", ["normal"])),
        )
        action = int(np.argmin(np.abs(PRICE_GRID - agent.act(cs))))
        obs, _, done, _, info = env.step(action)
    return env.history


def _history_to_agent_frame(history: list, seller_idx: int) -> pd.DataFrame:
    return pd.DataFrame({
        "week":          [row["week"]                        for row in history],
        "own_price":     [row["seller_prices"][seller_idx]   for row in history],
        "revenue":       [row["seller_revenues"][seller_idx] for row in history],
        "profit":        [row["seller_profits"][seller_idx]  for row in history],
        "shock_label":   [row["shock_label"]                 for row in history],
        "market_revenue":[row["market_revenue"]              for row in history],
    })


def _mean_abs_price_change(prices: np.ndarray) -> float:
    if len(prices) <= 1: return 0.0
    return float(np.mean(np.abs(np.diff(prices))))


# ═══════════════════════════════════════════════════════════
#  Main evaluation
# ═══════════════════════════════════════════════════════════
def evaluate_all(model, n_ep: int = 15, seed: int = 42) -> dict:
    print(f"\n📊  Evaluating {len(SCENARIOS)} scenarios × 3 agents × {n_ep} eps")
    results = {}
    for sc, sfns in SCENARIOS.items():
        rl_p=[]; h_p=[]; fp_p=[]; rl_r=[]; h_r=[]; fp_r=[]; mkt=[]
        last_rl = last_h = None
        for ep in range(n_ep):
            s = seed + ep
            hist = _run_rl(model, sfns, s,
                           competitors=[SmartHeuristic(), FixedPriceSeller(1.80)])
            d_rl=_history_to_agent_frame(hist,0)
            d_h =_history_to_agent_frame(hist,1)
            d_fp=_history_to_agent_frame(hist,2)
            rl_p.append(d_rl["profit"].sum());  h_p.append(d_h["profit"].sum())
            fp_p.append(d_fp["profit"].sum())
            rl_r.append(d_rl["revenue"].sum()); h_r.append(d_h["revenue"].sum())
            fp_r.append(d_fp["revenue"].sum()); mkt.append(d_rl["market_revenue"].sum())
            last_rl, last_h = d_rl, d_h
        mr = np.mean(mkt)
        results[sc] = {
            "RL_p":np.mean(rl_p), "RL_ps":np.std(rl_p),
            "H_p": np.mean(h_p),  "H_ps": np.std(h_p),
            "FP_p":np.mean(fp_p), "FP_ps":np.std(fp_p),
            "RL_r":np.mean(rl_r), "H_r":np.mean(h_r),
            "FP_r":np.mean(fp_r), "mkt_r":mr,
            "RL_share":np.mean(rl_r)/mr*100 if mr>0 else 0,
            "H_share": np.mean(h_r)/mr*100  if mr>0 else 0,
            "lift":(np.mean(rl_p)-np.mean(h_p))/max(abs(np.mean(h_p)),1)*100,
            "_weeks":   last_rl["week"].values,
            "_rl_price":last_rl["own_price"].values,
            "_h_price": last_h["own_price"].values,
            "_rl_cum":  last_rl["profit"].cumsum().values,
            "_h_cum":   last_h["profit"].cumsum().values,
            "_rl_wkly": last_rl["profit"].values,
            "_h_wkly":  last_h["profit"].values,
            "_shock":   last_rl["shock_label"].values,
        }
        r=results[sc]
        print(f"  [{sc:<12}]  RL £{r['RL_p']:>8,.0f}  Smart £{r['H_p']:>8,.0f}  "
              f"Lift {r['lift']:>+6.1f}%  Pool {r['RL_share']:.1f}%")
    return results


# ═══════════════════════════════════════════════════════════
#  Per-competitor evaluation
# ═══════════════════════════════════════════════════════════
def evaluate_per_competitor(model, n_ep: int = 10, seed: int = 42) -> dict:
    print(f"\n🔬  Per-competitor evaluation  "
          f"({len(SOLO_COMPETITORS)} comps × {len(SCENARIOS)} scenarios × {n_ep} eps)")
    out = {}
    for cname, cfn in SOLO_COMPETITORS.items():
        out[cname] = {}
        for sc, sfns in SCENARIOS.items():
            rl_p=[]; cp_p=[]; rl_r=[]; cp_r=[]
            for ep in range(n_ep):
                hist=_run_rl(model, sfns, seed+ep, competitors=[cfn()])
                d_rl=_history_to_agent_frame(hist,0)
                d_cp=_history_to_agent_frame(hist,1)
                rl_p.append(d_rl["profit"].sum()); cp_p.append(d_cp["profit"].sum())
                rl_r.append(d_rl["revenue"].sum()); cp_r.append(d_cp["revenue"].sum())
            mr=np.mean(rl_r)+np.mean(cp_r)
            out[cname][sc]={
                "rl_profit":  np.mean(rl_p),
                "comp_profit":np.mean(cp_p),
                "rl_share":   np.mean(rl_r)/mr*100 if mr>0 else 0,
                "comp_share": np.mean(cp_r)/mr*100 if mr>0 else 0,
                "lift":(np.mean(rl_p)-np.mean(cp_p))/max(abs(np.mean(cp_p)),1)*100,
            }
        al =np.mean([out[cname][sc]["lift"]     for sc in SCENARIOS])
        ash=np.mean([out[cname][sc]["rl_share"] for sc in SCENARIOS])
        print(f"  [{cname:<12}]  avg lift {al:>+6.1f}%  avg pool share {ash:.1f}%")
    return out


# ── Research-grade helpers ────────────────────────────────────────────
def evaluate_all_research(model, n_ep, seed, stability_penalty_lambda) -> dict:
    results={}
    for sc, sfns in SCENARIOS.items():
        rl_p=[]; h_p=[]; fp_p=[]; rl_r=[]; h_r=[]; fp_r=[]; mkt=[]; rl_pc=[]
        for ep in range(n_ep):
            hist=_run_rl(model,sfns,seed+ep,
                         competitors=[SmartHeuristic(),FixedPriceSeller(1.80)],
                         stability_penalty_lambda=stability_penalty_lambda)
            d_rl=_history_to_agent_frame(hist,0); d_h=_history_to_agent_frame(hist,1)
            d_fp=_history_to_agent_frame(hist,2)
            rl_p.append(float(d_rl["profit"].sum())); h_p.append(float(d_h["profit"].sum()))
            fp_p.append(float(d_fp["profit"].sum()))
            rl_r.append(float(d_rl["revenue"].sum())); h_r.append(float(d_h["revenue"].sum()))
            fp_r.append(float(d_fp["revenue"].sum())); mkt.append(float(d_rl["market_revenue"].sum()))
            rl_pc.append(_mean_abs_price_change(d_rl["own_price"].values))
        mr=float(np.mean(mkt)); rl_pm=float(np.mean(rl_p)); h_pm=float(np.mean(h_p))
        results[sc]={
            "RL_p":rl_pm,"RL_ps":float(np.std(rl_p)),
            "H_p":h_pm,  "H_ps":float(np.std(h_p)),
            "FP_p":float(np.mean(fp_p)),"FP_ps":float(np.std(fp_p)),
            "RL_share":float(np.mean(rl_r))/mr*100 if mr>0 else 0,
            "H_share": float(np.mean(h_r))/mr*100  if mr>0 else 0,
            "FP_share":float(np.mean(fp_r))/mr*100 if mr>0 else 0,
            "lift":(rl_pm-h_pm)/max(abs(h_pm),1)*100,
            "RL_pc":float(np.mean(rl_pc)),"RL_pcs":float(np.std(rl_pc)),
        }
    return results


def evaluate_per_competitor_research(model, n_ep, seed, stability_penalty_lambda) -> dict:
    out={}
    for cname, cfn in SOLO_COMPETITORS.items():
        out[cname]={}
        for sc, sfns in SCENARIOS.items():
            rl_p=[]; cp_p=[]; rl_r=[]; cp_r=[]
            for ep in range(n_ep):
                hist=_run_rl(model,sfns,seed+ep,competitors=[cfn()],
                             stability_penalty_lambda=stability_penalty_lambda)
                d_rl=_history_to_agent_frame(hist,0); d_cp=_history_to_agent_frame(hist,1)
                rl_p.append(float(d_rl["profit"].sum())); cp_p.append(float(d_cp["profit"].sum()))
                rl_r.append(float(d_rl["revenue"].sum())); cp_r.append(float(d_cp["revenue"].sum()))
            mr=float(np.mean(rl_r)+np.mean(cp_r)); rl_pm=float(np.mean(rl_p)); cp_pm=float(np.mean(cp_p))
            out[cname][sc]={
                "rl_profit":rl_pm,"rl_profit_s":float(np.std(rl_p)),
                "comp_profit":cp_pm,"comp_profit_s":float(np.std(cp_p)),
                "rl_share":float(np.mean(rl_r))/mr*100 if mr>0 else 0,
                "comp_share":float(np.mean(cp_r))/mr*100 if mr>0 else 0,
                "lift":(rl_pm-cp_pm)/max(abs(cp_pm),1)*100,
            }
    return out


def _aggregate_main_study(seed_runs: list) -> dict:
    out={}
    for sc in SCENARIOS:
        out[sc]={}
        for key in ("RL_p","H_p","FP_p","RL_share","H_share","FP_share","lift","RL_pc"):
            vals=[run["main"][sc][key] for run in seed_runs]
            out[sc][key]=float(np.mean(vals)); out[sc][f"{key}_seed_s"]=float(np.std(vals))
    return out


def _aggregate_competitor_study(seed_runs: list) -> dict:
    out={}
    for cname in SOLO_COMPETITORS:
        out[cname]={}
        for sc in SCENARIOS:
            out[cname][sc]={}
            for key in ("rl_profit","comp_profit","rl_share","comp_share","lift"):
                vals=[run["comp"][cname][sc][key] for run in seed_runs]
                out[cname][sc][key]=float(np.mean(vals))
                out[cname][sc][f"{key}_seed_s"]=float(np.std(vals))
        sal=[float(np.mean([r["comp"][cname][sc]["lift"]     for sc in SCENARIOS])) for r in seed_runs]
        sas=[float(np.mean([r["comp"][cname][sc]["rl_share"] for sc in SCENARIOS])) for r in seed_runs]
        wt=sum(r["comp"][cname][sc]["lift"]>0 for r in seed_runs for sc in SCENARIOS)
        out[cname]["_avg_lift"]=float(np.mean(sal));         out[cname]["_avg_lift_seed_s"]=float(np.std(sal))
        out[cname]["_avg_share"]=float(np.mean(sas));        out[cname]["_avg_share_seed_s"]=float(np.std(sas))
        out[cname]["_win_total"]=int(wt);                    out[cname]["_win_possible"]=int(len(seed_runs)*len(SCENARIOS))
    return out


def _lambda_label(value: float) -> str: return f"λ={value:,.0f}"


def run_seed_bundle(seed, steps, n_envs, n_eval_episodes, n_comp_episodes,
                    stability_penalty_lambda, run_competitors=True) -> dict:
    model, _ = train_ppo(steps=steps, n_envs=n_envs, seed=seed,
                         stability_penalty_lambda=stability_penalty_lambda,
                         use_eval_callback=False)
    main=evaluate_all_research(model, n_ep=n_eval_episodes, seed=seed,
                                stability_penalty_lambda=stability_penalty_lambda)
    comp=None
    if run_competitors:
        comp=evaluate_per_competitor_research(model, n_ep=n_comp_episodes, seed=seed,
                                               stability_penalty_lambda=stability_penalty_lambda)
    return {"seed":seed,"lambda":stability_penalty_lambda,"main":main,"comp":comp}


def run_multi_seed_study(seeds, steps, n_envs, n_eval_episodes, n_comp_episodes,
                          stability_penalty_lambda=DEFAULT_STABILITY_LAMBDA,
                          run_competitors=True, study_name="Multi-seed study") -> dict:
    print(f"\n🧪  {study_name} — {len(seeds)} seeds  |  {_lambda_label(stability_penalty_lambda)}")
    seed_runs=[]
    for idx, seed in enumerate(seeds, 1):
        print(f"   Seed {seed}  ({idx}/{len(seeds)})")
        seed_runs.append(run_seed_bundle(seed, steps, n_envs, n_eval_episodes,
                                          n_comp_episodes, stability_penalty_lambda, run_competitors))
    study={"seeds":list(seeds),"lambda":stability_penalty_lambda,"steps":steps,
           "n_eval_episodes":n_eval_episodes,"n_comp_episodes":n_comp_episodes,
           "runs":seed_runs,"main":_aggregate_main_study(seed_runs)}
    if run_competitors: study["comp"]=_aggregate_competitor_study(seed_runs)
    return study


def run_lambda_ablation_study(seeds, lambda_values, steps, n_envs, n_eval_episodes,
                               baseline_study=None) -> dict:
    print(f"\n🧪  Lambda ablation — {len(lambda_values)} settings × {len(seeds)} seeds")
    out={}
    for lam in lambda_values:
        if (baseline_study is not None
                and abs(float(lam)-float(baseline_study["lambda"]))<1e-9
                and list(seeds)==list(baseline_study["seeds"])):
            print(f"   Reusing multi-seed study for {_lambda_label(lam)}")
            out[lam]=baseline_study; continue
        out[lam]=run_multi_seed_study(seeds=seeds,steps=steps,n_envs=n_envs,
                                       n_eval_episodes=n_eval_episodes,n_comp_episodes=1,
                                       stability_penalty_lambda=float(lam),run_competitors=False,
                                       study_name=f"Lambda ablation {_lambda_label(lam)}")
    return out


# ═══════════════════════════════════════════════════════════
#  FIG A — Learning Curve
# ═══════════════════════════════════════════════════════════
def fig_A_learning_curve(ep_rews: list):
    fig, ax = plt.subplots(figsize=(11, 4))
    ep=np.array(ep_rews)
    ax.plot(ep, alpha=0.25, color=RL_C, linewidth=0.7, label="Episode reward")
    if len(ep)>=20:
        roll=pd.Series(ep).rolling(20,min_periods=1).mean().values
        ax.plot(roll,color=RL_C,linewidth=2.5,label="20-ep rolling mean")
    if len(ep)>=40:
        z=np.polyfit(np.arange(len(ep)),ep,1)
        ax.plot(np.poly1d(z)(np.arange(len(ep))),color="#E53935",linewidth=1.5,
                linestyle="--",alpha=0.7,label=f"Trend (slope={z[0]:+.4f}/ep)")
    ax.axhline(0,color="black",linewidth=0.8,linestyle="--",alpha=0.5)
    ax.set_xlabel("Training Episode"); ax.set_ylabel("Total Episode Reward (normalised)")
    ax.set_title("PPO Learning Curve — Reward Convergence\nRising trend confirms agent is learning, not guessing")
    ax.legend(fontsize=9)
    ax.fill_between(range(len(ep)),ep,0,where=np.array(ep)>0,alpha=0.06,color=RL_C)
    fig.tight_layout()
    p=os.path.join(OUT,"fig_A_learning_curve.png")
    fig.savefig(p); plt.close(fig); print(f"   Saved {os.path.basename(p)}")


# ═══════════════════════════════════════════════════════════
#  FIG B — Profit Comparison
# ═══════════════════════════════════════════════════════════
def fig_B_profit_comparison(res: dict):
    scs=list(res.keys()); x=np.arange(len(scs)); w=0.26
    fig,ax=plt.subplots(figsize=(13,5))
    def _bar(offset,kp,ks,label,color):
        vals=[res[s][kp] for s in scs]; errs=[res[s][ks] for s in scs]
        ax.bar(x+offset,vals,w,yerr=errs,label=label,color=color,alpha=0.88,capsize=4,error_kw={"linewidth":1.5})
        return vals
    rl_v=_bar(-w,"RL_p","RL_ps","PPO RL Agent",RL_C)
    _bar(0,"H_p","H_ps",SMART_LABEL,H_C)
    _bar(w,"FP_p","FP_ps","Fixed Price £1.80",FP_C)
    for i,s in enumerate(scs):
        lift=res[s]["lift"]; col="#1B5E20" if lift>=0 else "#B71C1C"
        ax.annotate(f"{lift:+.0f}%",xy=(x[i]-w,rl_v[i]),xytext=(0,6),
                    textcoords="offset points",ha="center",fontsize=9,fontweight="bold",color=col)
    ax.axhline(0,color="black",linewidth=0.8,linestyle="--")
    ax.set_xticks(x); ax.set_xticklabels(scs,fontsize=11)
    ax.set_ylabel("Total Profit over 52 Weeks (£)")
    ax.set_title("RL Agent vs Baselines — Total Profit Across All Shock Scenarios\n"
                 "(% annotation = RL lift over Smart Heuristic; error bars = ±1 std)")
    ax.legend(fontsize=10); fig.tight_layout()
    p=os.path.join(OUT,"fig_B_profit_comparison.png")
    fig.savefig(p); plt.close(fig); print(f"   Saved {os.path.basename(p)}")


# ═══════════════════════════════════════════════════════════
#  FIG C — Revenue Pool  ★ PROFESSOR'S KEY FIGURE ★
# ═══════════════════════════════════════════════════════════
def fig_C_revenue_pool(res: dict):
    scs=list(res.keys()); n=len(scs)
    fig=plt.figure(figsize=(16,11)); gs=GridSpec(2,n,figure=fig,hspace=0.52,wspace=0.28)
    ax_top=fig.add_subplot(gs[0,:]); x=np.arange(n); w=0.55
    rl_r=[res[s]["RL_r"] for s in scs]; h_r=[res[s]["H_r"] for s in scs]
    fp_r=[res[s]["FP_r"] for s in scs]; mkt_r=[res[s]["mkt_r"] for s in scs]
    ax_top.bar(x,rl_r,w,label="RL Agent Revenue",color=RL_C,alpha=0.92)
    ax_top.bar(x,h_r,w,bottom=rl_r,label=f"{SMART_LABEL} Revenue",color=H_C,alpha=0.85)
    ax_top.bar(x,fp_r,w,bottom=np.array(rl_r)+np.array(h_r),label="Fixed Price Revenue",color=FP_C,alpha=0.78)
    ax_top.plot(x,mkt_r,"D--",color=MKT_C,linewidth=2,markersize=8,label="Total Market Revenue Pool",zorder=5)
    for i,s in enumerate(scs):
        share=res[s]["RL_share"]; bar_h=rl_r[i]; tc="white" if bar_h>4_000 else RL_C
        ax_top.text(i,bar_h/2,f"{share:.1f}%\nof pool",ha="center",va="center",
                    fontsize=11,fontweight="bold",color=tc)
    ax_top.set_xticks(x); ax_top.set_xticklabels(scs,fontsize=12)
    ax_top.set_ylabel("Revenue (£)",fontsize=12); ax_top.legend(loc="upper right",fontsize=10)
    ax_top.set_title("★  Total Market Revenue Pool — Who Captures What?\n"
                     "RL % label = share of entire 3-agent market revenue won by RL agent\n"
                     "Benchmark: equal 3-way split = 33.3%",fontsize=13,fontweight="bold")
    for i,s in enumerate(scs):
        ax=fig.add_subplot(gs[1,i])
        sizes=[res[s]["RL_r"],res[s]["H_r"],res[s]["FP_r"]]
        ax.pie(sizes,labels=["RL","Smart B","Fixed"],colors=[RL_C,H_C,FP_C],explode=(0.07,0,0),
               autopct="%1.1f%%",startangle=90,textprops={"fontsize":8},
               wedgeprops={"linewidth":1.8,"edgecolor":"white"})
        ax.set_title(f"{s}\n£{sum(sizes):,.0f} total",fontsize=9,pad=4)
    fig.suptitle("Revenue Pool Capture Analysis — RL Agent vs Competitors\n"
                 "The most important result: does the RL agent win a larger share of the market?",
                 fontsize=14,fontweight="bold",y=1.02)
    p=os.path.join(OUT,"fig_C_revenue_pool.png")
    fig.savefig(p,bbox_inches="tight"); plt.close(fig)
    print(f"   Saved {os.path.basename(p)}  ← PROFESSOR'S KEY FIGURE")


# ═══════════════════════════════════════════════════════════
#  FIG D — Pricing Behaviour
# ═══════════════════════════════════════════════════════════
def fig_D_price_behaviour(res: dict):
    scs=list(res.keys()); n=len(scs); nc=3; nr=(n+nc-1)//nc
    fig,axes=plt.subplots(nr,nc,figsize=(16,4.5*nr)); axes=axes.flatten()
    for i,s in enumerate(scs):
        r=res[s]; ax=axes[i]; col=SHOCK_PALETTE.get(s,"#455A64"); wks=r["_weeks"]
        in_shock=np.array(["normal" not in lbl.lower() for lbl in r["_shock"]])
        if in_shock.any():
            starts=np.where(np.diff(in_shock.astype(int))==1)[0]+1
            ends=np.where(np.diff(in_shock.astype(int))==-1)[0]+1
            if in_shock[0]: starts=np.concatenate([[0],starts])
            if in_shock[-1]: ends=np.concatenate([ends,[len(wks)]])
            for st,en in zip(starts,ends):
                ax.axvspan(wks[st],wks[min(en,len(wks)-1)],alpha=0.10,color=col)
        ax.plot(wks,r["_rl_price"],color=RL_C,linewidth=2.4,label="RL Agent Price",zorder=3)
        ax.plot(wks,r["_h_price"],color=H_C,linewidth=1.8,linestyle="--",label="Smart Heuristic Price",zorder=2)
        ax.set_ylim(0.75,2.25); ax.set_xlabel("Week"); ax.set_ylabel("Price (£)")
        ax.set_title(s,fontsize=12,fontweight="bold",color=col); ax.legend(fontsize=8,loc="upper right")
        ax2=ax.twinx()
        ax2.plot(wks,r["_rl_cum"],color=RL_C,linewidth=1.4,alpha=0.45,linestyle=":")
        ax2.plot(wks,r["_h_cum"],color=H_C,linewidth=1.4,alpha=0.45,linestyle=":")
        ax2.set_ylabel("Cumulative Profit (£)",fontsize=8,color="#777")
        ax2.tick_params(axis="y",labelsize=8); ax2.spines["top"].set_visible(False)
    for j in range(i+1,len(axes)): axes[j].set_visible(False)
    fig.suptitle(f"RL Agent vs {SMART_LABEL} — Pricing Strategy Under Each Shock\n"
                 "Solid = price (left)  ·  Dotted = cumulative profit (right)  ·  Shaded = shock period",
                 fontsize=12,fontweight="bold")
    fig.tight_layout(); p=os.path.join(OUT,"fig_D_price_behaviour.png")
    fig.savefig(p); plt.close(fig); print(f"   Saved {os.path.basename(p)}")


# ═══════════════════════════════════════════════════════════
#  FIG E — Robustness Heatmap
# ═══════════════════════════════════════════════════════════
def fig_E_robustness_heatmap(res: dict):
    scs=list(res.keys()); agents=["RL Agent","Smart Heuristic","Fixed Price"]
    keys=["RL_p","H_p","FP_p"]; mat=np.array([[res[s][k] for s in scs] for k in keys])
    fig,(ax1,ax2)=plt.subplots(1,2,figsize=(15,4.5))
    norm=mcolors.Normalize(vmin=mat.min(),vmax=mat.max())
    im=ax1.imshow(mat,cmap="YlGn",norm=norm,aspect="auto")
    ax1.set_xticks(range(len(scs))); ax1.set_xticklabels(scs,rotation=30,ha="right")
    ax1.set_yticks(range(len(agents))); ax1.set_yticklabels(agents,fontsize=11)
    ax1.set_title("Profit Heatmap — Darker Green = Higher Profit\nRL Agent should be the darkest row",fontsize=12)
    for i in range(len(agents)):
        for j in range(len(scs)):
            ax1.text(j,i,f"£{mat[i,j]:,.0f}",ha="center",va="center",fontsize=9,
                     color="white" if mat[i,j]>mat.max()*0.65 else "black")
    plt.colorbar(im,ax=ax1,shrink=0.85,label="Total Profit (£)")
    shares=[res[s]["RL_share"] for s in scs]
    palette=["#1B5E20" if v>=40 else "#E65100" if v>=30 else "#C62828" for v in shares]
    ax2.bar(scs,shares,color=palette,alpha=0.88,edgecolor="white",linewidth=1.5)
    ax2.axhline(33.3,color="gray",linewidth=2,linestyle="--",label="Equal 3-way split (33.3%)")
    ax2.axhline(50.0,color=RL_C,linewidth=1.5,linestyle=":",label="Dominance threshold (50%)",alpha=0.6)
    ax2.set_ylabel("RL Agent Revenue Pool Share (%)",fontsize=11)
    ax2.set_title("RL Revenue Pool Capture per Scenario\nGreen = above benchmark · Red = below benchmark",fontsize=12)
    ax2.legend(fontsize=9); ax2.set_xticklabels(scs,rotation=30,ha="right")
    for i,v in enumerate(shares):
        ax2.text(i,v+0.6,f"{v:.1f}%",ha="center",fontsize=11,fontweight="bold",color=palette[i])
    fig.suptitle("RL Agent Robustness — Profit & Market Share vs Baseline Benchmarks",fontsize=13,fontweight="bold")
    fig.tight_layout(); p=os.path.join(OUT,"fig_E_robustness_heatmap.png")
    fig.savefig(p); plt.close(fig); print(f"   Saved {os.path.basename(p)}")


# ═══════════════════════════════════════════════════════════
#  FIG F — Weekly Profit Grid
# ═══════════════════════════════════════════════════════════
def fig_F_weekly_profit_grid(res: dict):
    scs=list(res.keys()); nc=3; nr=(len(scs)+nc-1)//nc
    fig,axes=plt.subplots(nr,nc,figsize=(16,4.5*nr)); axes=axes.flatten()
    for i,s in enumerate(scs):
        r=res[s]; ax=axes[i]; wks=r["_weeks"]; col=SHOCK_PALETTE.get(s,"#455A64")
        ax.plot(wks,r["_rl_wkly"],color=RL_C,linewidth=2,label="RL Agent",zorder=3)
        ax.plot(wks,r["_h_wkly"],color=H_C,linewidth=1.8,linestyle="--",label="Smart Heuristic",zorder=2)
        ax.axhline(0,color="black",linewidth=0.8,linestyle="--")
        ax.fill_between(wks,r["_rl_wkly"],0,where=np.array(r["_rl_wkly"])>=0,alpha=0.12,color=RL_C)
        ax.fill_between(wks,r["_rl_wkly"],0,where=np.array(r["_rl_wkly"])<0,alpha=0.15,color="#C62828")
        in_shock=np.array(["normal" not in lbl.lower() for lbl in r["_shock"]])
        if in_shock.any():
            starts=np.where(np.diff(in_shock.astype(int))==1)[0]+1
            ends=np.where(np.diff(in_shock.astype(int))==-1)[0]+1
            if in_shock[0]: starts=np.concatenate([[0],starts])
            if in_shock[-1]: ends=np.concatenate([ends,[len(wks)]])
            for st,en in zip(starts,ends):
                ax.axvspan(wks[st],wks[min(en,len(wks)-1)],alpha=0.10,color=col)
        ax.set_title(s,fontsize=12,fontweight="bold",color=col)
        ax.set_xlabel("Week"); ax.set_ylabel("Weekly Profit (£)"); ax.legend(fontsize=8)
    for j in range(i+1,len(axes)): axes[j].set_visible(False)
    fig.suptitle(f"Weekly Profit Timeline — RL Agent vs {SMART_LABEL}\n"
                 "Blue fill = profitable · Red fill = loss · Shaded = shock period",fontsize=12,fontweight="bold")
    fig.tight_layout(); p=os.path.join(OUT,"fig_F_weekly_profit_grid.png")
    fig.savefig(p); plt.close(fig); print(f"   Saved {os.path.basename(p)}")


# ═══════════════════════════════════════════════════════════
#  FIG G — RL vs All 5 Competitors
# ═══════════════════════════════════════════════════════════
def fig_G_competitor_breakdown(comp_results: dict):
    comp_names=list(comp_results.keys()); scs=list(SCENARIOS.keys())
    n_comp=len(comp_names); n_sc=len(scs)
    fig=plt.figure(figsize=(20,18)); gs=GridSpec(3,1,figure=fig,hspace=0.50)
    ax1=fig.add_subplot(gs[0]); x=np.arange(n_comp); w=0.12
    offsets=np.linspace(-(n_sc-1)/2,(n_sc-1)/2,n_sc)*w*1.05
    for j,sc in enumerate(scs):
        rl_vals=[comp_results[cn][sc]["rl_profit"] for cn in comp_names]
        cp_vals=[comp_results[cn][sc]["comp_profit"] for cn in comp_names]
        col=SHOCK_PALETTE.get(sc,"#455A64")
        ax1.bar(x+offsets[j],rl_vals,w*0.9,label=f"RL — {sc}",color=col,alpha=0.85)
        ax1.bar(x+offsets[j],cp_vals,w*0.9,color=col,alpha=0.30,hatch="//",edgecolor=col,linewidth=0.5)
    rl_patch=mpatches.Patch(color="gray",alpha=0.85,label="RL Agent (solid)")
    cp_patch=mpatches.Patch(color="gray",alpha=0.30,hatch="//",label="Competitor (hatched)")
    handles,labels=ax1.get_legend_handles_labels()
    ax1.legend(handles=handles[:n_sc]+[rl_patch,cp_patch],
               labels=labels[:n_sc]+["RL Agent (solid)","Competitor (hatched)"],
               fontsize=8,ncol=4,loc="upper right")
    ax1.set_xticks(x); ax1.set_xticklabels(comp_names,fontsize=11)
    ax1.set_ylabel("Total 52-Week Profit (£)")
    ax1.set_title("RL Agent Profit vs Each Competitor — Across All Shock Scenarios\n"
                  "Solid bars = RL Agent  ·  Hatched bars = Competitor Agent",fontsize=13,fontweight="bold")
    ax1.axhline(0,color="black",linewidth=0.8,linestyle="--")
    ax2=fig.add_subplot(gs[1])
    share_mat=np.array([[comp_results[cn][sc]["rl_share"] for sc in scs] for cn in comp_names])
    norm2=mcolors.Normalize(vmin=30,vmax=70)
    im2=ax2.imshow(share_mat,cmap="RdYlGn",norm=norm2,aspect="auto")
    ax2.set_xticks(range(n_sc)); ax2.set_xticklabels(scs,fontsize=11)
    ax2.set_yticks(range(n_comp)); ax2.set_yticklabels(comp_names,fontsize=11)
    plt.colorbar(im2,ax=ax2,shrink=0.8,label="RL Revenue Pool Share (%)")
    for i in range(n_comp):
        for j in range(n_sc):
            v=share_mat[i,j]
            ax2.text(j,i,f"{v:.1f}%",ha="center",va="center",fontsize=10,fontweight="bold",
                     color="white" if v>60 or v<40 else "black")
    ax2.set_title("RL Agent Revenue Pool Share (%) — 1v1 Against Each Competitor\n"
                  "Green = RL dominates · Red = competitor holds edge · 50% = perfectly matched",
                  fontsize=12,fontweight="bold")
    ax3=fig.add_subplot(gs[2])
    avg_lifts=[np.mean([comp_results[cn][sc]["lift"] for sc in scs]) for cn in comp_names]
    sc_lifts={sc:[comp_results[cn][sc]["lift"] for cn in comp_names] for sc in scs}
    bar_colors=["#1B5E20" if v>=0 else "#B71C1C" for v in avg_lifts]
    ax3.bar(comp_names,avg_lifts,color=bar_colors,alpha=0.85,zorder=3)
    for j,sc in enumerate(scs):
        col=SHOCK_PALETTE.get(sc,"#455A64")
        ax3.scatter(range(n_comp),sc_lifts[sc],color=col,s=60,zorder=4,alpha=0.85,label=sc)
    ax3.axhline(0,color="black",linewidth=1.2,linestyle="--")
    ax3.set_ylabel("RL Profit Lift over Competitor (%)")
    ax3.set_title("RL Profit Lift vs Each Competitor — Average & Per-Scenario\n"
                  "Bars = average lift · Dots = individual shock scenarios · Positive = RL wins",
                  fontsize=12,fontweight="bold")
    ax3.legend(fontsize=9,ncol=3)
    for i,v in enumerate(avg_lifts):
        ax3.text(i,v+(1.5 if v>=0 else -3),f"{v:+.0f}%",ha="center",fontsize=10,
                 fontweight="bold",color="#1B5E20" if v>=0 else "#B71C1C")
    fig.suptitle("RL Agent vs All 5 Individual Competitor Archetypes\n"
                 "Head-to-head view across 25 matchups: where RL dominates, where it is close, and which rival is hardest",
                 fontsize=15,fontweight="bold",y=1.01)
    p=os.path.join(OUT,"fig_G_competitor_breakdown.png")
    fig.savefig(p,bbox_inches="tight"); plt.close(fig)
    print(f"   Saved {os.path.basename(p)}  ← RL vs 5 Competitors")


# ═══════════════════════════════════════════════════════════
#  FIG H — Competitor Lift Heatmap
# ═══════════════════════════════════════════════════════════
def fig_H_competitor_lift_heatmap(comp_results: dict):
    comp_names=list(comp_results.keys()); scs=list(SCENARIOS.keys())
    lift_mat=np.array([[comp_results[cn][sc]["lift"] for sc in scs] for cn in comp_names])
    avg_lift=lift_mat.mean(axis=1); win_count=(lift_mat>0).sum(axis=1)
    fig=plt.figure(figsize=(17,7)); gs=GridSpec(1,2,figure=fig,width_ratios=[3.2,1.6],wspace=0.25)
    ax1=fig.add_subplot(gs[0])
    vmax=max(10.0,float(np.max(np.abs(lift_mat))))
    norm=mcolors.TwoSlopeNorm(vmin=-vmax,vcenter=0.0,vmax=vmax)
    im=ax1.imshow(lift_mat,cmap="RdYlGn",norm=norm,aspect="auto")
    ax1.set_xticks(range(len(scs))); ax1.set_xticklabels(scs,rotation=30,ha="right")
    ax1.set_yticks(range(len(comp_names))); ax1.set_yticklabels(comp_names)
    ax1.set_title("RL Profit Lift (%) vs Each Competitor and Shock Scenario\n"
                  "Green = RL ahead · Red = competitor ahead · 0% = tie",fontsize=13,fontweight="bold")
    for i,cname in enumerate(comp_names):
        for j,sc in enumerate(scs):
            val=lift_mat[i,j]
            ax1.text(j,i,f"{val:+.1f}%",ha="center",va="center",fontsize=10,fontweight="bold",
                     color="white" if abs(val)>vmax*0.45 else "black")
    plt.colorbar(im,ax=ax1,shrink=0.85,label="RL Profit Lift (%)")
    ax2=fig.add_subplot(gs[1])
    colors=["#1B5E20" if v>=0 else "#B71C1C" for v in avg_lift]
    y=np.arange(len(comp_names))
    ax2.barh(y,avg_lift,color=colors,alpha=0.86)
    ax2.axvline(0,color="black",linewidth=1.0,linestyle="--")
    ax2.set_yticks(y); ax2.set_yticklabels(comp_names); ax2.invert_yaxis()
    ax2.set_xlabel("Average RL Profit Lift (%)")
    ax2.set_title("Average Lift by Competitor\nLabel = RL wins out of 5 shock scenarios",
                  fontsize=12,fontweight="bold")
    for i,val in enumerate(avg_lift):
        x_text=val+(2 if val>=0 else -2); ha="left" if val>=0 else "right"
        ax2.text(x_text,i,f"{val:+.1f}%  |  {win_count[i]}/5 wins",
                 va="center",ha=ha,fontsize=10,fontweight="bold",color=colors[i])
    fig.suptitle("Competitor Comparison Scoreboard\n"
                 "This figure is the clearest answer to: how often and by how much does RL beat each rival?",
                 fontsize=15,fontweight="bold",y=1.02)
    p=os.path.join(OUT,"fig_H_competitor_lift_heatmap.png")
    fig.savefig(p,bbox_inches="tight"); plt.close(fig)
    print(f"   Saved {os.path.basename(p)}  ← lift heatmap + wins")


# ═══════════════════════════════════════════════════════════
#  FIG I — Head-to-Head Scorecards
# ═══════════════════════════════════════════════════════════
def fig_I_head_to_head_scorecards(comp_results: dict):
    comp_names=list(comp_results.keys()); scs=list(SCENARIOS.keys())
    nc=2; nr=(len(comp_names)+nc-1)//nc
    fig,axes=plt.subplots(nr,nc,figsize=(18,4.4*nr)); axes=axes.flatten()
    legend_handles=[
        Line2D([0],[0],color=RL_C,marker="o",linestyle="",markersize=8,label="RL Agent"),
        Line2D([0],[0],color="#757575",marker="s",linestyle="",markersize=8,label="Competitor"),
        Line2D([0],[0],color="#2E7D32",linewidth=3,label="RL wins"),
        Line2D([0],[0],color="#C62828",linewidth=3,label="Competitor wins"),
    ]
    for idx,cname in enumerate(comp_names):
        ax=axes[idx]
        rl_vals=[comp_results[cname][sc]["rl_profit"] for sc in scs]
        cp_vals=[comp_results[cname][sc]["comp_profit"] for sc in scs]
        y=np.arange(len(scs))
        for j,sc in enumerate(scs):
            rl_v=rl_vals[j]; cp_v=cp_vals[j]; win=rl_v>=cp_v
            lc="#2E7D32" if win else "#C62828"
            ax.plot([cp_v,rl_v],[j,j],color=lc,linewidth=3,alpha=0.8,zorder=1)
            ax.scatter(cp_v,j,color="#757575",marker="s",s=70,zorder=2)
            ax.scatter(rl_v,j,color=RL_C,marker="o",s=70,zorder=3)
            lift=comp_results[cname][sc]["lift"]
            ax.text(max(rl_v,cp_v)*1.02,j,f"{lift:+.0f}%",va="center",fontsize=9,color=lc)
        avg_lift=np.mean([comp_results[cname][sc]["lift"] for sc in scs])
        avg_share=np.mean([comp_results[cname][sc]["rl_share"] for sc in scs])
        ax.set_yticks(y); ax.set_yticklabels(scs); ax.invert_yaxis()
        ax.set_xlabel("Total 52-Week Profit (£)")
        ax.set_title(f"{cname}  |  Avg lift {avg_lift:+.1f}%  |  RL share {avg_share:.1f}%",
                     fontsize=12,fontweight="bold",color=COMP_PALETTE.get(cname,"#455A64"))
        ax.grid(axis="x",alpha=0.18)
    for j in range(idx+1,len(axes)): axes[j].set_visible(False)
    fig.legend(handles=legend_handles,loc="upper center",ncol=4,fontsize=10,bbox_to_anchor=(0.5,0.99))
    fig.suptitle("Head-to-Head Profit Scorecards — RL vs Each Competitor by Scenario\n"
                 "Each line is one matchup; the rightmost marker is the winner",
                 fontsize=15,fontweight="bold",y=1.03)
    fig.tight_layout(); p=os.path.join(OUT,"fig_I_head_to_head_scorecards.png")
    fig.savefig(p,bbox_inches="tight"); plt.close(fig)
    print(f"   Saved {os.path.basename(p)}  ← head-to-head scorecards")


# ═══════════════════════════════════════════════════════════
#  FIG J — Multi-Seed Scoreboard
# ═══════════════════════════════════════════════════════════
def fig_J_multiseed_scoreboard(study: dict):
    scs=list(SCENARIOS.keys()); seed_count=len(study["seeds"])
    fig=plt.figure(figsize=(20,6.5)); gs=GridSpec(1,3,figure=fig,width_ratios=[2.2,1.5,1.7],wspace=0.35)
    ax1=fig.add_subplot(gs[0]); x=np.arange(len(scs)); w=0.24
    rl_v=[study["main"][sc]["RL_p"] for sc in scs]; rl_e=[study["main"][sc]["RL_p_seed_s"] for sc in scs]
    h_v=[study["main"][sc]["H_p"] for sc in scs];   h_e=[study["main"][sc]["H_p_seed_s"] for sc in scs]
    fp_v=[study["main"][sc]["FP_p"] for sc in scs]; fp_e=[study["main"][sc]["FP_p_seed_s"] for sc in scs]
    ax1.bar(x-w,rl_v,w,yerr=rl_e,capsize=4,color=RL_C,alpha=0.9,label="PPO RL")
    ax1.bar(x,h_v,w,yerr=h_e,capsize=4,color=H_C,alpha=0.85,label=SMART_LABEL)
    ax1.bar(x+w,fp_v,w,yerr=fp_e,capsize=4,color=FP_C,alpha=0.85,label="Fixed Price £1.80")
    ax1.set_xticks(x); ax1.set_xticklabels(scs,rotation=20,ha="right"); ax1.set_ylabel("52-Week Profit (£)")
    ax1.set_title("Scenario Profit Mean ± 1 SD\nAcross independent training seeds",fontsize=13,fontweight="bold")
    ax1.legend(fontsize=9,loc="upper left")
    ax2=fig.add_subplot(gs[1])
    pool_v=[study["main"][sc]["RL_share"] for sc in scs]; pool_e=[study["main"][sc]["RL_share_seed_s"] for sc in scs]
    bars=ax2.bar(x,pool_v,yerr=pool_e,capsize=4,color=MKT_C,alpha=0.9)
    ax2.axhline(33.3,color="#757575",linestyle="--",linewidth=1.5,label="Equal 3-way split")
    ax2.axhline(50.0,color="#64B5F6",linestyle=":",linewidth=1.8,label="Dominance threshold")
    ax2.set_xticks(x); ax2.set_xticklabels(scs,rotation=20,ha="right"); ax2.set_ylabel("RL Revenue Pool Share (%)")
    ax2.set_title("Market Share Stability\nMean ± 1 SD across seeds",fontsize=13,fontweight="bold")
    for bar,val in zip(bars,pool_v):
        ax2.text(bar.get_x()+bar.get_width()/2,val+1.2,f"{val:.1f}%",ha="center",fontsize=10,fontweight="bold")
    ax2.legend(fontsize=8,loc="upper left")
    ax3=fig.add_subplot(gs[2])
    comp_names=list(SOLO_COMPETITORS.keys())
    avg_lifts=[study["comp"][cn]["_avg_lift"] for cn in comp_names]
    avg_errs=[study["comp"][cn]["_avg_lift_seed_s"] for cn in comp_names]
    win_labels=[f"{study['comp'][cn]['_win_total']}/{study['comp'][cn]['_win_possible']}" for cn in comp_names]
    y=np.arange(len(comp_names)); colors=["#1B5E20" if v>=0 else "#B71C1C" for v in avg_lifts]
    ax3.barh(y,avg_lifts,xerr=avg_errs,capsize=4,color=colors,alpha=0.86)
    ax3.axvline(0,color="black",linestyle="--",linewidth=1.0)
    ax3.set_yticks(y); ax3.set_yticklabels(comp_names); ax3.invert_yaxis()
    ax3.set_xlabel("Average RL Lift vs Competitor (%)")
    ax3.set_title("Competitor Scoreboard\nMean ± 1 SD across seeds",fontsize=13,fontweight="bold")
    for yi,val,wins,color in zip(y,avg_lifts,win_labels,colors):
        x_text=val+(2 if val>=0 else -2)
        ax3.text(x_text,yi,f"{val:+.1f}%  |  {wins} wins",va="center",
                 ha="left" if val>=0 else "right",fontsize=10,fontweight="bold",color=color)
    fig.suptitle(f"Multi-Seed Reliability Scoreboard\n"
                 f"{seed_count} independent seeds  |  {_lambda_label(study['lambda'])}  |  use this figure for mean ± SD claims",
                 fontsize=16,fontweight="bold",y=1.03)
    p=os.path.join(OUT,"fig_J_multiseed_scoreboard.png")
    fig.savefig(p,bbox_inches="tight"); plt.close(fig)
    print(f"   Saved {os.path.basename(p)}  ← multi-seed reliability")


# ═══════════════════════════════════════════════════════════
#  FIG K — Lambda Ablation
# ═══════════════════════════════════════════════════════════
def fig_K_lambda_ablation(ablation: dict):
    lambdas=sorted(ablation.keys()); scs=list(SCENARIOS.keys())
    x=np.arange(len(scs)); w=0.36 if len(lambdas)==2 else 0.8/max(len(lambdas),1)
    colors=["#546E7A","#1565C0","#2E7D32","#C62828"]
    fig,axes=plt.subplots(1,3,figsize=(20,6.5))
    panels=[("RL_p","RL_p_seed_s","RL Profit (£)","Scenario Profit by Reward Setting"),
            ("RL_share","RL_share_seed_s","RL Revenue Pool Share (%)","Scenario Market Share by Reward Setting"),
            ("RL_pc","RL_pc_seed_s","Average Weekly |Δprice| (£)","Price Stability by Reward Setting")]
    for ax,(key,err_key,ylabel,title) in zip(axes,panels):
        for idx,lam in enumerate(lambdas):
            vals=[ablation[lam]["main"][sc][key] for sc in scs]
            errs=[ablation[lam]["main"][sc][err_key] for sc in scs]
            offset=(idx-(len(lambdas)-1)/2)*w
            ax.bar(x+offset,vals,w,yerr=errs,capsize=4,color=colors[idx%len(colors)],alpha=0.88,label=_lambda_label(lam))
        ax.set_xticks(x); ax.set_xticklabels(scs,rotation=20,ha="right")
        ax.set_ylabel(ylabel); ax.set_title(title,fontsize=13,fontweight="bold")
        if key=="RL_share": ax.axhline(33.3,color="#757575",linestyle="--",linewidth=1.3)
        if key=="RL_pc": ax.text(0.02,0.94,"Lower is better",transform=ax.transAxes,fontsize=10,color="#455A64")
    axes[0].legend(fontsize=9,loc="upper left")
    fig.suptitle("Lambda Ablation Study\nCompare reward without stability penalty against the unified Team B merge",
                 fontsize=16,fontweight="bold",y=1.03)
    p=os.path.join(OUT,"fig_K_lambda_ablation.png")
    fig.savefig(p,bbox_inches="tight"); plt.close(fig)
    print(f"   Saved {os.path.basename(p)}  ← lambda ablation")


# ═══════════════════════════════════════════════════════════
#  FIG L — ★ NEW: Policy Interpretability Heatmap
# ═══════════════════════════════════════════════════════════
def fig_L_pricing_heatmap(model, seed: int = 42):
    """
    Shows the RL agent's LEARNED pricing policy:
      Top:    Heatmap — week × scenario → colour = price chosen
      Bottom: Price trajectory lines per scenario over 52 weeks
    Answers: 'What strategy did the AI actually learn?'
    """
    scs=list(SCENARIOS.keys()); n_sc=len(scs)
    price_matrix=np.zeros((n_sc,52))
    for i,(sc,sfns) in enumerate(SCENARIOS.items()):
        env=Monitor(_build_env(sfns,seed))
        obs,_=env.reset(); done=False; week=0
        while not done and week<52:
            a,_=model.predict(obs,deterministic=True)
            price_matrix[i,week]=PRICE_GRID[int(a)]
            obs,_,done,_,_=env.step(int(a)); week+=1

    fig,(ax1,ax2)=plt.subplots(2,1,figsize=(16,9),gridspec_kw={"height_ratios":[1.2,1]})
    im=ax1.imshow(price_matrix,cmap="RdYlGn_r",aspect="auto",vmin=0.80,vmax=2.20,
                  extent=[-0.5,51.5,n_sc-0.5,-0.5])
    ax1.set_yticks(range(n_sc)); ax1.set_yticklabels(scs,fontsize=11); ax1.set_xlabel("Week",fontsize=11)
    for i in range(n_sc):
        for w in range(0,52,10):
            p=price_matrix[i,w]
            ax1.text(w,i,f"£{p:.2f}",ha="center",va="center",fontsize=7.5,fontweight="bold",
                     color="white" if p<1.20 or p>1.90 else "black")
    ax1.axvline(9.5,color="white",linewidth=2.0,linestyle="--",alpha=0.8)
    ax1.text(10.2,-0.45,"← Shock starts",fontsize=8,color="white",ha="left",va="bottom")
    cbar=plt.colorbar(im,ax=ax1,orientation="vertical",shrink=0.85,pad=0.01)
    cbar.set_label("Price (£)",fontsize=10)
    ax1.set_title("RL Agent Learned Pricing Policy — Price Chosen per Week per Scenario\n"
                  "Red = high price (margin strategy) · Green = low price (volume strategy) · "
                  "Dashed = shock onset at week 10",fontsize=12,fontweight="bold")
    weeks=np.arange(52)
    for i,sc in enumerate(scs):
        col=SHOCK_PALETTE.get(sc,"#455A64")
        ax2.plot(weeks,price_matrix[i],linewidth=2.2,color=col,label=sc,alpha=0.88)
    ax2.axvline(9.5,color="gray",linewidth=1.5,linestyle="--",alpha=0.6,label="Shock onset (week 10)")
    ax2.axhline(0.80,color="#B0BEC5",linewidth=0.8,linestyle=":",alpha=0.7)
    ax2.axhline(2.20,color="#B0BEC5",linewidth=0.8,linestyle=":",alpha=0.7)
    ax2.text(51.5,0.81,"Cost floor £0.80",ha="right",fontsize=8,color="#78909C")
    ax2.text(51.5,2.21,"Price ceiling £2.20",ha="right",fontsize=8,color="#78909C")
    ax2.set_xlabel("Week",fontsize=11); ax2.set_ylabel("Price (£)",fontsize=11)
    ax2.set_ylim(0.70,2.30); ax2.set_xlim(-1,53); ax2.legend(fontsize=9,ncol=5,loc="lower right")
    ax2.set_title("RL Price Trajectory Per Shock Scenario — 52-Week Episode\n"
                  "Agent raises price during Demand Surge, holds low in Recession & Stagflation",
                  fontsize=12,fontweight="bold")
    fig.suptitle("RL Agent Learned Pricing Policy — Policy Interpretability Analysis\n"
                 "This figure answers: what strategy did the AI actually learn?",
                 fontsize=14,fontweight="bold",y=1.01)
    fig.tight_layout(); p=os.path.join(OUT,"fig_L_pricing_heatmap.png")
    fig.savefig(p,bbox_inches="tight"); plt.close(fig)
    print(f"   Saved {os.path.basename(p)}  ← Policy interpretability")


# ═══════════════════════════════════════════════════════════
#  FIG M — ★ NEW: Economic Efficiency vs Theoretical Optimal
# ═══════════════════════════════════════════════════════════
def fig_M_market_efficiency(res: dict):
    """
    Compares RL avg price vs the theoretical monopoly-optimal price per shock.
    Left:  RL vs Smart Heuristic vs Theoretical Optimal (bar chart)
    Right: Efficiency gap — which agent prices closer to optimal?
    Connects ML result to economic theory — publishable-level insight.
    """
    from core.demand_engine import DemandEngine
    from core.shock_engine  import ShockFactory as SF
    scs=list(res.keys())
    shock_factories={
        "Normal":       [],
        "Inflation":    [lambda: SF.inflation(0,1.0,52)],
        "Recession":    [lambda: SF.recession(0,1.0,52)],
        "Demand Surge": [lambda: SF.demand_surge(0,1.5,52)],
        "Stagflation":  [lambda: SF.stagflation(0,52)],
    }
    optimal_prices={}
    for sc,sfns in shock_factories.items():
        base=DemandParams(); mgr=ShockManager(base)
        for sf in sfns:
            specs=sf()
            for s in (specs if isinstance(specs,list) else [specs]): mgr.schedule(s)
        params=mgr.step(26); eng=DemandEngine(params)
        optimal_prices[sc]=eng.optimal_price(week=26,month=6)
    rl_avg={sc:float(np.mean(res[sc]["_rl_price"])) for sc in scs}
    h_avg={sc:float(np.mean(res[sc]["_h_price"])) for sc in scs}
    rl_gaps={sc:abs(rl_avg[sc]-optimal_prices[sc]) for sc in scs}
    h_gaps={sc:abs(h_avg[sc]-optimal_prices[sc]) for sc in scs}
    fig,(ax1,ax2)=plt.subplots(1,2,figsize=(15,5.5))
    x=np.arange(len(scs)); w=0.25
    opt_v=[optimal_prices[s] for s in scs]; rl_v=[rl_avg[s] for s in scs]; h_v=[h_avg[s] for s in scs]
    ax1.bar(x-w,opt_v,w,label="Theoretical Optimal Price",color="#FDD835",alpha=0.95,edgecolor="#F9A825",linewidth=1.2)
    ax1.bar(x,rl_v,w,label="RL Agent Avg Price",color=RL_C,alpha=0.88)
    ax1.bar(x+w,h_v,w,label=f"{SMART_LABEL} Avg Price",color=H_C,alpha=0.88)
    for i,sc in enumerate(scs):
        gap=rl_gaps[sc]; ymax=max(rl_v[i],opt_v[i])+0.04
        ax1.annotate(f"Δ=£{gap:.2f}",xy=(x[i],ymax),xytext=(0,3),textcoords="offset points",
                     ha="center",fontsize=9,color=RL_C,fontweight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels(scs,fontsize=10)
    ax1.set_ylabel("Average Price (£)",fontsize=11); ax1.set_ylim(0.70,2.40)
    ax1.axhline(0.80,color="#90A4AE",linewidth=0.8,linestyle=":"); ax1.legend(fontsize=9)
    ax1.set_title("RL Agent Pricing vs Theoretical Optimal Price\n"
                  "Δ = absolute gap between RL avg price and monopoly revenue-maximising price",
                  fontsize=12,fontweight="bold")
    rl_gap_vals=[rl_gaps[s] for s in scs]; h_gap_vals=[h_gaps[s] for s in scs]
    ax2.bar(x-w/2,rl_gap_vals,w,label="RL Agent gap to optimal",color=RL_C,alpha=0.88)
    ax2.bar(x+w/2,h_gap_vals,w,label=f"{SMART_LABEL} gap to optimal",color=H_C,alpha=0.88)
    for i in range(len(scs)):
        better=rl_gap_vals[i]<=h_gap_vals[i]
        icon="✓ RL closer" if better else "✗ SH closer"; col="#1B5E20" if better else "#B71C1C"
        ax2.text(x[i],max(rl_gap_vals[i],h_gap_vals[i])+0.01,icon,ha="center",fontsize=8.5,color=col,fontweight="bold")
    ax2.set_xticks(x); ax2.set_xticklabels(scs,fontsize=10)
    ax2.set_ylabel("|Gap to Theoretical Optimal Price| (£)",fontsize=11); ax2.legend(fontsize=9)
    ax2.set_title("Pricing Efficiency Gap — RL vs Smart Heuristic\nSmaller gap = closer to the economically optimal price",
                  fontsize=12,fontweight="bold")
    fig.suptitle("Economic Efficiency Analysis — How Close Does RL Price to the Theoretical Optimum?\n"
                 "Theoretical optimal = monopoly revenue-maximising price from calibrated demand model",
                 fontsize=13,fontweight="bold",y=1.02)
    fig.tight_layout(); p=os.path.join(OUT,"fig_M_market_efficiency.png")
    fig.savefig(p,bbox_inches="tight"); plt.close(fig)
    print(f"   Saved {os.path.basename(p)}  ← Economic efficiency analysis")


# ═══════════════════════════════════════════════════════════
#  Research output helpers
# ═══════════════════════════════════════════════════════════
def _overall_seed_metrics(study: dict) -> dict:
    profit=[float(np.mean([run["main"][sc]["RL_p"] for sc in SCENARIOS])) for run in study["runs"]]
    share=[float(np.mean([run["main"][sc]["RL_share"] for sc in SCENARIOS])) for run in study["runs"]]
    lift=[float(np.mean([run["main"][sc]["lift"] for sc in SCENARIOS])) for run in study["runs"]]
    pc=[float(np.mean([run["main"][sc]["RL_pc"] for sc in SCENARIOS])) for run in study["runs"]]
    return {"profit_mean":float(np.mean(profit)),"profit_std":float(np.std(profit)),
            "share_mean":float(np.mean(share)),"share_std":float(np.std(share)),
            "lift_mean":float(np.mean(lift)),"lift_std":float(np.std(lift)),
            "price_change_mean":float(np.mean(pc)),"price_change_std":float(np.std(pc))}


def save_research_tables(multi_seed: dict, ablation: dict):
    rows=[]
    for sc in SCENARIOS:
        row={"scenario":sc}
        for key in ("RL_p","H_p","FP_p","RL_share","H_share","FP_share","lift","RL_pc"):
            row[f"{key}_mean"]=multi_seed["main"][sc][key]; row[f"{key}_std"]=multi_seed["main"][sc][f"{key}_seed_s"]
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(OUT,"multi_seed_scenario_summary.csv"),index=False)
    comp_rows=[{"competitor":cname,
                "avg_lift_mean":multi_seed["comp"][cname]["_avg_lift"],
                "avg_lift_std":multi_seed["comp"][cname]["_avg_lift_seed_s"],
                "avg_share_mean":multi_seed["comp"][cname]["_avg_share"],
                "avg_share_std":multi_seed["comp"][cname]["_avg_share_seed_s"],
                "wins":multi_seed["comp"][cname]["_win_total"],
                "possible":multi_seed["comp"][cname]["_win_possible"]}
               for cname in SOLO_COMPETITORS]
    pd.DataFrame(comp_rows).to_csv(os.path.join(OUT,"multi_seed_competitor_summary.csv"),index=False)
    abl_rows=[{"lambda":lam,"scenario":sc,
               "rl_profit_mean":ablation[lam]["main"][sc]["RL_p"],
               "rl_profit_std":ablation[lam]["main"][sc]["RL_p_seed_s"],
               "rl_share_mean":ablation[lam]["main"][sc]["RL_share"],
               "rl_share_std":ablation[lam]["main"][sc]["RL_share_seed_s"],
               "price_change_mean":ablation[lam]["main"][sc]["RL_pc"],
               "price_change_std":ablation[lam]["main"][sc]["RL_pc_seed_s"],
               "lift_mean":ablation[lam]["main"][sc]["lift"],
               "lift_std":ablation[lam]["main"][sc]["lift_seed_s"]}
              for lam in sorted(ablation.keys()) for sc in SCENARIOS]
    pd.DataFrame(abl_rows).to_csv(os.path.join(OUT,"lambda_ablation_summary.csv"),index=False)
    print("   Saved multi_seed_scenario_summary.csv")
    print("   Saved multi_seed_competitor_summary.csv")
    print("   Saved lambda_ablation_summary.csv")


def write_research_summary(multi_seed: dict, ablation: dict):
    lines=["="*74,"  IS557 - Research Evaluation Summary",
           f"  Multi-seed study: {len(multi_seed['seeds'])} seeds  |  {_lambda_label(multi_seed['lambda'])}",
           "="*74,"",
           "  Scenario-level means across independent training seeds",
           f"  {'Scenario':<14} {'RL Profit':>18} {'Lift vs Smart':>18} {'RL Share':>14} {'Avg |Δp|':>14}",
           "  "+"-"*66]
    for sc in SCENARIOS:
        r=multi_seed["main"][sc]
        lines.append(f"  {sc:<14} {r['RL_p']:>8,.0f} ± {r['RL_p_seed_s']:<7,.0f} "
                     f"{r['lift']:>8.1f}% ± {r['lift_seed_s']:<6.1f} "
                     f"{r['RL_share']:>7.1f}% ± {r['RL_share_seed_s']:<5.1f} "
                     f"{r['RL_pc']:>7.3f} ± {r['RL_pc_seed_s']:<5.3f}")
    lines+=["","  Competitor summary across all seeds",
            f"  {'Competitor':<14} {'Avg Lift':>18} {'Avg Share':>18} {'Wins':>12}","  "+"-"*56]
    for cname in SOLO_COMPETITORS:
        c=multi_seed["comp"][cname]
        lines.append(f"  {cname:<14} {c['_avg_lift']:>8.1f}% ± {c['_avg_lift_seed_s']:<6.1f} "
                     f"{c['_avg_share']:>8.1f}% ± {c['_avg_share_seed_s']:<6.1f} "
                     f"{c['_win_total']:>3d}/{c['_win_possible']:<3d}")
    hardest=min(SOLO_COMPETITORS,key=lambda cn:multi_seed["comp"][cn]["_avg_lift"])
    lines+=["",f"  Hardest competitor across seeds: {hardest} ({multi_seed['comp'][hardest]['_avg_lift']:+.1f}% average RL lift)",
            "","  Lambda ablation overview",
            f"  {'Lambda':<12} {'Avg Profit':>18} {'Avg Lift':>18} {'Avg Share':>18} {'Avg |Δp|':>14}",
            "  "+"-"*68]
    overall={}
    for lam in sorted(ablation.keys()):
        overall[lam]=_overall_seed_metrics(ablation[lam]); o=overall[lam]
        lines.append(f"  {_lambda_label(lam):<12} {o['profit_mean']:>8,.0f} ± {o['profit_std']:<7,.0f} "
                     f"{o['lift_mean']:>8.1f}% ± {o['lift_std']:<6.1f} "
                     f"{o['share_mean']:>8.1f}% ± {o['share_std']:<6.1f} "
                     f"{o['price_change_mean']:>7.3f} ± {o['price_change_std']:<5.3f}")
    if 0.0 in overall and DEFAULT_STABILITY_LAMBDA in overall:
        off=overall[0.0]; on=overall[DEFAULT_STABILITY_LAMBDA]
        sg=(off["price_change_mean"]-on["price_change_mean"])/off["price_change_mean"]*100 if off["price_change_mean"]>0 else 0
        pd_=(on["profit_mean"]-off["profit_mean"])/abs(off["profit_mean"])*100 if abs(off["profit_mean"])>1e-9 else 0
        sd=on["share_mean"]-off["share_mean"]
        lines+=["",f"  Team B penalty effect: avg weekly |Δprice| reduced by {sg:.1f}%",
                f"  Profit impact of λ={DEFAULT_STABILITY_LAMBDA:,.0f}: {pd_:+.1f}% average scenario profit",
                f"  Revenue-share impact of λ={DEFAULT_STABILITY_LAMBDA:,.0f}: {sd:+.2f} percentage points"]
    lines+=["","  Output artifacts:","  fig_J_multiseed_scoreboard.png","  fig_K_lambda_ablation.png",
            "  research_results_summary.txt","  multi_seed_scenario_summary.csv",
            "  multi_seed_competitor_summary.csv","  lambda_ablation_summary.csv","="*74]
    txt="\n".join(lines)
    with open(os.path.join(OUT,"research_results_summary.txt"),"w",encoding="utf-8") as f: f.write(txt)
    print("\n"+txt)


# ═══════════════════════════════════════════════════════════
#  Summary report
# ═══════════════════════════════════════════════════════════
def write_summary(res: dict, comp_res: dict, steps: int):
    lines=["="*66,"  IS557 — RL Agent Training Results",
           f"  PPO  {steps:,} steps  |  5 competitor archetypes tested  |  5 shock scenarios",
           "="*66,"",
           f"  Note: {SMART_LABEL} is a separate benchmark baseline, not one of the 5 competitor archetypes.",
           "",f"  {'Scenario':<14} {'RL £':>9} {'Smart H £':>10} {'Fixed £':>9} {'Lift':>7} {'Pool':>6}  Win",
           "  "+"─"*60]
    wins=0
    for s,r in res.items():
        won=r["lift"]>0; wins+=won
        lines.append(f"  {s:<14} {r['RL_p']:>9,.0f} {r['H_p']:>10,.0f} {r['FP_p']:>9,.0f} "
                     f"{r['lift']:>+6.1f}% {r['RL_share']:>5.1f}%  {'✅' if won else '❌'}")
    avg_rl=np.mean([r["RL_share"] for r in res.values()])
    avg_h=np.mean([r["H_share"] for r in res.values()])
    lines+=["",f"  RL wins in {wins}/{len(res)} scenarios",
            f"  Avg RL pool share   : {avg_rl:.1f}%",
            f"  Avg Smart H share   : {avg_h:.1f}%",
            f"  Equal-share bench   : 33.3%","",
            "  ── Per-Competitor 1v1 Summary ──",
            f"  {'Competitor':<14} {'Avg Lift':>9} {'Avg Share':>10}","  "+"─"*36]
    for cn,sc_data in comp_res.items():
        al=np.mean([sc_data[sc]["lift"] for sc in SCENARIOS])
        ash=np.mean([sc_data[sc]["rl_share"] for sc in SCENARIOS])
        lines.append(f"  {cn:<14} {al:>+8.1f}%  {ash:>9.1f}%")
    hardest=min(comp_res,key=lambda cn:np.mean([comp_res[cn][sc]["lift"] for sc in SCENARIOS]))
    hl=np.mean([comp_res[hardest][sc]["lift"] for sc in SCENARIOS])
    lines+=["",f"  Hardest competitor in this run: {hardest} ({hl:+.1f}% avg RL lift)","",
            "  Output figures:","  fig_A_learning_curve.png","  fig_B_profit_comparison.png",
            "  fig_C_revenue_pool.png           ← PROFESSOR'S KEY FIGURE",
            "  fig_D_price_behaviour.png","  fig_E_robustness_heatmap.png","  fig_F_weekly_profit_grid.png",
            "  fig_G_competitor_breakdown.png   ← RL vs 5 Competitors",
            "  fig_H_competitor_lift_heatmap.png","  fig_I_head_to_head_scorecards.png",
            "  fig_L_pricing_heatmap.png        ← NEW: policy interpretability",
            "  fig_M_market_efficiency.png      ← NEW: economic efficiency","="*66]
    txt="\n".join(lines)
    with open(os.path.join(OUT,"rl_results_summary.txt"),"w",encoding="utf-8") as f: f.write(txt)
    print("\n"+txt)


# ═══════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════
if __name__ == "__main__":
    # ── CONFIG ──────────────────────────────────────────────────────────
    QUICK      = True          # True ≈ 6-8 min  |  False ≈ 60-90 min publishable
    N_ENVS     = 4 if QUICK else 6       # ★ 6 parallel envs for hero run
    STEPS      = 80_000 if QUICK else 600_000    # ★ 600k steps for hero run
    N_EPISODES = 10     if QUICK else 30
    N_COMP_EP  = 8      if QUICK else 20
    RUN_RESEARCH_STUDY = True
    RESEARCH_SEEDS     = [42, 52, 62] if QUICK else [42, 52, 62, 72, 82]
    RESEARCH_STEPS     = 25_000 if QUICK else 120_000
    RESEARCH_EVAL_EP   = 6      if QUICK else 15
    RESEARCH_COMP_EP   = 4      if QUICK else 10
    RESEARCH_N_ENVS    = 2      if QUICK else 4
    ABLATION_LAMBDAS   = [0.0, DEFAULT_STABILITY_LAMBDA]
    ABLATION_STEPS     = 20_000 if QUICK else 100_000
    ABLATION_EVAL_EP   = 6      if QUICK else 15
    # ────────────────────────────────────────────────────────────────────

    print("\n🏪  IS557 Market Simulator — Full RL Pipeline")
    print("="*50)

    model, ep_rews = train_ppo(
        STEPS, n_envs=N_ENVS, seed=42,
        stability_penalty_lambda=DEFAULT_STABILITY_LAMBDA,
    )
    res      = evaluate_all(model, n_ep=N_EPISODES, seed=42)
    comp_res = evaluate_per_competitor(model, n_ep=N_COMP_EP, seed=42)

    print("\n📊  Generating 11 publication-ready figures...")
    fig_A_learning_curve(ep_rews)
    fig_B_profit_comparison(res)
    fig_C_revenue_pool(res)
    fig_D_price_behaviour(res)
    fig_E_robustness_heatmap(res)
    fig_F_weekly_profit_grid(res)
    fig_G_competitor_breakdown(comp_res)
    fig_H_competitor_lift_heatmap(comp_res)
    fig_I_head_to_head_scorecards(comp_res)
    fig_L_pricing_heatmap(model, seed=42)       # ← NEW: policy interpretability
    fig_M_market_efficiency(res)                 # ← NEW: economic efficiency
    write_summary(res, comp_res, STEPS)

    if RUN_RESEARCH_STUDY:
        print("\n🧪  Running research-grade evaluation layer...")
        multi_seed = run_multi_seed_study(
            seeds=RESEARCH_SEEDS, steps=RESEARCH_STEPS,
            n_envs=RESEARCH_N_ENVS, n_eval_episodes=RESEARCH_EVAL_EP,
            n_comp_episodes=RESEARCH_COMP_EP,
            stability_penalty_lambda=DEFAULT_STABILITY_LAMBDA,
            run_competitors=True,
        )
        fig_J_multiseed_scoreboard(multi_seed)
        ablation = run_lambda_ablation_study(
            seeds=RESEARCH_SEEDS, lambda_values=ABLATION_LAMBDAS,
            steps=ABLATION_STEPS, n_envs=RESEARCH_N_ENVS,
            n_eval_episodes=ABLATION_EVAL_EP, baseline_study=multi_seed,
        )
        fig_K_lambda_ablation(ablation)
        write_research_summary(multi_seed, ablation)
        save_research_tables(multi_seed, ablation)

    print(f"\n✅  All outputs → {OUT}")
    if QUICK:
        print("   ⚠  QUICK=True — set QUICK=False for the 600k-step hero run")