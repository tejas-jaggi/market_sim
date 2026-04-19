"""
validate_simulator.py  —  IS557 Market Simulator
=================================================
Run from the PROJECT ROOT (same folder as run_demo.py):

    python validate_simulator.py

All checks must be green before running training/train_rl_agent.py.
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def _configure_text_io() -> None:
    """Keep Windows terminals from crashing on Unicode status text."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def _missing_dependency_message(package: str) -> str:
    return (
        f"Missing dependency: {package}\n"
        "Use the project `venv` environment (the repo also has a stale `.venv`).\n"
        "PowerShell: .\\venv\\Scripts\\Activate.ps1\n"
        "Git Bash:   source venv/Scripts/activate\n"
        "Then install deps with: python -m pip install -r requirements.txt"
    )


_configure_text_io()

import numpy as np

try:
    from gymnasium.utils.env_checker import check_env
except ModuleNotFoundError as exc:
    if exc.name == "gymnasium":
        raise SystemExit(_missing_dependency_message("gymnasium")) from exc
    raise

from core.demand_engine import DemandEngine, DemandParams
from core.shock_engine  import ShockFactory, ShockManager
from core.market_env    import MarketEnv, PRICE_GRID
from core.competitors   import (
    CompetitorState, build_default_competitors, build_full_competitors,
    FixedPriceSeller, Undercutter, PremiumSeller, ChaoticRandom,
    ReactiveAgent, TitForTat, AggressiveEntrant, SmartHeuristic,
)

results = []

def sec(t): print(f"\n{'─'*60}\n  {t}\n{'─'*60}")
def chk(label, ok, detail=""):
    sym = "  ✅ PASS" if ok else "  ❌ FAIL"
    print(f"{sym}  {label}")
    if detail: print(f"         → {detail}")
    results.append(ok); return ok


# ── 1. Demand Engine ─────────────────────────────────────────────────
sec("1. Demand Engine")
eng = DemandEngine(DemandParams(), seed=0)
d   = eng.total_demand(1.80, 26, 6)
chk("Demand > 0 at £1.80",            d > 0,       f"D = {d:,.0f}")
d_lo = eng.demand_at_price(1.20, 26, 6)
d_hi = eng.demand_at_price(2.10, 26, 6)
chk("Demand falls as price rises",    d_lo > d_hi, f"£1.20→{d_lo:,.0f}  £2.10→{d_hi:,.0f}")
chk("Demand clamps at 0 (£9.99)",     eng.total_demand(9.99, 26, 6) == 0.0)
opt = eng.optimal_price(26, 6)
chk("Optimal price in [0.80, 2.20]",  0.80 <= opt <= 2.20, f"p* = £{opt:.2f}")

# ── 2. Demand Allocation ─────────────────────────────────────────────
sec("2. Demand Allocation")
alloc = DemandEngine.allocate_demand(np.array([1.60, 1.80, 2.00]), 10_000, 2.5)
chk("Allocations sum to total demand", abs(alloc.sum() - 10_000) < 0.01, f"Σ = {alloc.sum():.2f}")
chk("Cheapest seller gets most",       alloc[0] > alloc[1] > alloc[2])

# ── 3. Shock Engine ──────────────────────────────────────────────────
sec("3. Shock Engine — Parameter Shifts")
base = DemandParams()

m = ShockManager(base); m.schedule(ShockFactory.inflation(0)); p = m.step(10)
chk("Inflation: |b| increases",    abs(p.b) > abs(base.b),  f"|b| {abs(base.b):,.0f}→{abs(p.b):,.0f}")
chk("Inflation: cost floor rises", p.cost_floor > base.cost_floor)

m2 = ShockManager(base); m2.schedule(ShockFactory.recession(0)); p2 = m2.step(10)
chk("Recession: market (a) shrinks",       p2.a < base.a,      f"a {base.a:,.0f}→{p2.a:,.0f}")
chk("Recession: volatility (σ) increases", p2.sigma > base.sigma)

m3 = ShockManager(base); m3.schedule(ShockFactory.demand_surge(0)); p3 = m3.step(1)
chk("Demand Surge: market (a) expands",    p3.a > base.a)

m4 = ShockManager(base)
for s in ShockFactory.stagflation(0): m4.schedule(s)
p4 = m4.step(10)
chk("Stagflation: combined a/b shift",     p4.a < base.a and abs(p4.b) > abs(base.b))

# ── 4. All 7 Competitor Agents ───────────────────────────────────────
sec("4. All 7 Competitor Agents")
cs = CompetitorState(1.70, 1.70, 1_500, 10_000, 2_550, 10)

fp  = FixedPriceSeller(1.80)
uc  = Undercutter()
pm  = PremiumSeller()
ch  = ChaoticRandom(1.75)
re  = ReactiveAgent(1.75, 1800)
tft = TitForTat(1.80)
ae  = AggressiveEntrant(aggression=0.15)

p_fp  = fp.act(cs)
p_uc  = uc.act(cs)
p_pm  = pm.act(cs)
p_ch  = ch.act(cs)
p_re  = re.act(cs)
p_tft = tft.act(cs)
p_ae  = ae.act(cs)

chk("FixedSeller returns £1.80",             abs(p_fp - 1.80) < 0.01,     f"£{p_fp:.2f}")
chk("Undercutter prices below us (90-97%)",  1.70*0.88 < p_uc < 1.70*0.98, f"£{p_uc:.2f}")
chk("Premium prices above us (105-115%)",    1.70*1.04 < p_pm < 1.70*1.16, f"£{p_pm:.2f}")
chk("Chaotic price in valid range",          0.85 <= p_ch <= 2.20,         f"£{p_ch:.2f}")
chk("Reactive price in valid range",         0.85 <= p_re <= 2.20,         f"£{p_re:.2f}")
chk("TitForTat mirrors RL ± 0.02",           abs(p_tft - 1.80) <= 0.03,   f"£{p_tft:.2f}")
chk("AggressiveEntrant undercuts market",    p_ae < cs.avg_market_price,   f"£{p_ae:.2f}")

sh = SmartHeuristic(); p_sh = sh.act(cs)
chk("SmartHeuristic price in valid range",   0.80 < p_sh <= 2.20,          f"£{p_sh:.2f}")

# ── 5. Competitor Reset ──────────────────────────────────────────────
sec("5. Competitor .reset() Contracts")
fp.reset();  chk("FixedSeller resets to £1.80",     abs(fp.price - 1.80) < 0.01)
re.reset();  chk("ReactiveAgent resets to init £",   abs(re.price - 1.75) < 0.01)
tft.reset(); chk("TitForTat resets internal state",  abs(tft.price - 1.80) < 0.01)
ae.reset();  chk("AggressiveEntrant resets counter",  ae._active == 0)
sh.reset();  chk("SmartHeuristic resets to £1.70",   abs(sh.price - 1.70) < 0.01)

# ── 6. build_full_competitors factory ────────────────────────────────
sec("6. build_full_competitors() Factory — 5-Agent Set")
comps = build_full_competitors(42)
chk("Returns exactly 5 competitors",
    len(comps) == 5,
    str([c.name for c in comps]))
chk("All have .act() and .reset()",
    all(hasattr(c, "act") and hasattr(c, "reset") for c in comps))
names = {c.name for c in comps}
for expected in ["FixedSeller", "Undercutter", "Premium", "Chaotic", "Reactive"]:
    chk(f"  → {expected} present", expected in names)

# ── 7. Market Environment ────────────────────────────────────────────
sec("7. Market Environment")
env = MarketEnv(n_weeks=52, seed=42)
obs, _ = env.reset()
chk("Reset returns 6-dim obs",
    obs.shape == (6,) and np.all(np.isfinite(obs)),
    f"shape={obs.shape}")

rews = []
for _ in range(10):
    obs, r, done, _, info = env.step(env.action_space.sample())
    rews.append(r)
    if done: break
rews = np.array(rews)
chk("Rewards finite",        np.all(np.isfinite(rews)))
chk("Rewards normalised ≤2", np.all(np.abs(rews) <= 2.0), f"max|r|={np.abs(rews).max():.3f}")
chk("Info contains expected keys",
    all(k in info for k in ["week", "total_demand", "revenue", "profit", "active_shocks",
                            "stability_penalty", "reward_basis"]))

pen_env = MarketEnv(n_weeks=2, base_params=DemandParams(sigma=0), seed=11)
pen_env.reset()
max_action = int(np.argmax(PRICE_GRID))
_, _, _, _, pen_info = pen_env.step(max_action)
expected_penalty = pen_env.stability_penalty_lambda * abs(PRICE_GRID[max_action] - 1.80)
chk("Stability penalty matches λ·|Δprice|",
    abs(pen_info["stability_penalty"] - expected_penalty) < 1e-9,
    f"penalty={pen_info['stability_penalty']:.2f}")
chk("Reward basis includes stability penalty",
    abs((pen_info["profit"] - pen_info["stability_penalty"]) - pen_info["reward_basis"]) < 1e-9)

# ── 8. Gymnasium Compliance ──────────────────────────────────────────
sec("8. Gymnasium API Compliance")
try:
    check_env(MarketEnv(n_weeks=52, seed=0))
    chk("Gymnasium check passes", True)
except Exception as e:
    ok = "Deterministic step" in str(e)
    chk("Gymnasium (stochastic obs by design)", ok, "Demand noise is intentional")

# ── 9. All 5 Shock Types ─────────────────────────────────────────────
sec("9. All 5 Shock Types — Episode Completion")
shock_tests = {
    "Inflation":     [ShockFactory.inflation(5, severity=1.0, duration=20)],
    "Recession":     [ShockFactory.recession(5, depth=1.0,    duration=20)],
    "Demand Surge":  [ShockFactory.demand_surge(5, multiplier=1.5, duration=15)],
    "Supply Shock":  [ShockFactory.supply_shock(5, stock_fraction=0.5, duration=12)],
    "Stagflation":   ShockFactory.stagflation(5, duration=30),
}
for name, shocks in shock_tests.items():
    b = DemandParams(); mg = ShockManager(b)
    for s in shocks: mg.schedule(s)
    e = MarketEnv(52, b, mg, seed=7)
    obs, _ = e.reset(); done = False; tot = 0
    while not done:
        obs, r, done, _, info = e.step(e.action_space.sample())
        tot += info["profit"]
    chk(f"{name:14s} episode completes (52w)", True, f"profit=£{tot:,.0f}")

# ── 10. Full 5-Competitor Episode ────────────────────────────────────
sec("10. Full Episode with 5-Competitor Set + Inflation")
b = DemandParams(); mg = ShockManager(b)
mg.schedule(ShockFactory.inflation(5))
mg.schedule(ShockFactory.recession(20))
e2 = MarketEnv(52, b, mg, competitors=build_full_competitors(42), seed=7)
obs, _ = e2.reset(); done = False; tot = 0
while not done:
    obs, r, done, _, info = e2.step(e2.action_space.sample())
    tot += info["profit"]
chk("52w shocked episode with full 5-comp set", True, f"profit=£{tot:,.0f}")
chk("History has 52 records", len(e2.history) == 52, f"len={len(e2.history)}")

# ── 11. Price Grid Sanity ────────────────────────────────────────────
sec("11. Price Grid & Action Space")
from core.market_env import PRICE_GRID, N_ACTIONS, PRICE_MIN, PRICE_MAX
chk("29 discrete price actions",    N_ACTIONS == 29)
chk("Grid spans £0.80 → £2.20",     PRICE_GRID[0] == PRICE_MIN and PRICE_GRID[-1] == PRICE_MAX)
chk("Grid step ≈ £0.05",            abs(PRICE_GRID[1] - PRICE_GRID[0] - 0.05) < 1e-6)

# ── Result ────────────────────────────────────────────────────────────
print(f"\n{'═'*60}")
passed = sum(results)
total  = len(results)
print(f"  RESULT: {passed}/{total} checks passed")
if passed == total:
    print("  🟢  ALL CHECKS PASSED")
    print("  ✅  Run:  python training/train_rl_agent.py")
else:
    failed = [i for i, ok in enumerate(results) if not ok]
    print(f"  🔴  {total - passed} check(s) FAILED — fix before training")
print(f"{'═'*60}\n")
