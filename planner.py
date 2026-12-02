"""Turn fitted response curves into a monthly budget plan.

Two goals are supported:
  * target: the cheapest plan that reaches a monthly lead target
  * budget: the most leads for a fixed monthly budget

Both respect per-channel limits. The curves are not convex (S-curves,
thresholds), so the solver starts from many points and keeps the best.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, minimize

from fitting import WEEKS_PER_MONTH, ChannelFit


@dataclass(frozen=True)
class Rule:
    include: bool = True
    min_month: float = 0.0
    max_month: float | None = None      # None = highest weekly spend seen in the data
    max_change: float | None = None     # e.g. 0.3 = stay within +/-30% of current spend


@dataclass
class Plan:
    ok: bool
    reason: str               # "ok", "unreachable", "budget_too_low", "budget_capped", "bad_limits", "no_solution"
    channels: list
    budgets: np.ndarray       # monthly
    leads: np.ndarray         # monthly
    current: np.ndarray       # monthly spend today
    current_leads: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    detail: str = ""

    @property
    def total_spend(self) -> float:
        return float(self.budgets.sum())

    @property
    def total_leads(self) -> float:
        return float(self.leads.sum())

    @property
    def cpl(self) -> float | None:
        return self.total_spend / self.total_leads if self.total_leads > 0 else None


def current_monthly(fit: ChannelFit) -> float:
    return fit.current_weekly * WEEKS_PER_MONTH


def bounds_for(fit: ChannelFit, rule: Rule) -> tuple[float, float]:
    if not rule.include:
        return 0.0, 0.0
    cur = current_monthly(fit)
    hi = rule.max_month if rule.max_month is not None else fit.spend_max * WEEKS_PER_MONTH
    lo = rule.min_month
    if rule.max_change is not None:
        lo = max(lo, cur * (1 - rule.max_change))
        hi = min(hi, cur * (1 + rule.max_change))
    return float(lo), float(hi)


def total_leads(fits, budgets) -> float:
    return float(sum(f.monthly_leads(b) for f, b in zip(fits, budgets)))


def marginal_cpl(fit: ChannelFit, monthly_budget: float) -> float | None:
    """Cost of one more lead at this monthly budget ($ per lead)."""
    h = max(1.0, 0.002 * monthly_budget)
    lo = max(monthly_budget - h, 0.0)
    slope = (fit.monthly_leads(monthly_budget + h) - fit.monthly_leads(lo)) / (monthly_budget + h - lo)
    return 1.0 / slope if slope > 1e-9 else None


def _starts(n, current_z, n_random, seed):
    starts = [np.clip(current_z, 0, 1)] + [np.full(n, v) for v in (0.1, 0.3, 0.5, 0.8)]
    for i in range(n):
        z = np.full(n, 0.05)
        z[i] = 0.8
        starts.append(z)
    starts.extend(np.random.default_rng(seed).uniform(0, 1, size=(n_random, n)))
    return starts


def make_plan(fits: list[ChannelFit], rules: dict, goal: str, value: float,
              n_random: int = 16, seed: int = 0) -> Plan:
    n = len(fits)
    names = [f.channel for f in fits]
    cur = np.array([current_monthly(f) for f in fits])
    cur_leads = np.array([f.monthly_leads(c) for f, c in zip(fits, cur)])
    lo, hi = np.zeros(n), np.zeros(n)
    for i, f in enumerate(fits):
        lo[i], hi[i] = bounds_for(f, rules.get(f.channel, Rule()))

    def result(ok, reason, budgets, detail=""):
        leads = np.array([f.monthly_leads(b) for f, b in zip(fits, budgets)])
        return Plan(ok, reason, names, budgets, leads, cur, cur_leads, lo, hi, detail)

    bad = [names[i] for i in range(n) if lo[i] > hi[i] + 1e-9]
    if bad:
        return result(False, "bad_limits", lo.copy(), ", ".join(bad))

    span = np.where(hi - lo > 1e-9, hi - lo, 0.0)
    scale = max(float(cur.sum()), 1.0)

    def to_b(z):
        return lo + np.clip(z, 0, 1) * span

    cur_z = np.divide(cur - lo, span, out=np.zeros(n), where=span > 0)
    best, best_score = None, np.inf

    if goal == "target":
        max_leads = total_leads(fits, hi)
        if value > max_leads:
            return result(False, "unreachable", hi.copy(), f"{max_leads:,.0f}")
        obj = lambda z: float(np.sum(to_b(z))) / scale
        cons = [{"type": "ineq", "fun": lambda z: (total_leads(fits, to_b(z)) - value) / value}]
        feasible = lambda z: total_leads(fits, to_b(z)) >= value * (1 - 1e-6)
        reason = "ok"
    else:
        budget = value
        if budget < lo.sum() - 1e-6:
            return result(False, "budget_too_low", lo.copy(), f"{lo.sum():,.0f}")
        reason = "ok"
        if budget > hi.sum():
            budget, reason = float(hi.sum()), "budget_capped"
        obj = lambda z: -total_leads(fits, to_b(z)) / max(cur_leads.sum(), 1.0)
        cons = [{"type": "eq", "fun": lambda z: (float(np.sum(to_b(z))) - budget) / scale}]
        feasible = lambda z: abs(float(np.sum(to_b(z))) - budget) <= 1e-4 * scale

    for z0 in _starts(n, cur_z, n_random, seed):
        res = minimize(obj, z0, method="SLSQP", bounds=[(0, 1)] * n, constraints=cons,
                       options={"maxiter": 400, "ftol": 1e-11})
        if not feasible(res.x):
            continue
        score = obj(res.x)
        if score < best_score:
            best, best_score = res.x, score

    if best is None:
        return result(False, "no_solution", lo.copy())
    plan = result(True, reason, to_b(best))
    if goal == "budget" and reason == "budget_capped":
        plan.detail = f"{hi.sum():,.0f}"
    return plan


# ------------------------------------------------------------------
# Baseline: what today's mix would need / deliver
# ------------------------------------------------------------------
def scaled_current_for_target(fits, target: float) -> float | None:
    """Total monthly spend if every channel is scaled by the same factor until it hits the target."""
    cur = np.array([current_monthly(f) for f in fits])
    if cur.sum() <= 0:
        return None
    gap = lambda s: total_leads(fits, s * cur) - target
    hi = 1.0
    while gap(hi) < 0:
        hi *= 2
        if hi > 64:
            return None
    s = brentq(gap, 0.0, hi, xtol=1e-6)
    return float(s * cur.sum())


def scaled_current_for_budget(fits, budget: float) -> float:
    """Leads if today's mix is scaled up or down to this budget."""
    cur = np.array([current_monthly(f) for f in fits])
    return total_leads(fits, cur * budget / cur.sum())
