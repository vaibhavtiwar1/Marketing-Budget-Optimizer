"""Response-curve engine for the Marketing Budget Optimizer.

Every curve is expressed relative to the channel's own past variable spend
(x = variable budget / past variable spend). Because of that, the plan does not
depend on the unit the spend is typed in (K, pounds, millions), and each curve
passes exactly through the channel's historical spend/leads point.

The curve shape constants below are assumptions, not fitted values. They are
kept in one place so they are easy to tune or, later, to fit from data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

# ------------------------------------------------------------------
# Curve shapes (x = variable budget relative to past variable spend)
# ------------------------------------------------------------------
LOG_RATE = 4.0         # higher = saturates sooner
NEXP_RATE = 1.0        # past spend reached ~63% of the audience ceiling
SIGMOID_MID = 0.5      # threshold sits at half of past variable spend
SIGMOID_STEEPNESS = 8.0

_SIG0 = 1.0 / (1.0 + np.exp(SIGMOID_STEEPNESS * SIGMOID_MID))


def _log(x):
    return np.log1p(LOG_RATE * x)


def _hill(x):
    return x**2 / (x**2 + 1.0)  # half-saturation at past spend


def _nexp(x):
    return 1.0 - np.exp(-NEXP_RATE * x)


def _power(x):
    return np.sqrt(x)


def _sigmoid(x):
    raw = 1.0 / (1.0 + np.exp(-SIGMOID_STEEPNESS * (x - SIGMOID_MID)))
    return (raw - _SIG0) / (1.0 - _SIG0)  # rescaled so 0 spend gives 0 leads


CURVES = {
    "Logarithmic (Search)": _log,
    "Hill Function (S-Curve)": _hill,
    "Negative Exponential (Email Ceiling)": _nexp,
    "Power Law (Compounding)": _power,
    "Shifted Sigmoid (Threshold)": _sigmoid,
}
MODEL_OPTIONS = list(CURVES)

_KEYWORDS = [
    (["search", "google", "bing"], "Logarithmic (Search)"),
    (["social", "meta", "tiktok", "linkedin", "instagram", "facebook"], "Hill Function (S-Curve)"),
    (["email", "newsletter", "sms", "hubspot", "mailchimp"], "Negative Exponential (Email Ceiling)"),
    (["seo", "content", "organic", "blog"], "Power Law (Compounding)"),
    (["show", "event", "billboard", "pr", "sponsorship"], "Shifted Sigmoid (Threshold)"),
]

LEARNING_FLOOR_SHARE = 0.5   # "learning budget" keeps >= 50% of past variable spend
DEFAULT_MAX_SCALE = 10.0     # never extrapolate beyond 10x past variable spend


def guess_default_model(channel_name: str) -> str:
    name = str(channel_name).lower()
    for keywords, model in _KEYWORDS:
        if any(k in name for k in keywords):
            return model
    return "Logarithmic (Search)"


# ------------------------------------------------------------------
# Input cleaning
# ------------------------------------------------------------------
@dataclass
class TableCheck:
    rows: pd.DataFrame          # clean rows: Channel, Past Spend (K), Past Leads
    errors: list[str]           # block optimisation
    warnings: list[str]         # rows that were skipped


def clean_channel_table(df: pd.DataFrame) -> TableCheck:
    """Validate the sidebar table before any widget or maths uses it."""
    errors: list[str] = []
    warnings: list[str] = []
    work = df.copy()
    work["Channel"] = work["Channel"].apply(lambda v: "" if pd.isna(v) else str(v).strip())
    work["Past Spend (K)"] = pd.to_numeric(work["Past Spend (K)"], errors="coerce")
    work["Past Leads"] = pd.to_numeric(work["Past Leads"], errors="coerce")

    keep = []
    for i, row in work.iterrows():
        name, spend, leads = row["Channel"], row["Past Spend (K)"], row["Past Leads"]
        has_numbers = pd.notna(spend) or pd.notna(leads)
        if name == "":
            if has_numbers:
                warnings.append(f"Row {i + 1} has numbers but no channel name, so it was skipped.")
            continue
        if pd.isna(spend) or pd.isna(leads) or spend <= 0 or leads <= 0:
            warnings.append(f"'{name}' needs a past spend and past leads above zero, so it was skipped.")
            continue
        keep.append(i)

    rows = work.loc[keep, ["Channel", "Past Spend (K)", "Past Leads"]].reset_index(drop=True)

    lowered = rows["Channel"].str.lower()
    dupes = sorted(set(rows.loc[lowered.duplicated(keep=False), "Channel"]))
    if dupes:
        errors.append("Each channel needs a unique name. Duplicates: " + ", ".join(f"'{d}'" for d in dupes) + ".")

    return TableCheck(rows=rows, errors=errors, warnings=warnings)


# ------------------------------------------------------------------
# Channel model
# ------------------------------------------------------------------
@dataclass(frozen=True)
class Channel:
    name: str
    model: str
    past_spend: float
    past_leads: float
    fixed_cost: float = 0.0
    learning_floor: bool = False

    def validate(self) -> str | None:
        if self.model not in CURVES:
            return f"'{self.name}': unknown curve '{self.model}'."
        if self.fixed_cost < 0:
            return f"'{self.name}': fixed cost cannot be negative."
        if self.fixed_cost >= self.past_spend:
            return (
                f"'{self.name}': fixed cost ({self.fixed_cost:g}K) must be lower than past spend "
                f"({self.past_spend:g}K). Otherwise there is no variable spend to learn the curve from."
            )
        return None

    @property
    def var_spend(self) -> float:
        return self.past_spend - self.fixed_cost

    @property
    def min_budget(self) -> float:
        floor = LEARNING_FLOOR_SHARE * self.var_spend if self.learning_floor else 0.0
        return self.fixed_cost + floor

    def max_budget(self, max_scale: float = DEFAULT_MAX_SCALE) -> float:
        return self.fixed_cost + max_scale * self.var_spend

    def leads(self, budget):
        """Expected leads for a budget (scalar or array), in the same unit as past spend."""
        curve = CURVES[self.model]
        x = np.maximum(np.asarray(budget, dtype=float) - self.fixed_cost, 0.0) / self.var_spend
        out = self.past_leads * curve(x) / curve(1.0)
        return float(out) if np.ndim(out) == 0 else out


# ------------------------------------------------------------------
# Optimiser
# ------------------------------------------------------------------
@dataclass
class Plan:
    success: bool
    message: str
    budgets: np.ndarray
    leads: np.ndarray
    max_leads: float
    starts_tried: int = 0

    @property
    def total_spend(self) -> float:
        return float(np.sum(self.budgets))

    @property
    def total_leads(self) -> float:
        return float(np.sum(self.leads))


def max_achievable_leads(channels: list[Channel], max_scale: float = DEFAULT_MAX_SCALE) -> float:
    return float(sum(c.leads(c.max_budget(max_scale)) for c in channels))


def _starting_points(channels: list[Channel], n_random: int, seed: int) -> list[np.ndarray]:
    """Starting points in normalised [0, 1] space, spread so no channel is ignored."""
    n = len(channels)
    starts = [np.full(n, v) for v in (0.05, 0.15, 0.35, 0.7)]
    for i in range(n):  # each channel gets a run where it carries most of the budget
        z = np.full(n, 0.02)
        z[i] = 0.5
        starts.append(z)
    rng = np.random.default_rng(seed)
    starts.extend(rng.uniform(0.0, 0.6, size=(n_random, n)))
    return starts


def optimise(
    channels: list[Channel],
    target_leads: float,
    max_scale: float = DEFAULT_MAX_SCALE,
    n_random: int = 20,
    seed: int = 0,
) -> Plan:
    """Cheapest budget split that reaches target_leads.

    The curves are non-convex (S-curves and thresholds), so a single local solve
    can get stuck. We run SLSQP from many starting points and keep the cheapest
    plan that meets the target.
    """
    n = len(channels)
    lo = np.array([c.min_budget for c in channels])
    hi = np.array([c.max_budget(max_scale) for c in channels])
    max_leads = max_achievable_leads(channels, max_scale)

    if target_leads > max_leads:
        return Plan(False, "infeasible", lo, np.array([c.leads(b) for c, b in zip(channels, lo)]), max_leads)

    span = hi - lo
    scale = float(np.sum([c.past_spend for c in channels]))

    def to_budget(z):
        return lo + np.clip(z, 0.0, 1.0) * span

    def objective(z):
        return float(np.sum(to_budget(z))) / scale

    def lead_gap(z):
        b = to_budget(z)
        return (sum(c.leads(bi) for c, bi in zip(channels, b)) - target_leads) / target_leads

    best_z, best_cost, tried = None, np.inf, 0
    for z0 in _starting_points(channels, n_random, seed):
        tried += 1
        res = minimize(
            objective, z0, method="SLSQP",
            bounds=[(0.0, 1.0)] * n,
            constraints=[{"type": "ineq", "fun": lead_gap}],
            options={"maxiter": 300, "ftol": 1e-10},
        )
        if lead_gap(res.x) < -1e-6:
            continue
        cost = objective(res.x)
        if cost < best_cost:
            best_z, best_cost = res.x, cost

    if best_z is None:
        return Plan(False, "no_convergence", lo, np.array([c.leads(b) for c, b in zip(channels, lo)]), max_leads, tried)

    budgets = to_budget(best_z)
    leads = np.array([c.leads(b) for c, b in zip(channels, budgets)])
    return Plan(True, "ok", budgets, leads, max_leads, tried)


def cost_per_lead(spend_k: float, leads: float) -> float | None:
    """Cost per lead in currency units (spend is entered in thousands)."""
    return spend_k * 1000.0 / leads if leads > 0 else None
