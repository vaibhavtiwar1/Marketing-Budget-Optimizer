import numpy as np
import pytest
from scipy.optimize import differential_evolution

from fitting import clean_history, fit_all
from planner import Rule, make_plan, marginal_cpl, scaled_current_for_budget, scaled_current_for_target
from sample_data import make_sample_data


@pytest.fixture(scope="module")
def fits():
    return fit_all(clean_history(make_sample_data()).data)


def _global(fits, lo, hi, goal, value):
    """Brute-force reference with a penalty for missing the goal."""
    def leads(b):
        return sum(f.monthly_leads(x) for f, x in zip(fits, b))

    if goal == "target":
        fn = lambda b: sum(b) + 1e3 * max(0.0, value - leads(b))
    else:
        fn = lambda b: -leads(b) + 10 * abs(sum(b) - value)
    return differential_evolution(fn, list(zip(lo, hi)), seed=3, tol=1e-9, maxiter=4000, polish=True)


@pytest.mark.parametrize("target", [900, 1200, 1500])
def test_target_plan_is_globally_cheapest(fits, target):
    plan = make_plan(fits, {}, "target", target)
    assert plan.ok and plan.total_leads >= target - 1e-3
    ref = _global(fits, plan.lo, plan.hi, "target", target)
    assert plan.total_spend <= ref.fun * 1.002


@pytest.mark.parametrize("budget", [45000, 65000])
def test_budget_plan_maximises_leads(fits, budget):
    plan = make_plan(fits, {}, "budget", budget)
    assert plan.ok and plan.total_spend == pytest.approx(budget, rel=1e-4)
    ref = _global(fits, plan.lo, plan.hi, "budget", budget)
    assert plan.total_leads >= -ref.fun * 0.998


def test_next_lead_cost_evens_out_for_unconstrained_channels(fits):
    plan = make_plan(fits, {}, "target", 1200)
    free = [marginal_cpl(f, b) for f, b, lo, hi in zip(fits, plan.budgets, plan.lo, plan.hi) if lo + 1 < b < hi - 1]
    assert len(free) >= 3
    assert max(free) / min(free) < 1.05


def test_plan_beats_scaling_todays_mix(fits):
    plan = make_plan(fits, {}, "target", 1200)
    assert plan.total_spend < scaled_current_for_target(fits, 1200)
    plan_b = make_plan(fits, {}, "budget", 65000)
    assert plan_b.total_leads > scaled_current_for_budget(fits, 65000)


def test_rules_are_respected(fits):
    names = [f.channel for f in fits]
    rules = {"Google Search": Rule(max_change=0.2), "Meta Ads": Rule(include=False),
             "Email nurture": Rule(min_month=6000, max_month=6500)}
    plan = make_plan(fits, rules, "target", 1100)
    assert plan.ok
    b = dict(zip(names, plan.budgets))
    cur = dict(zip(names, plan.current))
    assert b["Meta Ads"] == 0
    assert 0.8 * cur["Google Search"] - 1 <= b["Google Search"] <= 1.2 * cur["Google Search"] + 1
    assert 6000 - 1 <= b["Email nurture"] <= 6500 + 1


def test_problem_cases_are_reported(fits):
    assert make_plan(fits, {}, "target", 10**6).reason == "unreachable"
    assert make_plan(fits, {"Meta Ads": Rule(min_month=5000, max_month=1000)}, "target", 900).reason == "bad_limits"
    assert make_plan(fits, {f.channel: Rule(min_month=5000) for f in fits}, "budget", 20000).reason == "budget_too_low"
    capped = make_plan(fits, {}, "budget", 10**7)
    assert capped.ok and capped.reason == "budget_capped"
    assert capped.total_spend == pytest.approx(capped.hi.sum())
