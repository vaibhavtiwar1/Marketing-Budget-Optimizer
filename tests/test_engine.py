import numpy as np
import pandas as pd
import pytest
from scipy.optimize import differential_evolution

from engine import (
    CURVES,
    Channel,
    clean_channel_table,
    cost_per_lead,
    guess_default_model,
    optimise,
)

DEFAULT_MIX = [
    Channel("Google Paid Search", "Logarithmic (Search)", 5, 250),
    Channel("Meta Paid Social", "Hill Function (S-Curve)", 4, 180),
    Channel("HubSpot Email Blast", "Negative Exponential (Email Ceiling)", 1, 95),
    Channel("SEO Blog Content", "Power Law (Compounding)", 3, 120),
]


def global_best_spend(channels, target):
    """Brute-force reference answer using a global optimiser."""
    bounds = [(c.min_budget, c.max_budget()) for c in channels]

    def penalised(b):
        shortfall = max(0.0, target - sum(c.leads(x) for c, x in zip(channels, b)))
        return sum(b) + 1e4 * shortfall

    return differential_evolution(penalised, bounds, seed=1, tol=1e-10, maxiter=3000).fun


@pytest.mark.parametrize("model", list(CURVES))
def test_every_curve_passes_through_the_historical_point(model):
    ch = Channel("x", model, past_spend=7, past_leads=210, fixed_cost=2)
    assert ch.leads(7) == pytest.approx(210)
    assert ch.leads(2) == pytest.approx(0, abs=1e-9)   # nothing below fixed cost
    assert ch.leads(30) > ch.leads(7)                  # more spend never hurts


def test_plan_does_not_depend_on_spend_unit():
    in_k = optimise(DEFAULT_MIX, 500)
    in_dollars = optimise(
        [Channel(c.name, c.model, c.past_spend * 1000, c.past_leads) for c in DEFAULT_MIX], 500
    )
    assert in_k.success and in_dollars.success
    np.testing.assert_allclose(in_dollars.budgets, in_k.budgets * 1000, rtol=1e-4)


@pytest.mark.parametrize("target", [300, 500, 800])
def test_default_mix_matches_global_optimum(target):
    plan = optimise(DEFAULT_MIX, target)
    assert plan.success
    assert plan.total_leads >= target - 1e-3
    assert plan.total_spend == pytest.approx(global_best_spend(DEFAULT_MIX, target), rel=1e-3)


def test_threshold_channel_is_not_ignored():
    # The old single-start solver spent ~35K here; the true optimum is far cheaper.
    mix = [
        Channel("Search", "Logarithmic (Search)", 5, 250),
        Channel("Trade Show", "Shifted Sigmoid (Threshold)", 10, 400),
    ]
    plan = optimise(mix, 500)
    assert plan.success
    assert plan.budgets[1] > 0.5   # trade show gets funded
    assert plan.total_spend == pytest.approx(global_best_spend(mix, 500), rel=1e-3)


def test_learning_floor_and_fixed_cost_are_respected():
    mix = [
        Channel("Search", "Logarithmic (Search)", 5, 250, fixed_cost=1),
        Channel("Meta", "Hill Function (S-Curve)", 4, 180, learning_floor=True),
    ]
    plan = optimise(mix, 100)
    assert plan.success
    assert plan.budgets[0] >= 1 - 1e-9
    assert plan.budgets[1] >= 2 - 1e-9   # 50% of 4K past spend


def test_fixed_cost_at_or_above_past_spend_is_rejected():
    assert Channel("x", "Logarithmic (Search)", 5, 250, fixed_cost=6).validate()
    assert Channel("x", "Logarithmic (Search)", 5, 250, fixed_cost=5).validate()
    assert Channel("x", "Logarithmic (Search)", 5, 250, fixed_cost=4.9).validate() is None


def test_unreachable_target_is_reported():
    plan = optimise(DEFAULT_MIX, 10**6)
    assert not plan.success and plan.message == "infeasible"
    assert plan.max_leads < 10**6


def test_cost_per_lead_is_in_currency_not_thousands():
    assert cost_per_lead(8.0, 500) == pytest.approx(16.0)
    assert cost_per_lead(1.0, 0) is None


def test_table_cleaning_flags_duplicates_and_skips_bad_rows():
    df = pd.DataFrame({
        "Channel": ["Search", " search ", "   ", None, "Email", "Events"],
        "Past Spend (K)": [5, 3, 2, None, 0, "abc"],
        "Past Leads": [250, 100, 50, None, 40, 10],
    })
    check = clean_channel_table(df)
    assert any("Duplicates" in e for e in check.errors)
    assert list(check.rows["Channel"]) == ["Search", "search"]
    assert len(check.warnings) == 3   # blank name with numbers, zero spend, non-numeric spend


def test_keyword_guess():
    assert guess_default_model("Google Ads") == "Logarithmic (Search)"
    assert guess_default_model("TikTok") == "Hill Function (S-Curve)"
    assert guess_default_model("Something new") == "Logarithmic (Search)"
