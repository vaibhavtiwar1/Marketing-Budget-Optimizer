import numpy as np
import pandas as pd
import pytest

from fitting import clean_history, fit_all, fit_channel
from sample_data import TRUE_CHANNELS, make_sample_data, true_response


@pytest.fixture(scope="module")
def fits():
    return {f.channel: f for f in fit_all(clean_history(make_sample_data()).data)}


def test_every_sample_channel_is_fitted(fits):
    assert set(fits) == set(TRUE_CHANNELS)


@pytest.mark.parametrize("channel", list(TRUE_CHANNELS))
def test_fit_matches_truth_inside_the_data_range(fits, channel):
    f = fits[channel]
    _, shape, params, decay = TRUE_CHANNELS[channel]
    for mult in (0.6, 1.0, 1.3):
        b = mult * f.current_weekly
        truth = true_response(shape, params, b / (1 - decay))
        assert f.weekly_leads(b) == pytest.approx(truth, rel=0.12)


@pytest.mark.parametrize("channel", list(TRUE_CHANNELS))
def test_backtest_is_close(fits, channel):
    assert abs(fits[channel].backtest_error) < 0.12


def test_fit_does_not_depend_on_currency_unit():
    d = make_sample_data()
    g = d[d.channel == "LinkedIn Ads"]
    a = fit_channel("x", g.spend.to_numpy(), g.leads.to_numpy())
    b = fit_channel("x", g.spend.to_numpy() * 1000, g.leads.to_numpy())
    assert a.family == b.family and a.decay == b.decay
    assert b.weekly_leads(2500 * 1000) == pytest.approx(a.weekly_leads(2500), rel=1e-4)


def test_clean_history_accepts_column_aliases_and_flags_problems():
    d = make_sample_data().rename(columns={"week": "Date", "spend": "Cost", "leads": "Conversions"})
    short = pd.DataFrame({"Date": pd.date_range("2026-01-05", periods=10, freq="W-MON"), "channel": "TikTok",
                          "Cost": 100.0, "Conversions": 3})
    bad = pd.DataFrame({"Date": ["not a date"], "channel": ["Search"], "Cost": [5], "Conversions": [1]})
    check = clean_history(pd.concat([d, short, bad], ignore_index=True))
    assert not check.errors
    assert "TikTok" not in set(check.data.channel)
    assert any("TikTok" in w for w in check.warnings)
    assert any("Skipped 1 rows" in w for w in check.warnings)


def test_clean_history_reports_missing_columns():
    check = clean_history(pd.DataFrame({"week": [], "channel": []}))
    assert len(check.errors) == 2
