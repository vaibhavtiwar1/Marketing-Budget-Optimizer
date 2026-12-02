"""Synthetic but realistic weekly marketing history for demos.

A B2B software company, 104 weeks, five channels. Each channel has a known
response curve and carryover, so the app's curve fitting can be checked
against the truth. The current mix is deliberately a bit off-balance
(Search is over-funded, LinkedIn and Email under-funded), which is typical.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WEEKS = 104
START = "2024-12-02"  # Mondays, ending late November 2026

# name: (base weekly spend $, true shape, params, carryover)
TRUE_CHANNELS = {
    "Google Search": (6000, "log", {"a": 60.0, "k": 1500.0}, 0.0),
    "LinkedIn Ads": (2500, "hill", {"a": 180.0, "k": 6000.0, "s": 1.6}, 0.35),
    "Meta Ads": (2000, "hill", {"a": 70.0, "k": 3000.0, "s": 2.0}, 0.2),
    "Email nurture": (800, "nexp", {"a": 55.0, "k": 600.0}, 0.0),
    "Content & SEO": (3000, "power", {"a": 0.81, "p": 0.45}, 0.6),
}


def true_response(shape: str, p: dict, x):
    x = np.asarray(x, dtype=float)
    if shape == "log":
        return p["a"] * np.log1p(x / p["k"])
    if shape == "hill":
        return p["a"] * x ** p["s"] / (x ** p["s"] + p["k"] ** p["s"])
    if shape == "nexp":
        return p["a"] * (1 - np.exp(-x / p["k"]))
    if shape == "power":
        return p["a"] * x ** p["p"]
    raise ValueError(shape)


def adstock(spend, decay: float):
    out = np.zeros(len(spend))
    carry = 0.0
    for i, s in enumerate(spend):
        carry = s + decay * carry
        out[i] = carry
    return out


def make_sample_data(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    weeks = pd.date_range(START, periods=WEEKS, freq="W-MON")
    t = np.arange(WEEKS)
    rows = []
    for name, (base, shape, params, decay) in TRUE_CHANNELS.items():
        drift = 0.75 + 0.35 * t / (WEEKS - 1)                     # budgets grew over two years
        wave = 1 + 0.25 * np.sin(2 * np.pi * t / 26 + rng.uniform(0, 6))  # campaign cycles
        noise = np.exp(rng.normal(0, 0.28, WEEKS))
        spend = np.round(base * drift * wave * noise / 1.1, -1)
        expected = true_response(shape, params, adstock(spend, decay))
        leads = rng.poisson(expected)
        rows.append(pd.DataFrame({"week": weeks, "channel": name, "spend": spend, "leads": leads}))
    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":  # write the sample as a CSV, e.g. to try the upload flow
    make_sample_data().to_csv("sample_b2b_weekly.csv", index=False)
