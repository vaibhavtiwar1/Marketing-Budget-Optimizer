"""Learn each channel's response curve from weekly history.

For every channel we try five curve shapes and a range of carryover rates
(adstock), keep the combination with the best AIC, and back-test it on the
most recent weeks. Everything is fitted on rescaled data so the result does
not depend on the currency unit.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeWarning, curve_fit

WEEKS_PER_MONTH = 52 / 12
CURRENT_WINDOW = 8        # "today's spend" = average of the last 8 weeks
BACKTEST_WEEKS = 16
BURN_IN = 4               # weeks dropped so carryover has time to build up
MIN_WEEKS = 26
DECAYS = np.round(np.arange(0.0, 0.81, 0.1), 2)


# ------------------------------------------------------------------
# Curve families (x and y are rescaled to roughly 1 before fitting)
# ------------------------------------------------------------------
def _sig(z):
    return 1.0 / (1.0 + np.exp(-z))


def _log(x, a, k):
    return a * np.log1p(x / k)


def _hill(x, a, k, s):
    xs = np.power(np.maximum(x, 0.0), s)
    return a * xs / (xs + k**s)


def _nexp(x, a, k):
    return a * (1.0 - np.exp(-x / k))


def _power(x, a, p):
    return a * np.power(np.maximum(x, 0.0), p)


def _threshold(x, a, m, w):
    base = _sig(-m / w)
    return a * (_sig((x - m) / w) - base) / (1.0 - base)


@dataclass(frozen=True)
class Family:
    key: str
    label: str          # plain-English name shown in the app
    describe: str
    func: object
    p0: tuple
    bounds: tuple


FAMILIES = {
    f.key: f
    for f in [
        Family("log", "Saturates early", "Strong first dollars, then flattens", _log,
               (1.0, 0.5), ((1e-6, 1e-3), (1e3, 1e3))),
        Family("hill", "S-curve", "Slow start, efficient middle, then a plateau", _hill,
               (2.0, 1.0, 1.5), ((1e-6, 1e-3, 0.5), (1e3, 1e2, 4.0))),
        Family("nexp", "Hits a ceiling", "Close to linear until the audience runs out", _nexp,
               (1.5, 1.0), ((1e-6, 1e-3), (1e3, 1e3))),
        Family("power", "Steady returns", "Diminishes slowly, no hard ceiling", _power,
               (1.0, 0.5), ((1e-6, 0.05), (1e3, 1.2))),
        Family("threshold", "Needs a minimum", "Little happens until spend passes a threshold", _threshold,
               (1.2, 0.8, 0.3), ((1e-6, 0.0, 0.02), (1e3, 10.0, 5.0))),
    ]
}


def adstock(spend, decay: float) -> np.ndarray:
    out = np.zeros(len(spend))
    carry = 0.0
    for i, s in enumerate(np.asarray(spend, dtype=float)):
        carry = s + decay * carry
        out[i] = carry
    return out


# ------------------------------------------------------------------
# Fitted channel
# ------------------------------------------------------------------
@dataclass(frozen=True)
class ChannelFit:
    channel: str
    family: str
    params: tuple
    decay: float
    x_scale: float
    y_scale: float
    r2: float
    n_weeks: int
    spend_min: float          # weekly, as observed
    spend_max: float
    current_weekly: float     # average of the last CURRENT_WINDOW weeks
    leads_current_weekly: float
    backtest_pred: float      # total leads over the back-test window
    backtest_actual: float
    alternates: tuple = field(default=())

    @property
    def label(self) -> str:
        return FAMILIES[self.family].label

    @property
    def describe(self) -> str:
        return FAMILIES[self.family].describe

    @property
    def quality(self) -> str:
        if self.r2 >= 0.6 and abs(self.backtest_error) <= 0.1:
            return "Strong"
        if self.r2 >= 0.3 and abs(self.backtest_error) <= 0.2:
            return "Fair"
        return "Weak"

    @property
    def backtest_error(self) -> float:
        return (self.backtest_pred - self.backtest_actual) / max(self.backtest_actual, 1e-9)

    def _f(self, x):
        return self.y_scale * FAMILIES[self.family].func(np.asarray(x, dtype=float) / self.x_scale, *self.params)

    def weekly_leads(self, weekly_spend):
        """Leads per week if this weekly spend is held steady (carryover included)."""
        b = np.maximum(np.asarray(weekly_spend, dtype=float), 0.0)
        out = self._f(b / (1.0 - self.decay))
        return float(out) if np.ndim(out) == 0 else out

    def monthly_leads(self, monthly_spend):
        return WEEKS_PER_MONTH * self.weekly_leads(np.asarray(monthly_spend, dtype=float) / WEEKS_PER_MONTH)

    def predict_series(self, spend):
        return self._f(adstock(spend, self.decay))

    def effective_spend(self, spend):
        """Observed weeks expressed as the steady weekly spend with the same carryover."""
        return adstock(spend, self.decay) * (1.0 - self.decay)


# ------------------------------------------------------------------
# Fitting
# ------------------------------------------------------------------
def _fit_one(fam: Family, x, y):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        params, _ = curve_fit(fam.func, x, y, p0=fam.p0, bounds=fam.bounds, maxfev=20000)
    pred = fam.func(x, *params)
    return tuple(float(p) for p in params), float(np.sum((y - pred) ** 2))


def fit_channel(channel: str, spend, leads) -> ChannelFit:
    spend = np.asarray(spend, dtype=float)
    leads = np.asarray(leads, dtype=float)
    n = len(spend)

    candidates = []
    for decay in DECAYS:
        x_all = adstock(spend, decay)
        x, y = x_all[BURN_IN:], leads[BURN_IN:]
        x_scale = float(np.median(x)) or 1.0
        y_scale = float(np.median(y)) or 1.0
        for fam in FAMILIES.values():
            try:
                params, sse = _fit_one(fam, x / x_scale, y / y_scale)
            except (RuntimeError, ValueError):
                continue
            m = len(y)
            k = len(fam.p0) + 1  # + carryover rate
            aic = m * np.log(max(sse, 1e-12) / m) + 2 * k
            candidates.append((aic, len(fam.p0), fam.key, decay, params, x_scale, y_scale, sse))

    candidates.sort(key=lambda c: c[0])
    best_aic = candidates[0][0]
    # Among near-ties (within 2 AIC), prefer the simpler curve.
    near = [c for c in candidates if c[0] - best_aic <= 2.0]
    aic, _, family, decay, params, x_scale, y_scale, sse = min(near, key=lambda c: (c[1], c[0]))

    y_fit = leads[BURN_IN:]
    r2 = 1.0 - sse * y_scale**2 / max(np.sum((y_fit - y_fit.mean()) ** 2), 1e-12)

    alternates = []
    for c in candidates:
        if c[2] != family and c[0] - best_aic <= 4.0 and FAMILIES[c[2]].label not in alternates:
            alternates.append(FAMILIES[c[2]].label)

    # Back-test: refit on all but the last weeks with the chosen shape and carryover.
    cut = n - BACKTEST_WEEKS
    x_all = adstock(spend, decay)
    try:
        bt_params, _ = _fit_one(FAMILIES[family], x_all[BURN_IN:cut] / x_scale, leads[BURN_IN:cut] / y_scale)
    except (RuntimeError, ValueError):
        bt_params = params
    bt_pred = float(np.sum(y_scale * FAMILIES[family].func(x_all[cut:] / x_scale, *bt_params)))

    return ChannelFit(
        channel=channel,
        family=family,
        params=params,
        decay=float(decay),
        x_scale=x_scale,
        y_scale=y_scale,
        r2=float(r2),
        n_weeks=n,
        spend_min=float(spend.min()),
        spend_max=float(spend.max()),
        current_weekly=float(spend[-CURRENT_WINDOW:].mean()),
        leads_current_weekly=float(leads[-CURRENT_WINDOW:].mean()),
        backtest_pred=bt_pred,
        backtest_actual=float(leads[cut:].sum()),
        alternates=tuple(alternates[:2]),
    )


# ------------------------------------------------------------------
# Input handling
# ------------------------------------------------------------------
COLUMN_ALIASES = {
    "week": ["week", "date", "week_start", "period"],
    "channel": ["channel", "source", "medium"],
    "spend": ["spend", "cost", "budget", "amount"],
    "leads": ["leads", "conversions", "mqls", "signups"],
}


@dataclass
class HistoryCheck:
    data: pd.DataFrame
    errors: list
    warnings: list


def clean_history(raw: pd.DataFrame) -> HistoryCheck:
    errors, warns = [], []
    lookup = {str(c).strip().lower(): c for c in raw.columns}
    rename = {}
    for target, names in COLUMN_ALIASES.items():
        found = next((lookup[n] for n in names if n in lookup), None)
        if found is None:
            errors.append(f"Missing a '{target}' column. Expected one of: {', '.join(names)}.")
        else:
            rename[found] = target
    if errors:
        return HistoryCheck(pd.DataFrame(), errors, warns)

    df = raw.rename(columns=rename)[list(COLUMN_ALIASES)].copy()
    df["week"] = pd.to_datetime(df["week"], errors="coerce", dayfirst=False)
    df["channel"] = df["channel"].astype(str).str.strip()
    df["spend"] = pd.to_numeric(df["spend"], errors="coerce")
    df["leads"] = pd.to_numeric(df["leads"], errors="coerce")

    bad = df["week"].isna() | df["spend"].isna() | df["leads"].isna() | (df["channel"] == "") | (df["channel"] == "nan")
    neg = (df["spend"] < 0) | (df["leads"] < 0)
    if bad.any():
        warns.append(f"Skipped {int(bad.sum())} rows with a missing or unreadable week, channel, spend or leads value.")
    if (neg & ~bad).any():
        warns.append(f"Skipped {int((neg & ~bad).sum())} rows with negative spend or leads.")
    df = df[~bad & ~neg]

    df = df.groupby(["channel", "week"], as_index=False)[["spend", "leads"]].sum().sort_values(["channel", "week"])

    keep = []
    for ch, g in df.groupby("channel"):
        if len(g) < MIN_WEEKS:
            warns.append(f"'{ch}' has {len(g)} weeks of data; at least {MIN_WEEKS} are needed, so it was left out.")
            continue
        if g["spend"].std() / max(g["spend"].mean(), 1e-9) < 0.1:
            warns.append(f"'{ch}' spend barely changed week to week, so its curve is mostly guesswork.")
        keep.append(ch)
    df = df[df["channel"].isin(keep)].reset_index(drop=True)
    if df.empty and not errors:
        errors.append(f"No channel has the {MIN_WEEKS}+ weeks of spend and leads needed to learn a curve.")
    return HistoryCheck(df, errors, warns)


def fit_all(history: pd.DataFrame) -> list[ChannelFit]:
    return [fit_channel(ch, g["spend"].to_numpy(), g["leads"].to_numpy())
            for ch, g in history.sort_values("week").groupby("channel", sort=False)]
