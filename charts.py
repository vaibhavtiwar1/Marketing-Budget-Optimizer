"""Plotly figures, styled to match the app theme: muted greys, one accent."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from fitting import WEEKS_PER_MONTH, ChannelFit
from planner import Plan, marginal_cpl

ACCENT = "#F28C38"
TEXT = "#E9E6DF"
MUTED = "#8F8B84"
GREY = "#5E5B55"
GRID = "#262522"
FONT = "IBM Plex Sans, sans-serif"
MONO = "IBM Plex Mono, monospace"


def _layout(fig: go.Figure, height: int, **kw) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=16, t=8, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=MUTED, size=13),
        hoverlabel=dict(font=dict(family=MONO, size=12), bgcolor="#1C1B19", bordercolor=GRID),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0,
                    font=dict(color=MUTED, size=12), bgcolor="rgba(0,0,0,0)"),
        **kw,
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(family=MONO, size=11))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=TEXT, size=13))
    return fig


def _k(v: float) -> str:
    return f"${v / 1000:,.1f}K" if v >= 1000 else f"${v:,.0f}"


def budget_shift(plan: Plan) -> go.Figure:
    order = np.argsort(plan.budgets)  # largest at the top
    names = [plan.channels[i] for i in order]
    cur = plan.current[order]
    rec = plan.budgets[order]
    fig = go.Figure()
    fig.add_bar(y=names, x=cur, orientation="h", name="Today", marker_color=GREY,
                hovertemplate="%{y}<br>Today: $%{x:,.0f}/mo<extra></extra>")
    fig.add_bar(y=names, x=rec, orientation="h", name="Recommended", marker_color=ACCENT,
                text=[_k(v) for v in rec], textposition="outside", textfont=dict(family=MONO, size=12, color=TEXT),
                cliponaxis=False,
                hovertemplate="%{y}<br>Recommended: $%{x:,.0f}/mo<extra></extra>")
    _layout(fig, 60 + 64 * len(names), barmode="group", bargap=0.35, bargroupgap=0.08)
    fig.update_xaxes(tickprefix="$", tickformat="~s", title=dict(text="Monthly spend", font=dict(size=12)))
    fig.update_layout(legend=dict(traceorder="reversed"))
    return fig


def next_lead_cost(plan: Plan, fits: list[ChannelFit]) -> go.Figure:
    rows = []
    for f, c, b in zip(fits, plan.current, plan.budgets):
        rows.append((f.channel, marginal_cpl(f, c) if c > 0 else None, marginal_cpl(f, b) if b > 0 else None))
    rows.sort(key=lambda r: -(r[1] or 0))
    fig = go.Figure()
    for name, today, after in rows:
        if today is not None and after is not None:
            fig.add_scatter(x=[today, after], y=[name, name], mode="lines",
                            line=dict(color=GREY, width=2), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=[r[1] for r in rows], y=[r[0] for r in rows], mode="markers", name="Today",
                    marker=dict(size=11, color="#121211", line=dict(color=MUTED, width=2)),
                    hovertemplate="%{y}<br>Today: $%{x:,.0f} per extra lead<extra></extra>")
    fig.add_scatter(x=[r[2] for r in rows], y=[r[0] for r in rows], mode="markers", name="With plan",
                    marker=dict(size=11, color=ACCENT),
                    hovertemplate="%{y}<br>With plan: $%{x:,.0f} per extra lead<extra></extra>")
    _layout(fig, 60 + 56 * len(rows))
    fig.update_xaxes(tickprefix="$", title=dict(text="Cost of the next lead", font=dict(size=12)), rangemode="tozero")
    return fig


def response_curve(fit: ChannelFit, spend, leads, today_weekly: float, plan_weekly: float) -> go.Figure:
    eff = fit.effective_spend(spend)
    x_max = max(fit.spend_max, plan_weekly, today_weekly) * 1.3
    xs_in = np.linspace(0, fit.spend_max, 160)
    xs_out = np.linspace(fit.spend_max, x_max, 40)
    fig = go.Figure()
    fig.add_scatter(x=eff, y=leads, mode="markers", name="Past weeks",
                    marker=dict(size=7, color=MUTED, opacity=0.45),
                    hovertemplate="Spend $%{x:,.0f}<br>%{y} leads<extra></extra>")
    fig.add_scatter(x=xs_in, y=fit.weekly_leads(xs_in), mode="lines", name="Fitted curve",
                    line=dict(color=TEXT, width=2), hoverinfo="skip")
    fig.add_scatter(x=xs_out, y=fit.weekly_leads(xs_out), mode="lines", name="Beyond your data",
                    line=dict(color=TEXT, width=1.5, dash="dot"), hoverinfo="skip")
    fig.add_scatter(x=[today_weekly], y=[fit.weekly_leads(today_weekly)], mode="markers", name="Today",
                    marker=dict(size=13, color="#121211", line=dict(color=MUTED, width=2)),
                    hovertemplate="Today: $%{x:,.0f}/wk → %{y:.0f} leads<extra></extra>")
    fig.add_scatter(x=[plan_weekly], y=[fit.weekly_leads(plan_weekly)], mode="markers", name="Recommended",
                    marker=dict(size=13, color=ACCENT),
                    hovertemplate="Plan: $%{x:,.0f}/wk → %{y:.0f} leads<extra></extra>")
    _layout(fig, 380)
    fig.update_xaxes(tickprefix="$", tickformat="~s", title=dict(text="Weekly spend (adjusted for carryover)", font=dict(size=12)))
    fig.update_yaxes(title=dict(text="Leads per week", font=dict(size=12)), tickfont=dict(family=MONO, size=11, color=MUTED), rangemode="tozero")
    return fig


def scenario_cpl(names, cpls) -> go.Figure:
    """Horizontal bars; the cheapest scenario gets the accent."""
    names, cpls = list(names)[::-1], list(cpls)[::-1]
    best = min(cpls)
    fig = go.Figure()
    fig.add_bar(y=names, x=cpls, orientation="h",
                marker_color=[ACCENT if c == best else GREY for c in cpls],
                text=[f"${c:,.2f}" for c in cpls], textposition="outside", cliponaxis=False,
                textfont=dict(family=MONO, size=12, color=TEXT),
                hovertemplate="%{y}<br>$%{x:,.2f} per lead<extra></extra>")
    _layout(fig, 40 + 48 * len(names), bargap=0.45, showlegend=False)
    fig.update_xaxes(tickprefix="$", rangemode="tozero", title=dict(text="Cost per lead", font=dict(size=12)))
    return fig


__all__ = ["budget_shift", "next_lead_cost", "response_curve", "scenario_cpl", "WEEKS_PER_MONTH"]
