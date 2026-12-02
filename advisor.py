"""Gemini advisor: explains the current plan in plain business language."""

from __future__ import annotations

from fitting import ChannelFit
from planner import Plan, marginal_cpl

DEFAULT_MODEL = "gemini-2.5-flash"


def plan_context(plan: Plan, fits: list[ChannelFit], goal_text: str, baseline_text: str) -> str:
    lines = [f"Goal: {goal_text}", f"Comparison with today's mix: {baseline_text}",
             f"Plan total: ${plan.total_spend:,.0f}/month for {plan.total_leads:,.0f} leads/month "
             f"(${plan.cpl:,.2f} per lead).", "", "Per channel (monthly):"]
    for f, cur, rec, lo, hi in zip(fits, plan.current, plan.budgets, plan.lo, plan.hi):
        m_today = marginal_cpl(f, cur) if cur > 0 else None
        m_plan = marginal_cpl(f, rec) if rec > 0 else None
        at_limit = " (held at a limit)" if rec >= hi - 1 or (lo > 0 and rec <= lo + 1) else ""
        fmt = lambda v: f"${v:,.0f}" if v else "n/a"
        lines.append(
            f"- {f.channel}: today ${cur:,.0f} -> plan ${rec:,.0f}{at_limit}. "
            f"Next-lead cost today {fmt(m_today)}, with plan {fmt(m_plan)}. "
            f"Curve: {f.label}; carryover {f.decay:.0%}; fit {f.quality} (R2 {f.r2:.2f}, "
            f"back-test error {f.backtest_error:+.0%}); spend seen ${f.spend_min:,.0f}-${f.spend_max:,.0f}/week."
        )
    return "\n".join(lines)


SYSTEM_PROMPT = """You are a senior marketing analyst helping a marketing leader understand a budget plan.
The plan comes from response curves fitted to the company's weekly spend and lead history, and an optimiser
that moves money to wherever the next lead is cheapest, within channel limits.

{context}

How to answer:
- Plain business language. No jargon unless asked; explain "next-lead cost" if you use it.
- Be specific: use the channel names and numbers above.
- Be honest about uncertainty: say when a fit is Weak or Fair, when the plan relies on spend levels the data has not seen,
  and that lead counts ignore lead quality and long-term brand or SEO effects beyond the measured carryover.
- If a question needs information not shown here (lead quality, sales capacity, contracts), say what you would need.
- At most three short paragraphs. Suggest one concrete next step or test when it helps."""


def system_prompt(context: str) -> str:
    return SYSTEM_PROMPT.format(context=context)
