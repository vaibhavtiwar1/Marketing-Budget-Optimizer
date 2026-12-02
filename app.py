"""Marketing Budget Optimizer: Streamlit prototype.

Learns how each channel turns spend into leads from weekly history, then
recommends the monthly split that hits a lead target for the least money
(or gets the most leads from a fixed budget).
"""

import hashlib
import logging

import numpy as np
import pandas as pd
import streamlit as st

import charts
from advisor import DEFAULT_MODEL, plan_context, system_prompt
from fitting import WEEKS_PER_MONTH, ChannelFit, clean_history, fit_all
from planner import (
    Rule,
    current_monthly,
    make_plan,
    marginal_cpl,
    scaled_current_for_budget,
    scaled_current_for_target,
)
from sample_data import make_sample_data

logger = logging.getLogger(__name__)

st.set_page_config(page_title="Budget Optimizer", page_icon=":material/donut_small:", layout="wide")

st.markdown(
    """
    <style>
    [data-testid="stDecoration"] { display: none; }
    .block-container { padding-top: 2.5rem; padding-bottom: 4rem; max-width: 1240px; }
    .eyebrow { font-family: "IBM Plex Mono", monospace; font-size: 0.8rem; color: #8F8B84; margin-bottom: 0.5rem; }
    .lede { color: #A9A49B; font-size: 1.05rem; max-width: 44rem; margin-top: -0.5rem; }
    .answer { font-size: 1.5rem; line-height: 1.45; max-width: 52rem; margin: 1.5rem 0 1rem; color: #E9E6DF; }
    .answer .accent { color: #F28C38; font-weight: 600; }
    .answer .quiet { color: #A9A49B; }
    .stats { display: flex; gap: 3rem; margin: 0 0 2rem; padding-top: 1rem; border-top: 1px solid #2E2D2A; }
    .stats .k { color: #8F8B84; font-size: 0.85rem; }
    .stats .v { font-family: "IBM Plex Mono", monospace; font-size: 1.5rem; color: #E9E6DF; margin: 0.25rem 0; }
    .stats .n { color: #8F8B84; font-size: 0.85rem; }
    .fact { display: grid; grid-template-columns: 7.5rem 1fr; gap: 0.25rem 1rem; font-size: 0.95rem; }
    .fact .k { color: #8F8B84; font-family: "IBM Plex Mono", monospace; font-size: 0.8rem; padding-top: 0.15rem; }
    .fact .v { color: #E9E6DF; }
    .fact .v small { color: #8F8B84; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def money(v: float) -> str:
    return f"${v:,.0f}"


def money_k(v: float) -> str:
    return f"${v / 1000:,.1f}K" if abs(v) >= 1000 else f"${v:,.0f}"


def md(s: str) -> str:
    """Escape dollar signs so Streamlit markdown doesn't treat them as maths."""
    return s.replace("$", "\\$")


@st.cache_data(show_spinner=False)
def load_sample() -> pd.DataFrame:
    return make_sample_data()


@st.cache_data(show_spinner="Learning how each channel responds to spend...")
def learn(history: pd.DataFrame) -> list[ChannelFit]:
    return fit_all(history)


@st.cache_data(show_spinner=False)
def plan_for(fits: tuple, rules: tuple, goal: str, value: float):
    return make_plan(list(fits), dict(rules), goal, value)


# ------------------------------------------------------------------
# Sidebar: data
# ------------------------------------------------------------------
st.sidebar.markdown("### Data")
source = st.sidebar.radio(
    "Data source", ["Sample: B2B software, 2 years", "Upload your weekly history"], label_visibility="collapsed"
)
sample = load_sample()
if source.startswith("Sample"):
    raw = sample
    data_label = "Sample data: B2B software company, 104 weeks, 5 channels"
else:
    st.sidebar.caption("CSV with one row per channel per week: `week`, `channel`, `spend`, `leads`.")
    upload = st.sidebar.file_uploader("Weekly history (CSV)", type=["csv"], label_visibility="collapsed")
    st.sidebar.download_button(
        "Download a template", sample.to_csv(index=False), "weekly_history_template.csv", "text/csv"
    )
    if upload is None:
        st.markdown('<div class="eyebrow">Budget optimizer</div>', unsafe_allow_html=True)
        st.markdown("# Upload your weekly history to start")
        st.markdown(
            "One row per channel per week with spend and leads. Two years is ideal; at least six months "
            "per channel is needed. The template in the sidebar shows the format."
        )
        st.stop()
    try:
        raw = pd.read_csv(upload)
    except Exception:
        st.error("That file couldn't be read as a CSV.")
        st.stop()
    data_label = f"Your data: {upload.name}"

check = clean_history(raw)
for w in check.warnings:
    st.sidebar.warning(w)
if check.errors:
    for e in check.errors:
        st.error(e)
    st.stop()

history = check.data
fits = learn(history)
names = [f.channel for f in fits]
today_spend = sum(current_monthly(f) for f in fits)
today_leads = sum(f.monthly_leads(current_monthly(f)) for f in fits)
data_key = hashlib.md5(pd.util.hash_pandas_object(history).values.tobytes()).hexdigest()[:8]

# ------------------------------------------------------------------
# Sidebar: goal and channel limits
# ------------------------------------------------------------------
st.sidebar.markdown("### Goal")
goal_label = st.sidebar.radio("Goal", ["Hit a lead target", "Spend a fixed budget"], label_visibility="collapsed")
goal = "target" if goal_label.startswith("Hit") else "budget"
if goal == "target":
    value = st.sidebar.number_input(
        "Leads per month", min_value=10, step=50, value=int(50 * round(today_leads * 1.05 / 50)), key=f"t_{data_key}"
    )
else:
    value = st.sidebar.number_input(
        "Monthly budget ($)", min_value=1000, step=1000, value=int(1000 * round(today_spend / 1000)), key=f"b_{data_key}"
    )
st.sidebar.caption(md(f"Today: about {money(today_spend)} a month for {today_leads:,.0f} leads (last 8 weeks)."))

st.sidebar.markdown("### Channel limits")
st.sidebar.caption("By default each channel stays within the highest weekly spend seen in your data.")
rules = {}
change_options = {"No cap": None, "±10%": 0.1, "±20%": 0.2, "±30%": 0.3, "±50%": 0.5}
for f in fits:
    default_max = f.spend_max * WEEKS_PER_MONTH
    with st.sidebar.expander(f.channel):
        include = st.toggle("Include", value=True, key=f"inc_{data_key}_{f.channel}")
        c1, c2 = st.columns(2)
        lo = c1.number_input("Min $/mo", min_value=0, value=0, step=500, key=f"lo_{data_key}_{f.channel}",
                             disabled=not include)
        hi = c2.number_input("Max $/mo", min_value=0, value=int(round(default_max, -2)), step=500,
                             key=f"hi_{data_key}_{f.channel}", disabled=not include)
        cap = st.selectbox("Change vs today", list(change_options), key=f"cap_{data_key}_{f.channel}",
                           disabled=not include)
        rules[f.channel] = Rule(include=include, min_month=float(lo), max_month=float(hi), max_change=change_options[cap])

plan = plan_for(tuple(fits), tuple(sorted(rules.items())), goal, float(value))

# ------------------------------------------------------------------
# Header and answer
# ------------------------------------------------------------------
st.markdown(f'<div class="eyebrow">Budget optimizer · {data_label}</div>', unsafe_allow_html=True)
if goal == "target":
    st.markdown("# Find the cheapest channel mix for your lead target")
else:
    st.markdown("# Get the most leads from your budget")
st.markdown(
    '<p class="lede">It learns how each channel turns spend into leads from your weekly history, '
    "then moves budget to wherever the next lead is cheapest.</p>",
    unsafe_allow_html=True,
)

if plan.reason == "bad_limits":
    st.error(f"The minimum is above the maximum for: {plan.detail}. Adjust the channel limits in the sidebar.")
    st.stop()
if plan.reason == "unreachable":
    st.warning(
        md(f"Within your channel limits, this mix tops out at about **{plan.detail} leads a month**. "
           "Lower the target, or raise the maximum on channels with room to grow.")
    )
    st.stop()
if plan.reason == "budget_too_low":
    st.warning(md(f"Your channel minimums already add up to ${plan.detail} a month. Raise the budget or lower a minimum."))
    st.stop()
if not plan.ok:
    st.error("The optimiser couldn't find a plan for these settings. Try loosening the channel limits.")
    st.stop()

if goal == "target":
    baseline = scaled_current_for_target(fits, value)
    goal_text = f"reach {value:,.0f} leads a month as cheaply as possible"
    if baseline is None:
        compare = "Today's mix couldn't reach this target by scaling up evenly."
        baseline_text = compare
    elif baseline - plan.total_spend > 0.01 * baseline:
        saved = baseline - plan.total_spend
        compare = (f"Scaling today's mix to the same target would cost {money(baseline)}, "
                   f"so the plan saves {money(saved)} a month ({saved / baseline:.0%}).")
        baseline_text = f"today's mix scaled to the target would cost ${baseline:,.0f}/month"
    else:
        compare = "Today's mix is already close to the best split for this target."
        baseline_text = compare
    answer = (f"To reach <b>{value:,.0f} leads a month</b>, spend "
              f'<span class="accent">{money(plan.total_spend)}</span>. <span class="quiet">{compare}</span>')
else:
    budget_used = plan.total_spend
    baseline = scaled_current_for_budget(fits, budget_used)
    goal_text = f"get the most leads from ${budget_used:,.0f} a month"
    gain = plan.total_leads - baseline
    compare = (f"That's {gain:,.0f} more than today's mix at the same budget (+{gain / baseline:.0%})."
               if gain > 0.01 * baseline else "Today's mix is already close to the best split for this budget.")
    baseline_text = f"today's mix at the same budget would get {baseline:,.0f} leads/month"
    answer = (f"With <b>{money(budget_used)} a month</b>, the plan gets "
              f'<span class="accent">{plan.total_leads:,.0f} leads</span>. <span class="quiet">{compare}</span>')

st.markdown(f'<div class="answer">{answer.replace("$", "&#36;")}</div>', unsafe_allow_html=True)
if plan.reason == "budget_capped":
    st.info(md(f"Only ${plan.detail} of the budget can be placed within your channel limits. "
               "Raise a channel's maximum to use the rest."))

d_spend = plan.total_spend - today_spend
today_cpl = today_spend / today_leads
moved = float(np.abs(plan.budgets - plan.current).sum()) / 2
if goal == "target":
    first = ("Monthly budget", money(plan.total_spend), f"{'down' if d_spend < 0 else 'up'} {money(abs(d_spend))} from today")
else:
    d_leads = plan.total_leads - today_leads
    first = ("Leads per month", f"{plan.total_leads:,.0f}", f"{'up' if d_leads >= 0 else 'down'} {abs(d_leads):,.0f} from today")
stats = [
    first,
    ("Cost per lead", f"${plan.cpl:,.2f}", f"${today_cpl:,.2f} today"),
    ("Budget moved", money(moved), f"{moved / max(today_spend, 1):.0%} of today's spend changes channel"),
]
cells = "".join(f'<div><div class="k">{k}</div><div class="v">{v}</div><div class="n">{n}</div></div>' for k, v, n in stats)
st.markdown(f'<div class="stats">{cells.replace("$", "&#36;")}</div>', unsafe_allow_html=True)

st.write("")
tab_plan, tab_curves, tab_scen, tab_ai = st.tabs(["Plan", "Channel curves", "Scenarios", "Advisor"])

# ------------------------------------------------------------------
# Plan tab
# ------------------------------------------------------------------
with tab_plan:
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.markdown("#### Where the budget moves")
        st.plotly_chart(charts.budget_shift(plan), width="stretch", config={"displayModeBar": False})
    with right:
        st.markdown("#### Cost of the next lead")
        st.plotly_chart(charts.next_lead_cost(plan, fits), width="stretch", config={"displayModeBar": False})
        st.caption("The plan shifts money until an extra lead costs about the same in every channel. "
                   "A channel held by a limit can't fully catch up.")

    st.markdown("#### Why it moved")
    active = [marginal_cpl(f, b) for f, b, lo_, hi_ in zip(fits, plan.budgets, plan.lo, plan.hi)
              if b > lo_ + 1 and b < hi_ - 1]
    settle = float(np.median([m for m in active if m])) if any(active) else None
    order = np.argsort(-np.abs(plan.budgets - plan.current))
    lines = []
    for i in order[:4]:
        f, cur, rec = fits[i], plan.current[i], plan.budgets[i]
        delta = rec - cur
        if abs(delta) < 0.02 * max(cur, 1):
            continue
        m_now = marginal_cpl(f, cur) if cur > 0 else None
        verb = "up" if delta > 0 else "down"
        line = f"**{f.channel}** {verb} {money_k(abs(delta))} a month, to {money_k(rec)}."
        if not rules[f.channel].include:
            line += " Excluded in your channel limits."
        elif m_now and settle:
            cmp = "cheaper" if m_now < settle else "more expensive"
            line += f" At today's spend its next lead costs {money(m_now)}, {cmp} than the ~{money(settle)} the plan settles on."
        if rules[f.channel].include and rec >= plan.hi[i] - 1:
            line += " Held at its maximum; it would take more if the limit allowed."
        elif rules[f.channel].include and plan.lo[i] > 0 and rec <= plan.lo[i] + 1:
            line += " Held at its minimum."
        lines.append("- " + line)
    st.markdown(md("\n".join(lines)) if lines else "The plan keeps today's split.")

    plan_df = pd.DataFrame({
        "Channel": names,
        "Today ($/mo)": plan.current.round(0),
        "Recommended ($/mo)": plan.budgets.round(0),
        "Change ($/mo)": (plan.budgets - plan.current).round(0),
        "Leads/mo today": plan.current_leads.round(0),
        "Leads/mo with plan": plan.leads.round(0),
        "Next-lead cost with plan ($)": [round(marginal_cpl(f, b), 2) if b > 0 and marginal_cpl(f, b) else None
                                         for f, b in zip(fits, plan.budgets)],
    })
    with st.expander("Plan details"):
        st.dataframe(plan_df, hide_index=True, width="stretch", column_config={
            c: st.column_config.NumberColumn(c.replace(" ($/mo)", "").replace(" ($)", ""),
                                             format="$%.2f" if "Next-lead" in c else "dollar")
            for c in plan_df.columns if "$" in c})
    st.download_button("Download plan (CSV)", plan_df.to_csv(index=False), "budget_plan.csv", "text/csv")

# ------------------------------------------------------------------
# Channel curves tab
# ------------------------------------------------------------------
with tab_curves:
    pick_col, _ = st.columns([1, 2])
    pick = pick_col.selectbox("Channel", names, label_visibility="collapsed")
    i = names.index(pick)
    f = fits[i]
    ch_hist = history[history["channel"] == pick].sort_values("week")
    left, right = st.columns([1.6, 1], gap="large")
    with left:
        st.plotly_chart(
            charts.response_curve(f, ch_hist["spend"].to_numpy(), ch_hist["leads"].to_numpy(),
                                  plan.current[i] / WEEKS_PER_MONTH, plan.budgets[i] / WEEKS_PER_MONTH),
            width="stretch", config={"displayModeBar": False},
        )
    with right:
        also = f"<small>Also plausible: {', '.join(f.alternates)}</small>" if f.alternates else ""
        carry = ("None. Leads arrive in the same week as the spend." if f.decay == 0
                 else f"{f.decay:.0%} of a week's effect carries into the next week.")
        facts = [
            ("Shape", f"{f.label}<br><small>{f.describe}</small><br>{also}"),
            ("Carryover", carry),
            ("Fit", f"{f.quality} <small>R² {f.r2:.2f} across {f.n_weeks} weeks</small>"),
            ("Back-test", f"Last 16 weeks: predicted {f.backtest_pred:,.0f} leads, actual {f.backtest_actual:,.0f} "
                          f"<small>({f.backtest_error:+.1%})</small>"),
            ("Spend seen", f"{money(f.spend_min)} to {money(f.spend_max)} a week"),
        ]
        html = "".join(f'<div class="k">{k}</div><div class="v">{v}</div>' for k, v in facts)
        st.markdown(f'<div class="fact">{html.replace("$", "&#36;")}</div>', unsafe_allow_html=True)
        st.write("")
        st.caption("Dots are past weeks. The dotted part of the curve is beyond any spend in your data, "
                   "so treat it as a guess.")

    with st.expander("All channels at a glance"):
        st.dataframe(pd.DataFrame({
            "Channel": names,
            "Shape": [x.label for x in fits],
            "Fit": [x.quality for x in fits],
            "R²": [round(x.r2, 2) for x in fits],
            "Back-test error": [f"{x.backtest_error:+.1%}" for x in fits],
            "Carryover": [f"{x.decay:.0%}" for x in fits],
        }), hide_index=True, width="stretch")

# ------------------------------------------------------------------
# Scenarios
# ------------------------------------------------------------------
if "scenarios" not in st.session_state:
    st.session_state.scenarios = []

st.sidebar.markdown("### Save this plan")
scen_name = st.sidebar.text_input("Scenario name", value=f"Scenario {len(st.session_state.scenarios) + 1}",
                                  label_visibility="collapsed")
if st.sidebar.button("Save scenario", type="primary", width="stretch"):
    row = {"Scenario": scen_name.strip() or f"Scenario {len(st.session_state.scenarios) + 1}",
           "Goal": goal_text, "Budget ($/mo)": round(plan.total_spend), "Leads/mo": round(plan.total_leads),
           "Cost per lead ($)": round(plan.cpl, 2)}
    row.update({f"{n} ($/mo)": round(b) for n, b in zip(names, plan.budgets)})
    st.session_state.scenarios = [s for s in st.session_state.scenarios if s["Scenario"] != row["Scenario"]] + [row]
    st.toast(f"Saved “{row['Scenario']}”")
    st.rerun()

with tab_scen:
    scen = st.session_state.scenarios
    if not scen:
        st.markdown("No scenarios yet. Set a goal and limits, then use **Save scenario** in the sidebar. "
                    "Save a few (for example, a cautious ±20% cap versus no cap) to compare them here.")
    else:
        sdf = pd.DataFrame(scen)
        st.markdown("#### Cost per lead by scenario")
        st.plotly_chart(charts.scenario_cpl(sdf["Scenario"], sdf["Cost per lead ($)"]), width="stretch",
                        config={"displayModeBar": False})
        money_cols = {c: st.column_config.NumberColumn(c.replace(" ($/mo)", ""), format="dollar")
                      for c in sdf.columns if c.endswith("($/mo)")}
        money_cols["Cost per lead ($)"] = st.column_config.NumberColumn("Cost per lead", format="$%.2f")
        money_cols["Leads/mo"] = st.column_config.NumberColumn("Leads/mo", format="localized")
        st.dataframe(sdf, hide_index=True, width="stretch", column_config=money_cols)
        c1, c2, _ = st.columns([1, 1, 3])
        c1.download_button("Download scenarios (CSV)", sdf.to_csv(index=False), "scenarios.csv", "text/csv")
        if c2.button("Clear scenarios"):
            st.session_state.scenarios = []
            st.rerun()

# ------------------------------------------------------------------
# Advisor
# ------------------------------------------------------------------
with tab_ai:
    try:
        api_key = st.secrets.get("GEMINI_API_KEY", "")
        model = st.secrets.get("GEMINI_MODEL", DEFAULT_MODEL)
    except Exception:
        api_key, model = "", DEFAULT_MODEL

    context = plan_context(plan, fits, goal_text, baseline_text)
    signature = hashlib.md5(context.encode()).hexdigest()
    if st.session_state.get("chat_sig") != signature:
        had_chat = bool(st.session_state.get("messages"))
        st.session_state.chat_sig = signature
        st.session_state.messages = []
        if had_chat:
            st.caption("The plan changed, so the conversation was reset.")

    if not api_key:
        st.markdown("The advisor explains this plan in plain language and answers questions about it, "
                    "using the same numbers you see on the other tabs.")
        st.caption("It's switched off here because no `GEMINI_API_KEY` is set. Add one to "
                   "`.streamlit/secrets.toml` or your Streamlit Cloud secrets to turn it on.")
    else:
        from google import genai
        from google.genai import types

        if not st.session_state.messages:
            st.caption("Ask about this plan. For example: Why cut Content & SEO? What if LinkedIn can't scale? "
                       "How confident should I be?")
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(md(msg["content"]))

        if prompt := st.chat_input("Ask about this plan"):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(md(prompt))
            contents = [types.Content(role="user" if m["role"] == "user" else "model",
                                      parts=[types.Part.from_text(text=m["content"])])
                        for m in st.session_state.messages]
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        client = genai.Client(api_key=api_key)
                        resp = client.models.generate_content(
                            model=model, contents=contents,
                            config=types.GenerateContentConfig(system_instruction=system_prompt(context), temperature=0.4),
                        )
                        reply = resp.text or "I couldn't produce an answer to that. Try rephrasing."
                    except Exception:
                        logger.exception("Gemini request failed")
                        reply = "The advisor couldn't be reached just now. Please try again in a moment."
                st.markdown(md(reply))
            st.session_state.messages.append({"role": "assistant", "content": reply})

# ------------------------------------------------------------------
# Method
# ------------------------------------------------------------------
st.write("")
with st.expander("How it works, and what it can't tell you"):
    st.markdown(md(
        "**1. Learn each channel's curve.** For every channel the app tries five shapes (saturates early, S-curve, "
        "hits a ceiling, steady returns, needs a minimum) and carryover rates from 0% to 80%, and keeps the best fit "
        "by AIC. The last 16 weeks are held back to check the forecast.\n\n"
        "**2. Optimise.** Starting from many different splits, it finds the cheapest monthly plan that reaches "
        "the target (or the most leads for the budget) within your channel limits. At the best split, the next lead "
        "costs about the same in every channel that isn't held by a limit.\n\n"
        "**3. Compare with today.** Today means the average of the last 8 weeks. The comparison scales today's mix up or "
        "down evenly to the same target or budget.\n\n"
        "**Limits.** It counts leads, not lead quality or revenue. Each channel is modelled on its own, so overlap "
        "between channels, seasonality and long-term brand or SEO effects beyond the measured carryover are not "
        "captured. Plans that go past the spend levels in your data are guesses. Use the plan to decide what to test, "
        "then check it against real results."
    ))
