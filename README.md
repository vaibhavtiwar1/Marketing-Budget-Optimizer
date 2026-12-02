# Marketing Budget Optimizer

A prototype that answers one question for a marketing team: **how should we split next month's budget across channels to hit our lead target for the least money?** It can also answer the reverse: how to get the most leads from a fixed budget.

It learns how each channel turns spend into leads from your weekly history, then moves budget to wherever the next lead is cheapest.

Live demo: https://vaibhavtiwar1-marketing-budget-optimizer-app-srt8k5.streamlit.app/

![Plan view](docs/plan.png)

## What it does

- **Learns each channel's response curve from data.** For each channel, it tries five shapes (saturates early, S-curve, hits a ceiling, steady returns, needs a minimum) and carryover rates from 0% to 80%, then keeps the best fit by AIC.
- **Back-tests every curve** on the last 16 weeks. You can see how far to trust each channel.
- **Two goals:** hit a monthly lead target as cheaply as possible, or get the most leads from a fixed budget.
- **Compares the plan with today's mix**, scaled evenly to the same target or budget. That's the saving it reports.
- **Explains the moves.** The "cost of the next lead" chart shows the plan shifting money until an extra lead costs about the same everywhere.
- **Channel limits:** switch a channel off, set a minimum or maximum, or cap the change versus today (e.g. ±20%). By default it stays within spend levels seen in the data.
- **Scenarios:** save plans, compare their cost per lead, and export them to CSV.
- **AI advisor (optional):** a Gemini chat that answers questions about the current plan using the same numbers, and flags weak fits.

![Channel curves](docs/curves.png)

## Try it

The app opens with a sample dataset: a B2B software company with 104 weeks and five channels. The data is synthetic, generated from known curves (`sample_data.py`), so the tests can check that the fitting recovers them.

To use your own data, upload a CSV with one row per channel per week:

| week | channel | spend | leads |
|---|---|---|---|
| 2026-01-05 | Google Search | 6200 | 101 |

Each channel needs at least 26 weeks. The sidebar has a template you can download.

## How it works

| File | Role |
|---|---|
| `fitting.py` | Cleans the upload, fits the five curve shapes with carryover, runs the back-test |
| `planner.py` | Multi-start optimiser for both goals, channel limits, next-lead cost, today's-mix comparison |
| `charts.py` | Plotly figures |
| `advisor.py` | Builds the plan context and prompt for Gemini |
| `app.py` | Streamlit interface |

The curves aren't convex (S-curves and thresholds), so the optimiser runs SLSQP from many starting points. Tests check the result against a global optimiser (`differential_evolution`).

## Limits

- It counts leads, not lead quality or revenue.
- Each channel is modelled on its own. Overlap between channels and seasonality aren't modelled, and long-term brand or SEO effects beyond the measured carryover aren't captured.
- Plans that go past the spend levels seen in the data are extrapolations. The curves show those parts as dotted lines.
- It's a planning aid. Use it to choose what to test, then check against real results. A full marketing mix model (e.g. PyMC-Marketing, Meridian, Robyn) is the next step up.

## Run locally

```bash
pip install -r requirements-dev.txt
streamlit run app.py
pytest
```

To turn on the advisor, add `GEMINI_API_KEY` to `.streamlit/secrets.toml` or your Streamlit Cloud secrets. You can also set `GEMINI_MODEL` (default `gemini-2.5-flash`).
