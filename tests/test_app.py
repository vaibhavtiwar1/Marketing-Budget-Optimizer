"""Headless smoke tests that run the real Streamlit script."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def run(target=None):
    # Table-cleaning rules (duplicates, blank rows) are covered in test_engine.py,
    # because AppTest cannot edit st.data_editor cells.
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    if target is not None:
        at.sidebar.number_input[0].set_value(target).run()
    return at


def test_default_run_shows_plan_without_api_key():
    at = run()
    assert not at.exception
    assert not at.error
    values = {m.label: m.value for m in at.metric}
    assert values["Blended CAC"].startswith("$") and not values["Blended CAC"].endswith("K")
    assert float(values["Blended CAC"].strip("$").replace(",", "")) > 1  # real currency, not "$0.01"
    assert any("GEMINI_API_KEY" in i.value for i in at.info)


def test_unreachable_target_shows_boundary_message():
    at = run(target=10000)
    assert not at.exception
    assert any("Boundary" in e.value for e in at.error)


def test_fixed_cost_above_past_spend_is_blocked():
    at = run()
    at.sidebar.toggle[0].set_value(True).run()
    fixed = [n for n in at.sidebar.number_input if n.key == "fix_HubSpot Email Blast"][0]
    fixed.set_value(2.0).run()
    assert not at.exception
    assert any("must be lower than past spend" in e.value for e in at.error)
