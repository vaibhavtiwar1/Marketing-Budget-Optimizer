"""Headless smoke tests that run the real Streamlit script."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def start():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    return at


def html(at) -> str:
    return "\n".join(m.value for m in at.markdown)


def test_target_mode_gives_a_plain_answer():
    at = start()
    assert not at.exception and not at.error
    text = html(at)
    assert "To reach <b>1,200 leads a month</b>" in text
    assert "saves" in text
    assert "Why it moved" in text
    assert "switched off here because no `GEMINI_API_KEY`" in "\n".join(c.value for c in at.caption)


def test_budget_mode():
    at = start()
    at.sidebar.radio[1].set_value("Spend a fixed budget").run()
    assert not at.exception
    assert "the plan gets" in html(at)


def test_unreachable_target_explains_the_ceiling():
    at = start()
    at.sidebar.number_input[0].set_value(9000).run()
    assert not at.exception
    assert any("tops out" in w.value for w in at.warning)


def test_saving_scenarios():
    at = start()
    at.sidebar.button[0].click().run()
    at.sidebar.radio[1].set_value("Spend a fixed budget").run()
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert len(at.session_state.scenarios) == 2
    assert len(at.dataframe) >= 2
