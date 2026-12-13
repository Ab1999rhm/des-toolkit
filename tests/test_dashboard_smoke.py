"""
Smoke checks for the Streamlit dashboard entrypoint and all app_pages/*.py
using Streamlit's AppTest harness.
"""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent

INTERACTIVE_PAGES = [
    "app_pages/distribution_fitting.py",
    "app_pages/time_varying_arrivals.py",
    "app_pages/warmup_detection.py",
    "app_pages/confidence_intervals.py",
    "app_pages/scenario_comparison.py",
    "app_pages/replications_calculator.py",
    "app_pages/geh_validation.py",
    "app_pages/response_surface.py",
]


def test_app_entrypoint_renders_cleanly(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=15)
    at.run()
    assert not at.exception


def test_home_page_renders_cleanly(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    at = AppTest.from_file(str(REPO_ROOT / "app_pages/home.py"), default_timeout=15)
    at.run()
    assert not at.exception
    assert len(at.title) == 1
    assert "DES Analysis Toolkit" in at.title[0].value


@pytest.mark.parametrize("rel_path", INTERACTIVE_PAGES)
def test_interactive_pages_render_and_run_defaults(monkeypatch, rel_path):
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    at = AppTest.from_file(str(REPO_ROOT / rel_path), default_timeout=20)
    at.run()
    assert not at.exception, f"{rel_path} raised an exception on initial load: {at.exception}"
    assert len(at.button) >= 1, f"{rel_path} should expose a primary run button"

    at.button[0].click().run(timeout=20)
    assert not at.exception, f"{rel_path} raised an exception after clicking run: {at.exception}"
    assert not at.error, f"{rel_path} displayed an error on default inputs: {at.error}"
