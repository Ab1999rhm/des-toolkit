"""Smoke tests: every dashboard page renders without errors, with and without uploaded data."""

from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from des_toolkit.dashboard import data_store as ds  # noqa: E402

PAGES = sorted(str(p) for p in (Path(__file__).parent.parent / "app_pages").glob("*.py"))


def _preloaded_state():
    state = {}
    ds.add_dataset(
        "sample.csv",
        pd.DataFrame({"a": [1.2, 3.4, 0.8, 2.1, 5.3, 1.9, 2.2, 4.0, 0.7, 3.3, -1.0], "b": list(range(11))}),
        state=state,
    )
    return state


@pytest.mark.parametrize("page", PAGES, ids=lambda p: Path(p).stem)
@pytest.mark.parametrize("preload", [False, True], ids=["empty", "with_data"])
def test_page_renders(page, preload):
    at = AppTest.from_file(page, default_timeout=30)
    if preload:
        for k, v in _preloaded_state().items():
            at.session_state[k] = v
    at.run()
    assert not at.exception, at.exception
