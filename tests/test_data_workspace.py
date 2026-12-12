"""Tests for the shared dashboard data workspace and per-column validation."""

import io

import numpy as np
import pandas as pd
import pytest

from des_toolkit.dashboard import data_store as ds
from des_toolkit.utils.data_validation import is_numeric_column, validate_dataframe


class FakeUpload(io.BytesIO):
    """Mimics Streamlit's UploadedFile (name, size, seek/read)."""

    def __init__(self, name, text):
        data = text.encode("utf-8")
        super().__init__(data)
        self.name = name
        self.size = len(data)


@pytest.fixture
def state():
    return {}


def test_validate_dataframe_statuses():
    df = pd.DataFrame({
        "good": [1.0, 2.0, 3.0, 4.0, 5.0],
        "bad": [1.0, -2.0, None, 4.0, "x"],
        "label": ["a", "b", "c", "d", "e"],
    })
    report = validate_dataframe(df).set_index("Column")
    assert report.loc["good", "Status"] == "OK"
    assert report.loc["bad", "Status"] == "Issues"
    assert report.loc["bad", "Negative"] == 1
    assert report.loc["bad", "Missing"] == 1
    assert report.loc["bad", "Non-numeric"] == 1
    assert report.loc["label", "Status"] == "Not numeric"


def test_is_numeric_column():
    assert is_numeric_column([1, 2, "3"])
    assert not is_numeric_column(["a", "b", 1])
    assert not is_numeric_column([None, None])


def test_ingest_once_and_reuse(state):
    f = FakeUpload("arrivals.csv", "t\n1\n2\n3\n4\n5\n")
    name, added = ds.ingest_upload(f, state=state)
    assert added and name == "arrivals.csv"
    # Same file uploaded again (e.g. on another page) is not duplicated.
    again = FakeUpload("arrivals.csv", "t\n1\n2\n3\n4\n5\n")
    name2, added2 = ds.ingest_upload(again, state=state)
    assert name2 == name and not added2
    assert ds.list_datasets(state=state) == ["arrivals.csv"]


def test_same_name_different_content_gets_unique_name(state):
    ds.ingest_upload(FakeUpload("data.csv", "x\n1\n2\n"), state=state)
    name, added = ds.ingest_upload(FakeUpload("data.csv", "x\n1\n2\n3\n"), state=state)
    assert added and name == "data.csv (2)"


def test_empty_or_unreadable_csv_raises(state):
    with pytest.raises(ValueError):
        ds.ingest_upload(FakeUpload("empty.csv", "x\n"), state=state)


def test_column_values_drops_invalid_and_respects_negative_flag(state):
    df = pd.DataFrame({"kpi": [1.0, -2.0, np.nan, np.inf, 5.0]})
    name = ds.add_dataset("kpis", df, state=state)
    values, result = ds.column_values(name, "kpi", state=state)
    assert values.tolist() == [1.0, 5.0]
    assert result["counts"]["non_finite"] == 1

    ds.set_allow_negative(name, True, state=state)
    values, _ = ds.column_values(name, "kpi", state=state)
    assert values.tolist() == [1.0, -2.0, 5.0]
    assert ds.get_dataset(name, state=state)["report"].loc[0, "Negative"] == 1


def test_numeric_columns_and_remove(state):
    df = pd.DataFrame({"a": [1, 2], "name": ["x", "y"]})
    name = ds.add_dataset("mixed", df, state=state)
    assert ds.numeric_columns(name, state=state) == ["a"]
    ds.remove_dataset(name, state=state)
    assert ds.list_datasets(state=state) == []
