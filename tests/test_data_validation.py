
import numpy as np

from des_toolkit.utils.data_validation import validate_numeric_data


def test_valid_data():
    result = validate_numeric_data(
        [1, 2, 3, 4, 5]
    )

    assert result["is_valid"] is True
    assert result["valid_count"] == 5


def test_negative_values():
    result = validate_numeric_data(
        [1, 2, -3, 4, 5]
    )

    assert result["is_valid"] is False
    assert result["counts"]["negative"] == 1


def test_missing_values():
    result = validate_numeric_data(
        [1, 2, np.nan, 4, 5]
        
    )

    assert result["is_valid"] is False
    assert result["counts"]["missing"] == 1


def test_non_numeric_values():
    result = validate_numeric_data(
        [1, 2, "hello", 4, 5]
    )

    assert result["is_valid"] is False
    assert result["counts"]["non_numeric"] == 1


def test_insufficient_data():
    result = validate_numeric_data(
        [1, 2, 3]
    )

    assert result["is_valid"] is False
