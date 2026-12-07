
import pandas as pd
import pytest

from data_pipeline.data_cleaning import clean_data


def test_standardises_column_names():
    df = pd.DataFrame({"Customer Name": [" Ravi "]})

    cleaned, report = clean_data(df)

    assert "customer_name" in cleaned.columns
    assert cleaned.loc[0, "customer_name"] == "Ravi"


def test_removes_duplicate_rows():
    df = pd.DataFrame({
        "id": [1, 1, 2],
        "name": ["A", "A", "B"],
    })

    cleaned, report = clean_data(df)

    assert len(cleaned) == 2
    assert report["duplicate_rows_removed"] == 1


def test_trims_whitespace():
    df = pd.DataFrame({"name": [" Ravi ", " Priya "]})

    cleaned, report = clean_data(df)

    assert cleaned["name"].tolist() == ["Ravi", "Priya"]


def test_converts_numeric_columns():
    df = pd.DataFrame({"amount": ["100", "200", "300"]})

    cleaned, report = clean_data(
        df,
        numeric_columns=["amount"],
    )

    assert pd.api.types.is_numeric_dtype(cleaned["amount"])
    assert cleaned["amount"].tolist() == [100, 200, 300]


def test_reports_invalid_numeric_values():
    df = pd.DataFrame({"amount": ["100", "five", "300"]})

    cleaned, report = clean_data(
        df,
        numeric_columns=["amount"],
    )

    assert pd.isna(cleaned.loc[1, "amount"])
    assert report["invalid_numeric_values"]["amount"] == ["five"]


def test_preserves_original_dataframe():
    df = pd.DataFrame({
        "Customer Name": [" Ravi "],
        "Amount": ["100"],
    })

    original = df.copy(deep=True)

    cleaned, report = clean_data(
        df,
        numeric_columns=["amount"],
    )

    pd.testing.assert_frame_equal(df, original)


def test_reports_missing_values():
    df = pd.DataFrame({
        "name": ["Ravi", None, "Priya"],
    })

    cleaned, report = clean_data(df)

    assert report["missing_values_before"]["name"] == 1
    assert report["missing_values_after"]["name"] == 1


def test_fills_missing_values_when_configured():
    df = pd.DataFrame({"age": [20, None, 30]})

    cleaned, report = clean_data(
        df,
        missing_strategies={"age": "fill"},
        fill_values={"age": 25},
    )

    assert cleaned["age"].tolist() == [20.0, 25.0, 30.0]


def test_drops_rows_when_configured():
    df = pd.DataFrame({
        "name": ["Ravi", None, "Priya"],
    })

    cleaned, report = clean_data(
        df,
        missing_strategies={"name": "drop"},
    )

    assert len(cleaned) == 2


def test_does_not_modify_original_dataframe():
    df = pd.DataFrame({"name": [" Ravi ", "Ravi "]})

    original = df.copy(deep=True)

    clean_data(df)

    pd.testing.assert_frame_equal(df, original)


def test_rejects_non_dataframe_input():
    with pytest.raises(TypeError):
        clean_data([1, 2, 3])


def test_rejects_missing_fill_value():
    df = pd.DataFrame({"age": [20, None]})

    with pytest.raises(ValueError):
        clean_data(
            df,
            missing_strategies={"age": "fill"},
        )


def test_rejects_duplicate_normalised_column_names():
    df = pd.DataFrame({
        "Customer Name": ["Ravi"],
        "customer_name": ["Priya"],
    })

    with pytest.raises(ValueError):
        clean_data(df)
