"""Verify CSV ingestion succeeds on real input and fails with a clear error.

These tests use temporary files for the success and failure paths, then check
the shared sample extract for the quality problems planted in that file.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from data_pipeline.csv_ingestion import IngestionError, ingest_csv


SAMPLE_SALES = Path(__file__).resolve().parents[1] / "data" / "sample_sales.csv"


def test_valid_csv_keeps_every_row_and_reports_quality(tmp_path: Path) -> None:
    """A readable CSV is ingested whole, including blank cells and a copy."""

    source = tmp_path / "orders.csv"
    original = (
        "order_id,region,amount\n"
        "1,North,10.00\n"
        "2,South,\n"
        "1,North,10.00\n"
    )
    source.write_text(original, encoding="utf-8")

    result = ingest_csv(source)

    assert source.read_text(encoding="utf-8") == original
    assert result.report.file_name == "orders.csv"
    assert result.report.row_count == 3
    assert result.report.column_count == 3
    assert result.report.columns == ["order_id", "region", "amount"]
    assert result.report.missing_column_positions == []
    assert result.report.duplicate_column_names == []
    assert result.report.duplicate_row_count == 1
    assert list(result.dataframe["amount"]) == ["10.00", "", "10.00"]
    assert len(result.dataframe) == result.report.row_count

    missing_by_column = {
        entry["column"]: entry["missing_count"]
        for entry in result.report.missing_values_per_column
    }
    assert missing_by_column == {"order_id": 0, "region": 0, "amount": 1}

    types_by_column = {
        entry["column"]: entry["data_type"] for entry in result.report.data_types
    }
    assert types_by_column["order_id"] == "integer"
    assert types_by_column["region"] == "string"
    assert types_by_column["amount"] == "float"


def test_header_only_csv_has_zero_rows(tmp_path: Path) -> None:
    """A header without data rows is a valid, empty extract — not a bad file."""

    source = tmp_path / "header_only.csv"
    source.write_text("order_id,region\n", encoding="utf-8")

    result = ingest_csv(source)

    assert result.report.row_count == 0
    assert result.report.column_count == 2
    assert result.report.duplicate_row_count == 0
    assert result.dataframe.empty


def test_missing_and_duplicate_column_names_are_detected(tmp_path: Path) -> None:
    """Header problems are reported, and the two values in the row are kept."""

    source = tmp_path / "headers.csv"
    source.write_text("order_id,region,region,\n10,North,South,note\n", encoding="utf-8")

    result = ingest_csv(source)

    assert result.report.row_count == 1
    assert result.report.column_count == 4
    assert result.report.missing_column_positions == [4]
    assert result.report.duplicate_column_names == ["region"]
    assert result.dataframe.iloc[0].tolist() == ["10", "North", "South", "note"]


def test_quoted_comma_stays_inside_the_field(tmp_path: Path) -> None:
    """A comma inside quotes is part of the product name, not a new column."""

    source = tmp_path / "quoted.csv"
    source.write_text('sku,product\nA1,"Desk, Standing"\n', encoding="utf-8")

    result = ingest_csv(source)

    assert result.report.column_count == 2
    assert result.dataframe.iloc[0].tolist() == ["A1", "Desk, Standing"]


def test_empty_file_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "empty.csv"
    source.write_text("", encoding="utf-8")

    with pytest.raises(IngestionError, match="empty"):
        ingest_csv(source)


def test_whitespace_only_file_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "blank.csv"
    source.write_text("  \n\t\n", encoding="utf-8")

    with pytest.raises(IngestionError, match="empty"):
        ingest_csv(source)


def test_missing_file_is_rejected(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.csv"

    with pytest.raises(IngestionError, match="File not found"):
        ingest_csv(missing)


def test_binary_file_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "binary.csv"
    source.write_bytes(b"order_id,amount\n1,10\x00\xff")

    with pytest.raises(IngestionError, match="not a valid CSV"):
        ingest_csv(source)


def test_broken_quotes_are_rejected(tmp_path: Path) -> None:
    source = tmp_path / "broken.csv"
    source.write_text('order_id,note\n1,"unterminated\n', encoding="utf-8")

    with pytest.raises(IngestionError, match="not a valid CSV"):
        ingest_csv(source)


def test_sample_sales_preserves_planted_quality_problems() -> None:
    """The sample extract loads completely and the planted issues are visible."""

    result = ingest_csv(SAMPLE_SALES)
    report = result.report

    assert report.row_count == 11
    assert report.column_count == 11
    assert len(result.dataframe) == 11
    assert report.missing_column_positions == [11]
    assert report.duplicate_column_names == ["sales_rep"]
    assert report.duplicate_row_count == 1

    # Column positions are fixed by the sample header. iloc avoids the
    # duplicate sales_rep name, which is not a unique label.
    assert result.dataframe.iloc[0, 3] == "Ergonomic Chair, Large"
    assert result.dataframe.iloc[9, 5] == "five"
    assert result.dataframe.iloc[:, 0].tolist().count("1002") == 2

    missing_by_position = {
        entry["position"]: entry["missing_count"]
        for entry in report.missing_values_per_column
    }
    assert missing_by_position[3] == 1  # region
    assert missing_by_position[5] == 1  # quantity
    assert missing_by_position[6] == 0  # unit_price still holds the word "five"
    assert missing_by_position[7] == 2  # discount_pct
    assert missing_by_position[8] == 1  # customer_email
    assert missing_by_position[11] == 11  # unnamed column is entirely blank

    types_by_position = {
        entry["position"]: entry["data_type"] for entry in report.data_types
    }
    assert types_by_position[1] == "integer"
    assert types_by_position[2] == "date"
    assert types_by_position[5] == "integer"
    assert types_by_position[6] == "mixed"
    assert types_by_position[7] == "float"
    assert types_by_position[11] == "empty"
