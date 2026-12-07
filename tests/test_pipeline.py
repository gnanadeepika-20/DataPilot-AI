from data_pipeline.database import read_table
import pandas as pd

from data_pipeline.pipeline import run_pipeline


def test_pipeline_ingests_cleans_and_saves_data(tmp_path):
    csv_path = tmp_path / "sales.csv"
    db_path = tmp_path / "sales.db"

    csv_path.write_text(
        "order_id,amount,region\n"
        "1,100,South\n"
        "2,200,North\n"
        "2,200,North\n"
        "3,five,\n",
        encoding="utf-8",
    )

    result = run_pipeline(
        csv_path=csv_path,
        db_path=db_path,
        table_name="sales",
        numeric_columns=["amount"],
    )

    assert result.status == "success"

    assert result.ingestion_report.row_count == 4

    assert result.cleaning_report["duplicate_rows_removed"] == 1

    assert result.cleaning_report["invalid_numeric_values"] == {
        "amount": ["five"]
    }

    assert result.database_report["total_rows"] == 3

    assert result.verification_report["row_count_matches"] is True
    assert result.verification_report["columns_match"] is True


def test_pipeline_does_not_modify_original_csv(tmp_path):
    csv_path = tmp_path / "sales.csv"
    db_path = tmp_path / "sales.db"

    original_content = (
        "id,amount,region\n"
        "1,100,South\n"
        "2,200,\n"
    )

    csv_path.write_text(original_content, encoding="utf-8")

    run_pipeline(
        csv_path=csv_path,
        db_path=db_path,
        table_name="sales",
        numeric_columns=["amount"],
    )

    assert csv_path.read_text(encoding="utf-8") == original_content


def test_pipeline_can_fill_missing_values(tmp_path):
    csv_path = tmp_path / "sales.csv"
    db_path = tmp_path / "sales.db"

    csv_path.write_text(
        "id,region\n"
        "1,South\n"
        "2,\n",
        encoding="utf-8",
    )

    result = run_pipeline(
        csv_path=csv_path,
        db_path=db_path,
        table_name="sales",
        missing_strategies={"region": "fill"},
        fill_values={"region": "Unknown"},
    )

    stored_data = read_table("sales", db_path)

    assert result.status == "success"
    assert stored_data.loc[1, "region"] == "Unknown"


def test_pipeline_reports_missing_cells(tmp_path):
    csv_path = tmp_path / "sales.csv"
    db_path = tmp_path / "sales.db"

    csv_path.write_text(
        "id,region\n"
        "1,South\n"
        "2,\n",
        encoding="utf-8",
    )

    result = run_pipeline(
        csv_path=csv_path,
        db_path=db_path,
        table_name="sales",
    )

    assert result.cleaning_report["missing_values_before"]["region"] == 1
    assert result.cleaning_report["missing_values_after"]["region"] == 1
