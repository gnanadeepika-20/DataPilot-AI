
import pandas as pd
import pytest

from data_pipeline.database import (
    save_dataframe,
    read_table,
    list_tables,
    run_read_query,
    validate_table_name,
)


@pytest.fixture
def sample_dataframe():
    return pd.DataFrame({
        "order_id": [101, 102, 103],
        "customer": ["Ravi", "Priya", "Arun"],
        "amount": [500, 750, 900],
    })


def test_saves_dataframe_to_sql(sample_dataframe, tmp_path):
    db = tmp_path / "test.db"

    result = save_dataframe(
        sample_dataframe, "sales", db
    )

    assert result["rows_written"] == 3
    assert result["total_rows"] == 3


def test_reads_saved_table(sample_dataframe, tmp_path):
    db = tmp_path / "test.db"

    save_dataframe(sample_dataframe, "sales", db)
    result = read_table("sales", db)

    assert len(result) == 3
    assert result["customer"].tolist() == [
        "Ravi", "Priya", "Arun"
    ]


def test_replaces_existing_table(sample_dataframe, tmp_path):
    db = tmp_path / "test.db"

    save_dataframe(sample_dataframe, "sales", db)

    new_data = pd.DataFrame({
        "order_id": [104],
        "customer": ["Meena"],
        "amount": [1200],
    })

    result = save_dataframe(
        new_data, "sales", db, if_exists="replace"
    )

    assert result["total_rows"] == 1


def test_appends_records(sample_dataframe, tmp_path):
    db = tmp_path / "test.db"

    save_dataframe(sample_dataframe, "sales", db)

    new_data = pd.DataFrame({
        "order_id": [104],
        "customer": ["Meena"],
        "amount": [1200],
    })

    result = save_dataframe(
        new_data, "sales", db, if_exists="append"
    )

    assert result["total_rows"] == 4


def test_lists_database_tables(sample_dataframe, tmp_path):
    db = tmp_path / "test.db"

    save_dataframe(sample_dataframe, "sales", db)

    assert list_tables(db) == ["sales"]


def test_runs_read_query(sample_dataframe, tmp_path):
    db = tmp_path / "test.db"

    save_dataframe(sample_dataframe, "sales", db)

    result = run_read_query(
        "SELECT * FROM sales WHERE amount > 600",
        db,
    )

    assert len(result) == 2


def test_rejects_invalid_table_name():
    with pytest.raises(ValueError):
        validate_table_name("sales; DROP TABLE sales")


def test_rejects_write_query(sample_dataframe, tmp_path):
    db = tmp_path / "test.db"

    save_dataframe(sample_dataframe, "sales", db)

    with pytest.raises(ValueError):
        run_read_query("DELETE FROM sales", db)


def test_rejects_non_dataframe(tmp_path):
    with pytest.raises(TypeError):
        save_dataframe([1, 2, 3], "sales", tmp_path / "test.db")


def test_rejects_missing_database():
    with pytest.raises(FileNotFoundError):
        list_tables("missing_database.db")


def test_rejects_duplicate_dataframe_columns(tmp_path):
    df = pd.DataFrame(
        [[1, 2]],
        columns=["amount", "amount"],
    )

    with pytest.raises(ValueError):
        save_dataframe(df, "sales", tmp_path / "test.db")
