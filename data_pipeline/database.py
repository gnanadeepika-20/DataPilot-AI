
import re
import sqlite3
from pathlib import Path
from typing import Any, Literal

import pandas as pd


def validate_table_name(table_name: str) -> None:
    """Validate a SQL table name to prevent identifier injection."""
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", table_name):
        raise ValueError(f"Invalid table name: {table_name}")


def save_dataframe(
    dataframe: pd.DataFrame,
    table_name: str,
    db_path: str | Path,
    if_exists: Literal["fail", "replace", "append"] = "replace",
) -> dict[str, Any]:
    """
    Save a DataFrame into an SQLite database table.

    if_exists:
        fail: Raise an error if the table already exists.
        replace: Replace the existing table.
        append: Add records to the existing table.
    """
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if dataframe.columns.duplicated().any():
        raise ValueError("DataFrame contains duplicate column names.")

    validate_table_name(table_name)

    if if_exists not in {"fail", "replace", "append"}:
        raise ValueError("if_exists must be fail, replace, or append.")

    database_path = Path(db_path)
    database_path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(database_path) as connection:
        dataframe.to_sql(
            name=table_name,
            con=connection,
            if_exists=if_exists,
            index=False,
        )

        cursor = connection.execute(
            f'SELECT COUNT(*) FROM "{table_name}"'
        )
        total_rows = cursor.fetchone()[0]

    return {
        "table_name": table_name,
        "rows_written": len(dataframe),
        "total_rows": total_rows,
        "database_path": str(database_path),
        "operation": if_exists,
    }


def read_table(
    table_name: str,
    db_path: str | Path,
) -> pd.DataFrame:
    """Read all records from an existing database table."""
    validate_table_name(table_name)

    database_path = Path(db_path)

    if not database_path.exists():
        raise FileNotFoundError(
            f"Database not found: {database_path}"
        )

    with sqlite3.connect(database_path) as connection:
        result = pd.read_sql_query(
            f'SELECT * FROM "{table_name}"',
            connection,
        )

    return result


def list_tables(db_path: str | Path) -> list[str]:
    """Return all user-created tables in the database."""
    database_path = Path(db_path)

    if not database_path.exists():
        raise FileNotFoundError(
            f"Database not found: {database_path}"
        )

    with sqlite3.connect(database_path) as connection:
        cursor = connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
              AND name NOT LIKE 'sqlite_%'
            ORDER BY name
            """
        )

        return [row[0] for row in cursor.fetchall()]


def run_read_query(
    query: str,
    db_path: str | Path,
) -> pd.DataFrame:
    """
    Execute a single read-only SELECT or WITH query.

    Write operations such as INSERT, UPDATE and DELETE are rejected.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("SQL query cannot be empty.")

    if not re.match(r"^\s*(SELECT|WITH)\b", query, re.IGNORECASE):
        raise ValueError("Only SELECT and WITH queries are allowed.")

    database_path = Path(db_path)

    if not database_path.exists():
        raise FileNotFoundError(
            f"Database not found: {database_path}"
        )

    with sqlite3.connect(database_path) as connection:
        cursor = connection.execute(query)
        columns = [description[0] for description in cursor.description]
        rows = cursor.fetchall()

    return pd.DataFrame(rows, columns=columns)
