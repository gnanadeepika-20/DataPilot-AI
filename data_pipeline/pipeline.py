
"""Orchestrate CSV ingestion, cleaning, and SQLite storage."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

import pandas as pd

from data_pipeline.csv_ingestion import (
    DataQualityReport,
    ingest_csv,
)
from data_pipeline.data_cleaning import clean_data
from data_pipeline.database import read_table, save_dataframe


@dataclass
class PipelineResult:
    """Results produced by one complete pipeline execution."""

    status: str
    ingestion_report: DataQualityReport
    cleaning_report: dict[str, Any]
    database_report: dict[str, Any]
    verification_report: dict[str, Any]


def run_pipeline(
    csv_path: str | Path,
    db_path: str | Path,
    table_name: str = "processed_data",
    numeric_columns: Optional[list[str]] = None,
    missing_strategies: Optional[Mapping[str, str]] = None,
    fill_values: Optional[Mapping[str, Any]] = None,
    if_exists: str = "replace",
) -> PipelineResult:
    """
    Run the complete CSV-to-SQLite workflow.

    The original CSV is never modified. Blank cells are represented as
    missing values in the separate working DataFrame before cleaning.
    """

    # Stage 1: Ingest and profile the original CSV.
    ingestion_result = ingest_csv(csv_path)

    # Stage 2: Create a working copy and identify blank cells.
    working_dataframe = ingestion_result.dataframe.copy(deep=True)

    working_dataframe = working_dataframe.replace(
        r"^\s*$",
        pd.NA,
        regex=True,
    )

    # Stage 3: Clean the working data.
    cleaned_dataframe, cleaning_report = clean_data(
        dataframe=working_dataframe,
        numeric_columns=numeric_columns,
        missing_strategies=missing_strategies,
        fill_values=fill_values,
    )

    # Stage 4: Store the cleaned data in SQLite.
    database_report = save_dataframe(
        dataframe=cleaned_dataframe,
        table_name=table_name,
        db_path=db_path,
        if_exists=if_exists,
    )

    # Stage 5: Read the stored table to verify persistence.
    stored_dataframe = read_table(
        table_name=table_name,
        db_path=db_path,
    )

    verification_report = {
        "expected_rows": len(cleaned_dataframe),
        "stored_rows": len(stored_dataframe),
        "row_count_matches": (
            len(cleaned_dataframe) == len(stored_dataframe)
        ),
        "columns_match": (
            list(cleaned_dataframe.columns)
            == list(stored_dataframe.columns)
        ),
    }

    if not all(
        [
            verification_report["row_count_matches"],
            verification_report["columns_match"],
        ]
    ):
        raise RuntimeError(
            "Database verification failed. "
            "Stored data does not match the cleaned dataset structure."
        )

    return PipelineResult(
        status="success",
        ingestion_report=ingestion_result.report,
        cleaning_report=cleaning_report,
        database_report=database_report,
        verification_report=verification_report,
    )
