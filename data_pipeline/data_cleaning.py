
from typing import Any, Mapping, Optional

import numpy as np
import pandas as pd


def clean_data(
    dataframe: pd.DataFrame,
    numeric_columns: Optional[list[str]] = None,
    missing_strategies: Optional[Mapping[str, str]] = None,
    fill_values: Optional[Mapping[str, Any]] = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Clean a DataFrame and return the cleaned data with a quality report.

    Parameters:
        dataframe: Original DataFrame.
        numeric_columns: Columns explicitly selected for numeric conversion.
        missing_strategies: Optional strategies by column: 'drop' or 'fill'.
        fill_values: Values to use for columns with the 'fill' strategy.

    Returns:
        A tuple containing the cleaned DataFrame and a cleaning report.
    """
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if dataframe.empty:
        raise ValueError("Input DataFrame is empty.")

    numeric_columns = numeric_columns or []
    missing_strategies = missing_strategies or {}
    fill_values = fill_values or {}

    cleaned = dataframe.copy(deep=True)
    transformations = []
    invalid_numeric_values = {}

    rows_before = len(cleaned)
    columns_before = len(cleaned.columns)

    missing_before = cleaned.isna().sum().to_dict()

    # 1. Standardise column names
    cleaned.columns = [
        str(column).strip().lower().replace(" ", "_")
        for column in cleaned.columns
    ]

    if cleaned.columns.duplicated().any():
        raise ValueError(
            "Column names are duplicated after standardisation."
        )

    transformations.append("Standardised column names.")


    # 2. Trim whitespace from text values
    for column in cleaned.columns:
        cleaned[column] = cleaned[column].map(
        lambda value: value.strip()
        if isinstance(value, str)
        else value
    )

    transformations.append("Trimmed whitespace from text values.")


from typing import Any, Mapping, Optional

import pandas as pd


def clean_data(
    dataframe: pd.DataFrame,
    numeric_columns: Optional[list[str]] = None,
    missing_strategies: Optional[Mapping[str, str]] = None,
    fill_values: Optional[Mapping[str, Any]] = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Clean a DataFrame and return cleaned data with a quality report.
    The original DataFrame is never modified.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if dataframe.empty:
        raise ValueError("Input DataFrame is empty.")

    numeric_columns = numeric_columns or []
    missing_strategies = missing_strategies or {}
    fill_values = fill_values or {}

    cleaned = dataframe.copy(deep=True)

    transformations = []
    invalid_numeric_values = {}

    rows_before = len(cleaned)
    columns_before = len(cleaned.columns)

    missing_before = cleaned.isna().sum().to_dict()

    # 1. Standardise column names
    cleaned.columns = [
        str(column).strip().lower().replace(" ", "_")
        for column in cleaned.columns
    ]

    if cleaned.columns.duplicated().any():
        raise ValueError(
            "Column names are duplicated after standardisation."
        )

    transformations.append("Standardised column names.")

    # 2. Trim whitespace from text values
    for column in cleaned.columns:
        cleaned[column] = cleaned[column].map(
            lambda value: value.strip()
            if isinstance(value, str)
            else value
        )

    transformations.append("Trimmed whitespace from text values.")
    # 3. Identify numeric columns
    if numeric_columns:
        selected_columns = [
            str(column).strip().lower().replace(" ", "_")
            for column in numeric_columns
        ]
    else:
        selected_columns = []

        for column in cleaned.columns:
            non_missing = cleaned[column].dropna()

            if len(non_missing) == 0:
                continue

            converted = pd.to_numeric(
                non_missing, errors="coerce"
            )

            if converted.notna().all():
                selected_columns.append(column)

    # 4. Safely convert numeric columns
    for column in selected_columns:
        if column not in cleaned.columns:
            raise ValueError(
                f"Numeric column '{column}' does not exist."
            )

        original_values = cleaned[column]
        converted = pd.to_numeric(
            original_values, errors="coerce"
        )

        invalid_mask = (
            original_values.notna() & converted.isna()
        )

        if invalid_mask.any():
            invalid_numeric_values[column] = (
                original_values[invalid_mask].astype(str).tolist()
            )

        cleaned[column] = converted

    if selected_columns:
        transformations.append(
            f"Processed numeric columns: {selected_columns}."
        )

    # 5. Remove duplicate rows
    duplicate_count = int(cleaned.duplicated().sum())

    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    transformations.append(
        f"Removed {duplicate_count} duplicate rows."
    )

    # 6. Handle missing values using configured strategies
    for column, strategy in missing_strategies.items():

        normalised_column = (
            str(column).strip().lower().replace(" ", "_")
        )

        if normalised_column not in cleaned.columns:
            raise ValueError(
                f"Missing-value column '{normalised_column}' "
                "does not exist."
            )

        if strategy == "drop":
            cleaned = cleaned.dropna(
                subset=[normalised_column]
            ).reset_index(drop=True)

            transformations.append(
                f"Dropped rows missing '{normalised_column}'."
            )

        elif strategy == "fill":
            if normalised_column not in fill_values:
                raise ValueError(
                    f"A fill value is required for '{normalised_column}'."
                )

            cleaned[normalised_column] = cleaned[
                normalised_column
            ].fillna(fill_values[normalised_column])

            transformations.append(
                f"Filled missing values in '{normalised_column}'."
            )

        else:
            raise ValueError(
                f"Unsupported strategy: '{strategy}'. "
                "Use 'drop' or 'fill'."
            )

    # 7. Generate cleaning report
    missing_after = cleaned.isna().sum().to_dict()

    report = {
        "rows_before": rows_before,
        "rows_after": len(cleaned),
        "columns_before": columns_before,
        "columns_after": len(cleaned.columns),
        "missing_values_before": missing_before,
        "missing_values_after": missing_after,
        "duplicate_rows_removed": duplicate_count,
        "invalid_numeric_values": invalid_numeric_values,
        "transformations": transformations,
    }

    return cleaned, report

    # 3. Convert explicitly selected numeric columns safely
    # If no columns are specified, infer columns only when every
    # non-missing value can be converted to a number.
    if numeric_columns:
        selected_columns = [
            str(column).strip().lower().replace(" ", "_")
            for column in numeric_columns
        ]
    else:
        selected_columns = []

        for column in cleaned.columns:
            non_missing = cleaned[column].dropna()

            if len(non_missing) == 0:
                continue

            converted = pd.to_numeric(non_missing, errors="coerce")

            if converted.notna().all():
                selected_columns.append(column)

    for column in selected_columns:
        if column not in cleaned.columns:
            raise ValueError(f"Numeric column '{column}' does not exist.")

        original_values = cleaned[column]
        converted = pd.to_numeric(original_values, errors="coerce")

        invalid_mask = original_values.notna() & converted.isna()

        if invalid_mask.any():
            invalid_numeric_values[column] = (
                original_values[invalid_mask].astype(str).tolist()
            )

        cleaned[column] = converted

    if selected_columns:
        transformations.append(
            f"Processed numeric columns: {selected_columns}."
        )

    # 4. Remove duplicate rows
    duplicate_count = int(cleaned.duplicated().sum())
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    transformations.append(
        f"Removed {duplicate_count} duplicate rows."
    )

    # 5. Handle missing values only when explicitly configured
    for column, strategy in missing_strategies.items():
        normalised_column = (
            str(column).strip().lower().replace(" ", "_")
        )

        if normalised_column not in cleaned.columns:
            raise ValueError(
                f"Missing-value column '{normalised_column}' does not exist."
            )

        if strategy == "drop":
            cleaned = cleaned.dropna(
                subset=[normalised_column]
            ).reset_index(drop=True)

            transformations.append(
                f"Dropped rows missing '{normalised_column}'."
            )

        elif strategy == "fill":
            if normalised_column not in fill_values:
                raise ValueError(
                    f"A fill value is required for '{normalised_column}'."
                )

            cleaned[normalised_column] = cleaned[
                normalised_column
            ].fillna(fill_values[normalised_column])

            transformations.append(
                f"Filled missing values in '{normalised_column}'."
            )

        else:
            raise ValueError(
                f"Unsupported missing-value strategy: '{strategy}'. "
                "Use 'drop' or 'fill'."
            )

    # 6. Generate cleaning report
    missing_after = cleaned.isna().sum().to_dict()

    report = {
        "rows_before": rows_before,
        "rows_after": len(cleaned),
        "columns_before": columns_before,
        "columns_after": len(cleaned.columns),
        "missing_values_before": missing_before,
        "missing_values_after": missing_after,
        "duplicate_rows_removed": duplicate_count,
        "invalid_numeric_values": invalid_numeric_values,
        "transformations": transformations,
    }

    return cleaned, report
