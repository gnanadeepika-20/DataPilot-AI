"""Read a CSV file and profile it without changing the source data.

The module is intentionally separate from app.py. A later interface can call
ingest_csv(); it should not contain parsing rules of its own.
"""

from __future__ import annotations

import csv
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


class IngestionError(Exception):
    """Raised when a file cannot be trusted as a CSV we should profile.

    Data-quality problems such as blank cells or duplicate rows are reported,
    not raised. This exception is only for files we cannot ingest safely.
    """


@dataclass
class DataQualityReport:
    """Facts about the file as it was received.

    Positions are 1-based, matching the column numbers a reviewer sees in a
    spreadsheet. Counts describe the ingested table; nothing has been removed.
    """

    file_name: str
    row_count: int
    column_count: int
    columns: list[str]
    missing_column_positions: list[int]
    duplicate_column_names: list[str]
    missing_values_per_column: list[dict[str, object]]
    duplicate_row_count: int
    data_types: list[dict[str, object]]


@dataclass
class IngestionResult:
    """The untouched table plus the report that describes it."""

    dataframe: pd.DataFrame
    report: DataQualityReport


_INTEGER_PATTERN = re.compile(r"^[+-]?\d+$")
_DECIMAL_PATTERN = re.compile(r"^[+-]?(?:\d+\.\d+|\d+\.|\.\d+)$")
_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def ingest_csv(file_path: str | Path) -> IngestionResult:
    """Validate one CSV and return its rows plus a data-quality report.

    The returned DataFrame keeps every parsed data row. Empty cells stay
    empty strings. Values stay text so inference for the report cannot recast
    a price such as 249.00 into a float and change its representation.
    """

    path = _resolve_file(file_path)
    table = _read_csv_table(path)
    header, data_rows = _split_header_and_rows(table, path.name)
    columns, normalized_rows = _align_rows_to_header(header, data_rows)
    # object dtype keeps every cell as the original Python string.
    dataframe = pd.DataFrame(normalized_rows, columns=columns, dtype=object)
    report = _build_report(path.name, dataframe)
    return IngestionResult(dataframe=dataframe, report=report)


def format_report(report: DataQualityReport) -> str:
    """Turn a report into plain text for the terminal or a later UI."""

    lines = [
        f"File: {report.file_name}",
        f"Rows: {report.row_count}",
        f"Columns: {report.column_count}",
        f"Column names: {_display_columns(report.columns)}",
        f"Missing column positions: {_display_list(report.missing_column_positions)}",
        f"Duplicate column names: {_display_list(report.duplicate_column_names)}",
        f"Duplicate rows: {report.duplicate_row_count}",
        "Missing values per column:",
    ]
    for entry in report.missing_values_per_column:
        lines.append(
            f"  - column {entry['position']} ({_display_name(entry['column'])}): "
            f"{entry['missing_count']}"
        )
    lines.append("Data types:")
    for entry in report.data_types:
        lines.append(
            f"  - column {entry['position']} ({_display_name(entry['column'])}): "
            f"{entry['data_type']}"
        )
    return "\n".join(lines)


def _resolve_file(file_path: str | Path) -> Path:
    """Confirm the caller passed a real file before we try to parse it."""

    if file_path is None or str(file_path).strip() == "":
        raise IngestionError("No file path was provided.")

    path = Path(file_path)
    if not path.exists():
        raise IngestionError(f"File not found: {path}")
    if not path.is_file():
        raise IngestionError(f"Path is not a file: {path}")
    return path


def _read_csv_table(path: Path) -> list[list[str]]:
    """Read the whole file as CSV text and return every parsed row.

    Reading all rows is clear for this first module. A production loader for
    multi-gigabyte extracts would stream chunks instead of holding the file
    in memory, but it would still apply these same checks.
    """

    raw_bytes = path.read_bytes()
    if raw_bytes.strip() == b"":
        raise IngestionError(f"The file is empty: {path.name}")
    if b"\x00" in raw_bytes:
        raise IngestionError(
            f"'{path.name}' is not a valid CSV. The file looks binary rather than text."
        )

    try:
        # utf-8-sig drops an Excel byte-order mark so it does not stick to
        # the first column name. The cell values themselves are unchanged.
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise IngestionError(
            f"'{path.name}' is not a valid CSV. It is not valid UTF-8 text."
        ) from exc

    try:
        # strict=True rejects malformed quoting instead of quietly absorbing
        # the rest of the file into one field.
        rows = list(csv.reader(text.splitlines(), strict=True))
    except csv.Error as exc:
        raise IngestionError(
            f"'{path.name}' is not a valid CSV. Parsing failed: {exc}"
        ) from exc

    if not rows or all(_row_is_blank(row) for row in rows):
        raise IngestionError(f"The file is empty: {path.name}")
    return rows


def _split_header_and_rows(
    rows: list[list[str]], file_name: str
) -> tuple[list[str], list[list[str]]]:
    """Treat the first non-empty parsed row as the header.

    Leading blank lines are not data records, so they are skipped while
    locating the header. Once the header is found, later blank lines are kept
    so the row count remains auditable.
    """

    header_index = next(
        (index for index, row in enumerate(rows) if not _row_is_blank(row)),
        None,
    )
    if header_index is None:
        raise IngestionError(f"The file is empty: {file_name}")

    header = rows[header_index]
    data_rows = rows[header_index + 1 :]
    return header, data_rows


def _align_rows_to_header(
    header: list[str], data_rows: list[list[str]]
) -> tuple[list[str], list[list[str]]]:
    """Make a rectangular table without discarding parsed fields.

    A short row is missing trailing cells; those positions become empty
    strings and later show up as missing values. A long row has fields with
    no header, so the extra columns are kept under a blank column name and
    reported as missing column names. Cells that were present are copied
    through unchanged.
    """

    widest_row = max((len(row) for row in data_rows), default=len(header))
    width = max(len(header), widest_row)
    columns = list(header) + [""] * (width - len(header))

    normalized_rows: list[list[str]] = []
    for row in data_rows:
        padded = list(row) + [""] * (width - len(row))
        normalized_rows.append(padded)
    return columns, normalized_rows


def _build_report(file_name: str, dataframe: pd.DataFrame) -> DataQualityReport:
    """Measure quality from the table that was just loaded.

    duplicate_row_count is the number of extra copies. If one order appears
    twice, the count is 1: the original row is kept, and so is the copy.
    """

    columns = ["" if name is None else str(name) for name in dataframe.columns]
    missing_values = []
    data_types = []

    for position, column_name in enumerate(columns, start=1):
        values = ["" if value is None else str(value) for value in dataframe.iloc[:, position - 1].tolist()]
        missing_count = sum(1 for value in values if value.strip() == "")
        missing_values.append(
            {
                "column": column_name,
                "position": position,
                "missing_count": missing_count,
            }
        )
        data_types.append(
            {
                "column": column_name,
                "position": position,
                "data_type": _infer_column_type(values),
            }
        )

    duplicate_row_count = int(dataframe.duplicated().sum()) if len(dataframe) else 0
    return DataQualityReport(
        file_name=file_name,
        row_count=int(dataframe.shape[0]),
        column_count=int(dataframe.shape[1]),
        columns=columns,
        missing_column_positions=_missing_column_positions(columns),
        duplicate_column_names=_duplicate_column_names(columns),
        missing_values_per_column=missing_values,
        duplicate_row_count=duplicate_row_count,
        data_types=data_types,
    )


def _missing_column_positions(columns: list[str]) -> list[int]:
    """Return 1-based positions whose header cell is blank."""

    return [
        position
        for position, name in enumerate(columns, start=1)
        if name.strip() == ""
    ]


def _duplicate_column_names(columns: list[str]) -> list[str]:
    """Return each repeated, non-blank header once, in file order.

    Blank headers are already reported as missing names. Counting the empty
    string as a duplicate as well would hide that distinction.
    """

    seen: dict[str, int] = {}
    order: list[str] = []
    for name in columns:
        if name.strip() == "":
            continue
        if name not in seen:
            seen[name] = 0
            order.append(name)
        seen[name] += 1
    return [name for name in order if seen[name] > 1]


def _infer_column_type(values: list[str]) -> str:
    """Classify the non-empty values without writing a new type back to them.

    Blank cells are ignored here because 'missing' is reported separately.
    A column of prices with one word such as 'five' is mixed, which is the
    signal a data engineer wants before loading into a typed warehouse table.
    """

    present = [value.strip() for value in values if value.strip() != ""]
    if not present:
        return "empty"

    kinds: set[str] = set()
    for value in present:
        if _INTEGER_PATTERN.fullmatch(value):
            kinds.add("integer")
        elif _DECIMAL_PATTERN.fullmatch(value):
            kinds.add("float")
        elif _DATE_PATTERN.fullmatch(value):
            kinds.add("date")
        else:
            kinds.add("string")

    if kinds == {"integer"}:
        return "integer"
    if kinds <= {"integer", "float"}:
        return "float"
    if len(kinds) == 1:
        return next(iter(kinds))
    return "mixed"


def _row_is_blank(row: list[str]) -> bool:
    return len(row) == 0 or all(cell.strip() == "" for cell in row)


def _display_name(column_name: object) -> str:
    text = "" if column_name is None else str(column_name)
    return "<blank>" if text.strip() == "" else text


def _display_columns(columns: list[str]) -> str:
    return ", ".join(_display_name(column) for column in columns)


def _display_list(values: list[object]) -> str:
    if not values:
        return "none"
    return ", ".join(str(value) for value in values)


def main(argv: list[str] | None = None) -> int:
    """Print a quality report for one CSV path. Returns 0 on success."""

    arguments = list(sys.argv[1:] if argv is None else argv)
    if len(arguments) != 1:
        print("Usage: python -m data_pipeline.csv_ingestion <path-to.csv>")
        return 1

    try:
        result = ingest_csv(arguments[0])
    except IngestionError as exc:
        print(f"Ingestion failed: {exc}")
        return 1

    print(format_report(result.report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
