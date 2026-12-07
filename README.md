# DataPilot AI

DataPilot AI is an AI-powered enterprise data intelligence platform. The long-term goal is to combine data engineering with retrieval-augmented generation (RAG): land and check operational data, then answer business questions from that trusted data.

This repository currently contains the first module only: CSV ingestion and a basic data-quality report. There is no user interface, language-model client, or RAG pipeline yet. `app.py` is reserved for a later interface and is intentionally empty.

## What this module does

`data_pipeline/csv_ingestion.py` reads a CSV file with Python's `csv` module and loads the rows into a Pandas DataFrame. It checks that the file exists, is non-empty, and parses as text CSV. It then reports:

- original row count and column count
- missing column names and duplicate column names
- missing values per column
- duplicate rows
- an inferred data type per column

Ingestion is read-only. It does not drop rows, fill missing values, or rewrite the source file. Empty cells stay empty strings so profiling does not silently turn them into another value.

The sample file `data/sample_sales.csv` is a small sales extract with realistic records and planted quality problems: a blank column name, a duplicated column name, missing cells, one repeated row, and a non-numeric price.

## Project layout

```text
DataPilot-AI/
├── app.py                      # Reserved for a future interface. Empty on purpose.
├── data_pipeline/
│   ├── __init__.py             # Makes data_pipeline a Python package. Empty on purpose.
│   └── csv_ingestion.py        # CSV validation, loading, and the quality report.
├── data/
│   └── sample_sales.csv        # Sample sales extract with known quality problems.
├── tests/
│   └── test_csv_ingestion.py   # Successful ingestion and invalid-file tests.
├── requirements.txt            # pandas and pytest.
├── README.md
└── .gitignore
```

## Run and test

From the project root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest
python -m data_pipeline.csv_ingestion data/sample_sales.csv
```

On macOS or Linux, activate the environment with `source .venv/bin/activate` instead.
