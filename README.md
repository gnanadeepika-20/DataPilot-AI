# DataPilot AI

### From Raw Data to Intelligent Answers

**DataPilot AI** is an AI-powered enterprise data intelligence platform that combines Data Engineering workflows with Retrieval-Augmented Generation (RAG). It processes structured datasets, performs data quality checks, stores cleaned data, and enables users to ask natural-language questions about uploaded documents.

## Project Overview

Organizations work with information in different formats, including CSV datasets, PDF reports, and text documents. Processing these sources separately makes it difficult to maintain data quality and retrieve relevant information.

DataPilot AI brings two workflows into one platform:

1. **Data Engineering:** CSV ingestion, data profiling, cleaning, SQLite persistence, and database verification.
2. **AI Document Intelligence:** PDF/TXT extraction, text chunking, local embeddings, vector search, and context-grounded AI responses.

## Key Features

### 1. Data Engineering Pipeline

- CSV ingestion and validation.
- Automatic data profiling.
- Missing-value and duplicate detection.
- Column-name standardisation.
- Text cleaning and numeric conversion.
- Configurable missing-value handling.
- SQLite database persistence.
- Post-storage row-count and schema verification.

### 2. AI Document Intelligence

- PDF and TXT document uploads.
- Text extraction with page references.
- Overlapping text chunk generation.
- Local semantic embeddings using Sentence Transformers.
- Persistent vector storage with ChromaDB.
- Semantic document retrieval.
- AI-generated answers using Groq.
- Source references in generated answers.
- Responses grounded in retrieved document context.

### 3. Interactive Dashboard

- Streamlit-based user interface.
- Separate Data Engineering and AI Document Assistant workspaces.
- CSV processing summaries.
- Document indexing interface.
- Natural-language question and answer interface.
- Source reference display.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Data Engineering | CSV, ETL, SQLite |
| AI and NLP | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | ChromaDB |
| LLM Integration | Groq API |
| Document Processing | PyPDF |
| Frontend | Streamlit |
| Testing | Pytest |
| Configuration | Python dotenv |

## System Architecture

### Data Engineering Workflow

```text
CSV Dataset
    |
    v
CSV Ingestion
    |
    v
Data Profiling
    |
    v
Data Cleaning
    |
    v
SQLite Database
    |
    v
Database Verification
    |
    v
Pipeline Execution Report
```

### AI Document Intelligence Workflow

```text
PDF / TXT Upload
       |
       v
Document Extraction
       |
       v
Text Chunking
       |
       v
Local Embeddings
       |
       v
ChromaDB Vector Storage
       |
       v
User Question
       |
       v
Question Embedding
       |
       v
Semantic Retrieval
       |
       v
Groq LLM
       |
       v
Answer with Source References
```

## Project Structure

```text
DataPilot-AI/
|
|-- app.py
|-- requirements.txt
|-- README.md
|-- .gitignore
|-- .env.example
|
|-- .streamlit/
|   |-- config.toml
|
|-- ai_engine/
|   |-- document_indexer.py
|   |-- document_loader.py
|   |-- embedding_service.py
|   |-- rag_engine.py
|   |-- text_chunker.py
|   |-- vector_store.py
|
|-- data_pipeline/
|   |-- csv_ingestion.py
|   |-- data_cleaning.py
|   |-- database.py
|   |-- pipeline.py
|   |-- text_chunker.py
|
|-- sample_data/
|   |-- sample_sales.csv
|   |-- refund_policy.txt
|
|-- tests/
|   |-- test_document_indexer.py
|   |-- test_document_processing.py
|   |-- test_embedding_service.py
|   |-- test_rag_engine.py
|   |-- test_text_chunker.py
|   |-- test_vector_store.py
|
|-- run_rag_demo.py
```

Generated databases, virtual environments, caches, and API secrets are excluded from version control.

## Installation and Setup

### Prerequisites

- Python
- Git
- Groq API key

### 1. Clone the repository

```bash
git clone https://github.com/gnanadeepika-20/DataPilot-AI.git
cd DataPilot-AI
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

Never commit your actual `.env` file or expose your API key.

### 5. Run the application

```bash
streamlit run app.py
```

The Streamlit application will open in your browser.

## Running the RAG Demonstration

Run:

```bash
python run_rag_demo.py
```

The demonstration indexes the sample refund policy and asks a question using the RAG workflow.

Example question:

**How many days do customers have to request a refund?**

Expected answer:

Customers have 30 days from the date of purchase to request a refund.

Source: `refund_policy.txt`, Page 1.

## Testing

Run the complete automated test suite:

```bash
python -m pytest -v
```

**Verified project test result:** 67 tests passed.

The tests cover document processing, chunking, embeddings, vector storage, document indexing, and RAG functionality, along with the existing data pipeline tests.

## Important Implementation Details

- Embeddings are generated locally using Sentence Transformers.
- Groq is used for language-model generation.
- ChromaDB stores document embeddings for semantic retrieval.
- SQLite stores structured, processed CSV data.
- The RAG prompt instructs the model to answer using retrieved document context instead of inventing unsupported information.
- Source metadata is retained to support document references.

## Future Enhancements

- Cloud database integration.
- Distributed processing using Apache Spark.
- REST API integration.
- Authentication and role-based access.
- Advanced data visualisation.
- Multiple document collections and management.
- Improved monitoring and pipeline observability.

These are planned enhancements, not currently implemented features.

## Author

**DataPilot AI — Data Engineering + AI Integration Project**

GitHub: https://github.com/gnanadeepika-20/DataPilot-AI

---

*Built with Python, Data Engineering, NLP, Retrieval-Augmented Generation, and Streamlit.*