"""DataPilot AI - Enterprise Data Intelligence Platform."""
from dataclasses import asdict, is_dataclass
import tempfile
from pathlib import Path

import streamlit as st

from data_pipeline.pipeline import run_pipeline
from ai_engine.document_indexer import index_document
from ai_engine.rag_engine import answer_question


st.set_page_config(
    page_title="DataPilot AI",
    page_icon=":material/database:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Light styling only. Colours come from .streamlit/config.toml.
st.markdown(
    """
<style>
.block-container { max-width: 1200px; padding-top: 3.5rem; }

.hero {
    background: linear-gradient(120deg, #1D4ED8, #4F46E5 55%, #7C3AED);
    border-radius: 16px;
    padding: 24px 30px;
    margin-bottom: 20px;
}
.hero h1 { color: #FFFFFF; font-size: 30px; margin: 0; padding: 0; }
.hero p { color: #E0E7FF; margin: 6px 0 0 0; }

[data-testid="stMetric"] {
    border: 1px solid rgba(148, 163, 184, 0.25);
    border-radius: 12px;
    padding: 16px 18px;
}
.stButton > button, .stFormSubmitButton > button {
    border-radius: 10px;
    min-height: 44px;
    font-weight: 600;
}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------- Session state ----------------

st.session_state.setdefault("processed_files", 0)
st.session_state.setdefault("indexed_files", 0)
st.session_state.setdefault("last_answer", None)
st.session_state.setdefault("page", "Overview")

PAGES = {
    "Overview": ":material/dashboard:",
    "Data Engineering": ":material/analytics:",
    "AI Document Assistant": ":material/psychology:",
}


def go_to(page_name):
    st.session_state.page = page_name


def show_file_info(uploaded):
    st.text(f"{uploaded.name}  ({uploaded.size / 1024:.2f} KB)")


# ---------------- Sidebar ----------------

with st.sidebar:
    st.markdown("## :material/database: DataPilot AI")
    st.caption("ENTERPRISE DATA INTELLIGENCE")
    st.divider()

    page = st.radio(
        "WORKSPACE",
        list(PAGES),
        format_func=lambda name: f"{PAGES[name]} {name}",
        key="page",
    )

    st.divider()
    st.markdown("#### System status")
    st.success("Application online", icon=":material/check_circle:")
    st.caption("Embedding Engine: **Sentence Transformers**")
    st.caption("Language Model: **Groq API**")
    st.caption("Vector Database: **ChromaDB**")
    st.divider()
    st.caption("DataPilot AI | Version 1.0")


# ---------------- Header ----------------

st.markdown(
    '<div class="hero"><h1>DataPilot AI</h1>'
    "<p>From raw data to intelligent answers.</p></div>",
    unsafe_allow_html=True,
)


# ---------------- Overview ----------------

if page == "Overview":
    st.subheader("Workspace Overview")

    col1, col2, col3 = st.columns(3)
    col1.metric("CSV files processed", st.session_state.processed_files)
    col2.metric("Documents indexed", st.session_state.indexed_files)
    col3.metric("AI engine", "Online")

    st.subheader("Platform Modules")
    col1, col2 = st.columns(2)

    with col1, st.container(border=True):
        st.markdown("#### :material/analytics: Data Engineering")
        st.write(
            "Process CSV datasets: ingestion, cleaning, "
            "quality checks and SQLite storage."
        )
        st.button(
            "Open Data Engineering",
            on_click=go_to,
            args=("Data Engineering",),
            use_container_width=True,
        )

    with col2, st.container(border=True):
        st.markdown("#### :material/psychology: AI Document Intelligence")
        st.write(
            "Upload documents and get context-aware "
            "answers from them using RAG."
        )
        st.button(
            "Open AI Assistant",
            type="primary",
            on_click=go_to,
            args=("AI Document Assistant",),
            use_container_width=True,
        )

    st.subheader("Processing Architecture")
    steps = [
        (":material/upload_file:", "Data Input"),
        (":material/cleaning_services:", "Processing"),
        (":material/database:", "Storage"),
        (":material/manage_search:", "Retrieval"),
        (":material/psychology:", "AI Output"),
    ]
    for column, (symbol, label) in zip(st.columns(len(steps)), steps):
        with column, st.container(border=True):
            st.markdown(f"{symbol} **{label}**")


# ---------------- Data Engineering ----------------

elif page == "Data Engineering":
    st.subheader("Data Engineering Workspace")
    st.caption("Upload, validate, clean and persist your structured datasets.")

    with st.container(border=True):
        uploaded_csv = st.file_uploader(
            "Select CSV dataset", type=["csv"], key="csv_upload"
        )

        run_clicked = False
        if uploaded_csv:
            show_file_info(uploaded_csv)
            run_clicked = st.button(
                "Execute Data Pipeline",
                type="primary",
                use_container_width=True,
            )
        else:
            st.info("Upload a CSV file to begin processing.")

    if run_clicked:
        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = Path(temp_dir) / uploaded_csv.name
            input_path.write_bytes(uploaded_csv.getvalue())

            try:
                with st.spinner("Running ingestion, cleaning and storage..."):
                    result = run_pipeline(
                      csv_path=input_path,
                      db_path="datapilot_data.db",
                )

                st.session_state.processed_files += 1

                st.success("Data pipeline completed successfully.")

                st.markdown("### Pipeline Execution Summary")

                if is_dataclass(result):
                   result_data = asdict(result)
                elif isinstance(result, dict):
                 result_data = result
                else:
                 result_data = vars(result)

                ingestion = result_data["ingestion_report"]
                cleaning = result_data["cleaning_report"]
                database = result_data["database_report"]
                verification = result_data["verification_report"]

                col1, col2, col3, col4 = st.columns(4)

                col1.metric("Rows Processed", ingestion["row_count"])
                col2.metric("Columns Detected", ingestion["column_count"])
                col3.metric("Rows Stored", database["rows_written"])
                col4.metric("Duplicates Removed", cleaning["duplicate_rows_removed"])

                st.success("Database verification completed successfully.")

                with st.expander("Ingestion Report"):
                 st.json(ingestion)

                with st.expander("Cleaning Report"):
                 st.json(cleaning)

                with st.expander("Database Report"):
                 st.json(database)

                with st.expander("Verification Report"):
                  st.json(verification)


            except Exception as exc:
                st.error(f"Pipeline execution failed: {exc}")


# ---------------- AI Document Assistant ----------------

elif page == "AI Document Assistant":
    upload_col, chat_col = st.columns([2, 3], gap="large")

    # Step 1: index a document
    with upload_col:
        st.subheader("1. Add a document")

        with st.container(border=True):
            uploaded_document = st.file_uploader(
                "Select PDF or TXT document",
                type=["pdf", "txt"],
                key="document_upload",
            )

            index_clicked = False
            if uploaded_document:
                show_file_info(uploaded_document)
                index_clicked = st.button(
                    "Index Document",
                    type="primary",
                    use_container_width=True,
                )
            else:
                st.caption("Upload a file, then index it.")

        if index_clicked:
            with tempfile.TemporaryDirectory() as temp_dir:
                document_path = Path(temp_dir) / uploaded_document.name
                document_path.write_bytes(uploaded_document.getvalue())

                try:
                    with st.spinner("Extracting text and creating embeddings..."):
                        result = index_document(
                            file_path=document_path,
                            db_path="chroma_db",
                        )
                    st.session_state.indexed_files += 1
                    st.success("Document indexed successfully.")
                    with st.expander("Indexing results", expanded=True):
                        st.json(result)
                except Exception as exc:
                    st.error(f"Document indexing failed: {exc}")

    # Step 2: ask questions
    with chat_col:
        st.subheader("2. Ask your documents")

        # A form lets Enter submit the question.
        with st.form("question_form"):
            question = st.text_input(
                "Your question",
                placeholder="Example: How many days are allowed for refunds?",
                key="document_question",
            )
            ask_clicked = st.form_submit_button(
                "Generate AI Answer",
                type="primary",
                use_container_width=True,
            )

        if ask_clicked and not question.strip():
            st.warning("Type a question first.")
        elif ask_clicked:
            try:
                with st.spinner("Searching documents and writing the answer..."):
                    st.session_state.last_answer = answer_question(
                        question=question,
                        db_path="chroma_db",
                        top_k=3,
                    )
            except Exception as exc:
                st.error(f"AI generation failed: {exc}")

        response = st.session_state.last_answer

        if response:
            with st.chat_message("assistant"):
                # Two trailing spaces keep the model's line breaks.
                st.markdown(response["answer"].replace("\n", "  \n"))

            st.markdown("#### Source References")
            if response["sources"]:
                for source in response["sources"]:
                    with st.container(border=True):
                        st.text(
                            f"{source['source']}  |  Page {source['page_number']}"
                        )
            else:
                st.info("No supporting document sources were found.")
        else:
            st.info("Your answer and its sources will appear here.")


st.divider()
st.caption("DataPilot AI · Python · Data Engineering · Retrieval-Augmented Generation")