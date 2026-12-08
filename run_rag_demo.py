
from ai_engine.document_indexer import index_document
from ai_engine.rag_engine import answer_question


if __name__ == "__main__":

    print("\n--- DATAPILOT AI: DOCUMENT INDEXING ---")

    result = index_document(
        file_path="sample_data/refund_policy.txt",
        db_path="chroma_db",
    )

    print("Indexing result:", result)

    print("\n--- ASK YOUR DOCUMENT ---")

    question = "How many days do customers have to request a refund?"

    response = answer_question(
        question=question,
        db_path="chroma_db",
        top_k=3,
    )

    print("\nQuestion:", question)
    print("\nAI Answer:", response["answer"])

    print("\nSources:")

    for source in response["sources"]:
        print(
            f"- {source['source']}, "
            f"Page {source['page_number']}"
        )
