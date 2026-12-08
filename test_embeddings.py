
from ai_engine.embedding_service import generate_embeddings

texts = [
    "Customers can request refunds within 30 days.",
    "Employees receive their monthly salary.",
]

embeddings = generate_embeddings(texts)

print("Number of embeddings:", len(embeddings))
print("Embedding dimensions:", len(embeddings[0]))
print("Embedding model working:", bool(embeddings))
