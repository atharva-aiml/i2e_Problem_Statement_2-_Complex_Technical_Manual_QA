from embeddings.embedding_service import embed_text_batch
from ingestion.image_processing import extract_diagram_from_query

def build_vector_store(all_docs, embeddings):
    from langchain_classic.vectorstores import FAISS

    return FAISS.from_embeddings(
        text_embeddings=[
            (doc.page_content, emb)
            for doc, emb in zip(all_docs, embeddings)
        ],
        embedding=None,
        metadatas=[doc.metadata for doc in all_docs]
    )

def retrieve_docs(query, vector_store, all_docs, k=5):
    diagram_id = extract_diagram_from_query(query)

    if diagram_id:
        diagram_docs = [
            doc for doc in all_docs
            if doc.metadata.get("content_id") == diagram_id
        ]

        if diagram_docs:
            return diagram_docs[:k]

        query = f"""
Figure {diagram_id}
Table {diagram_id}
Diagram {diagram_id}
NASA system illustration
"""

    query_emb = embed_text_batch([query])[0]
    return vector_store.similarity_search_by_vector(query_emb, k=k)