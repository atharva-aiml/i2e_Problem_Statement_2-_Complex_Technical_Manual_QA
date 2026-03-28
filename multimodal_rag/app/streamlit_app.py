import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import streamlit as st
from ingestion.pdf_processor import process_pdf
from embeddings.embedding_service import embed_text_batch
from retrieval.retriever import build_vector_store, retrieve_docs
from graph.rag_graph import build_graph

st.set_page_config(page_title="Multimodal RAG Chatbot")
st.title("📄 Multimodal RAG Chatbot")

if "ready" not in st.session_state:
    st.session_state.ready = False

uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])

if uploaded_file and not st.session_state.ready:

    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    all_docs, all_texts = process_pdf("temp.pdf")
    embeddings = embed_text_batch(all_texts)

    vector_store = build_vector_store(all_docs, embeddings)

    st.session_state.vector_store = vector_store
    st.session_state.all_docs = all_docs

    def retrieve_wrapper(query, k=5):
        return retrieve_docs(query, st.session_state.vector_store, st.session_state.all_docs, k)

    graph = build_graph(retrieve_wrapper, all_docs)

    st.session_state.graph = graph
    st.session_state.ready = True

    st.success("✅ PDF processed successfully!")

if st.session_state.ready:

    query = st.chat_input("Ask a question...")

    if query:
        st.chat_message("user").write(query)

        graph = st.session_state.graph
        config = {"configurable": {"thread_id": "user_1"}}

        result = graph.invoke({"query": query}, config=config)

        full_answer = ""

        with st.chat_message("assistant"):
            placeholder = st.empty()

            for chunk in graph.stream({"query": query}, config=config):
                if "generate" in chunk:
                    part = chunk["generate"].get("answer", "")
                    full_answer += part
                    placeholder.write(full_answer)
            st.write(f"Confidence: {result.get('confidence', 0):.2f}%")

        st.subheader("References")
        for d in result["docs"]:
            st.write(f"Page: {d.metadata['page']} | Section: {d.metadata.get('section_id')}")