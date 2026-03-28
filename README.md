📄 Multimodal RAG Chatbot (Graph-based)

This project implements a Multimodal Retrieval-Augmented Generation (RAG) system for querying technical PDF documents. It supports text, tables, and diagrams, and generates grounded answers with precise citations.

🚀 Key Features
🔍 Hybrid Retrieval
Semantic search using embeddings (FAISS)
Deterministic lookup for diagrams/tables via content IDs (e.g., 2.21, R.2-1)
🧠 Graph-based Pipeline (LangGraph)
Modular pipeline: retrieve → generate → validate
Stateful execution with extensibility for retries and validation
📊 Multimodal Understanding
Extracts text, images, and diagrams from PDFs
OCR + vision-based captioning for technical visuals
🧾 Structured Context & Citations

Enforces strict grounding:

(Section X | Page Y | Paragraph Z)
Prevents hallucinations by restricting responses to retrieved context
🔗 Cross-Reference Expansion
Automatically resolves references like “See Section 3.2”
Improves answer completeness
📈 Confidence Scoring
Lightweight scoring based on:
Retrieval presence
Citation grounding
Query alignment
Used for validation of responses
🏗️ Architecture
PDF → Ingestion → Chunking → Embeddings → FAISS

User Query
   ↓
Retrieve (semantic + structured)
   ↓
Cross-reference expansion
   ↓
Generate (LLM with strict grounding)
   ↓
Validate (confidence-based)
🛠️ Tech Stack
LLM: OpenAI GPT-4.1
Embeddings: text-embedding-3-small
Vector DB: FAISS
Orchestration: LangGraph
OCR: Tesseract
PDF Processing: PyMuPDF (fitz)
Frontend: Streamlit
📂 Project Structure
app/            → Streamlit UI
ingestion/      → PDF & image processing
embeddings/     → Embedding generation
retrieval/      → Retrieval logic
graph/          → LangGraph pipeline
utils/          → Helpers
config/         → Environment & model setup
▶️ How to Run
pip install -r requirements.txt
streamlit run app/streamlit_app.py
🔐 Environment Setup

Create a .env file:

OPENAI_API_KEY=your_api_key
💡 Design Decisions
Used graph-based orchestration for modularity and extensibility
Implemented hybrid retrieval for accuracy on structured references
Added cross-reference expansion to mimic document navigation
Introduced confidence scoring for response validation
🚧 Future Improvements
Reranking for improved retrieval precision
Multi-query retrieval for better recall
Persistent vector storage
Retry mechanism for low-confidence responses
📌 Summary

This system demonstrates a production-style RAG pipeline capable of handling complex technical documents with multimodal content, while ensuring grounded and reliable responses.
