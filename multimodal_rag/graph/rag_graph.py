from typing import TypedDict, List
from langgraph.graph import StateGraph
from langgraph.checkpoint.memory import MemorySaver
from utils.helpers import expand_cross_references
from config.settings import llm

class RagState(TypedDict):
    query: str
    docs: List
    answer: str
    is_valid: bool
    attempts: int
    confidence: float 

def create_message(query, docs):
    context = "\n\n".join([
        f"""
[Type: {d.metadata.get('type')} | Section: {d.metadata.get('section_id')} | Page: {d.metadata['page']} | Paragraph: {d.metadata.get('chunk_id')}]

{d.page_content}
"""
        for d in docs
    ])

    return f"""
You are answering questions from a technical handbook.
STRICT GUARDRAILS:

1. Grounding:
- Use ONLY the given context.
- Do NOT use external knowledge.
- Do NOT infer beyond context.

STRICT RULES:
1. Expand any acronyms if possible (e.g., TRL, PDR, CDR, SRR).
2. If acronym meaning is unclear, infer from context.
3. Answer clearly with explanations.
4 Every statement MUST include citation
5 Use EXACT format:
(Section X | Page Y | Paragraph Z)

Context:
{context}

Question:
{query}
"""

def build_graph(retrieve_fn, all_docs):

    def retrieve_node(state):
        docs = retrieve_fn(state["query"], k=8)
        docs = expand_cross_references(docs, all_docs)
        return {"docs": docs}

    def generate_node(state):
        prompt = create_message(state["query"], state["docs"])
        response = llm.invoke(prompt)

        answer = response.content

        doc_score = 1.0 if len(state["docs"]) > 0 else 0.5

        has_citation = "Section" in answer and "Page" in answer
        citation_score = 1.0 if has_citation else 0.5

        import re
        match = re.search(r'([A-Z]?\.\d+(?:[\.\-]\d+)+|\d+(?:[\.\-]\d+)+)', state["query"])
        if match:
            diagram_id = match.group(1)
            query_score = 1.0 if diagram_id in answer else 0.5
        else:
            query_score = 1.0

        confidence = ((doc_score + citation_score + query_score) / 3) * 100


        print(f"[CONFIDENCE]: {confidence:.2f}")

        return {
            "answer": answer,
            "attempts": 1,
            "confidence": confidence
        }

    def validate_node(state):
        confidence = state["confidence"]

        if confidence < 60:  
            return {"is_valid": False}

        return {"is_valid": True}

    builder = StateGraph(RagState)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("generate", generate_node)
    builder.add_node("validate", validate_node)

    builder.set_entry_point("retrieve")
    builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", "validate")

    return builder.compile(checkpointer=MemorySaver())