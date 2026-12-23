from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from Scripts.config import CHAT_MODEL, MAX_DISTANCE_THRESHOLD, TOP_K

PROMPT_TEMPLATE = ChatPromptTemplate.from_template(
    """You are a helpful exam prep and study assistant.
Answer the student's question using ONLY the provided context passages.
If the answer cannot be found in the context, respond with exactly: "Not found in context."
Do not make up facts or add outside knowledge. Keep the answer concise and clear for exam revision.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""
)


def query_study_notes(
    vector_store,
    question: str,
    k: int = TOP_K,
    max_distance: float = MAX_DISTANCE_THRESHOLD,
    chat_model: str = CHAT_MODEL,
):
    results = vector_store.similarity_search_with_score(question, k=k)
    relevant = [(doc, score) for doc, score in results if score <= max_distance]

    if not relevant:
        return {
            "answer": "Not found in context.",
            "sources": [],
        }

    context_blocks = []
    citations = []
    seen = set()

    for doc, score in relevant:
        src = doc.metadata.get("source_file", "unknown.pdf")
        page = doc.metadata.get("page_number", "?")
        context_blocks.append(f"[{src}, Page {page}]\n{doc.page_content}")

        key = (src, page)
        if key not in seen:
            seen.add(key)
            citations.append(f"{src} (Page {page}, distance={score:.3f})")

    llm = ChatOllama(model=chat_model, temperature=0)
    response = (PROMPT_TEMPLATE | llm).invoke(
        {
            "context": "\n\n---\n\n".join(context_blocks),
            "question": question,
        }
    )

    return {
        "answer": response.content.strip(),
        "sources": citations,
    }
