from Scripts.config import PDF_FILES
from Scripts.ingest import load_and_split_pdfs
from Scripts.rag_chain import query_study_notes
from Scripts.vectorstore import build_vector_store, load_vector_store


def print_result(question: str, result: dict):
    print(f"Q: {question}")
    print("=== ANSWER ===")
    print(result["answer"])
    print("\n=== SOURCES ===")
    if result["sources"]:
        for src in result["sources"]:
            print("-", src)
    else:
        print("No chunks met the similarity threshold.")
    print("\n" + "=" * 60 + "\n")


if __name__ == "__main__":
    chunks = load_and_split_pdfs(PDF_FILES)
    build_vector_store(chunks)
    store = load_vector_store()

    res1 = query_study_notes(store, "What is prompt engineering?")
    print_result("What is prompt engineering?", res1)

    res2 = query_study_notes(store, "What is the capital of Australia?")
    print_result("What is the capital of Australia?", res2)
