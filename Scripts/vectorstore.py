from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from Scripts.config import CHROMA_PERSIST_DIR, COLLECTION_NAME, EMBED_MODEL


def get_embeddings():
    return OllamaEmbeddings(model=EMBED_MODEL)


def build_vector_store(chunks, persist_dir: str = CHROMA_PERSIST_DIR):
    return Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        collection_name=COLLECTION_NAME,
        persist_directory=persist_dir,
    )


def load_vector_store(persist_dir: str = CHROMA_PERSIST_DIR):
    return Chroma(
        embedding_function=get_embeddings(),
        collection_name=COLLECTION_NAME,
        persist_directory=persist_dir,
    )
