from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


from Scripts.config import CHUNK_OVERLAP, CHUNK_SIZE

def load_and_split_pdfs(
    pdf_paths: list[str],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
):
    all_docs = []
    for path in pdf_paths:
        loader = PyPDFLoader(path)
        pages = loader.load()
        for doc in pages:
            doc.metadata["source_file"] = path.split("/")[-1]
            doc.metadata["page_number"] = doc.metadata.get("page", 0) + 1
        all_docs.extend(pages)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(all_docs)
