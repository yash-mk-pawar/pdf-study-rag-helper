# 📚 PDF Study & Exam Prep Helper: RAG Document Q&A System

A modular Retrieval-Augmented Generation (RAG) document Q&A system built with Python, LangChain, ChromaDB, and local Ollama models (`llama3.2` and `nomic-embed-text`). It parses study PDFs, chunks text with page-level metadata, and uses a similarity distance threshold to return verifiable citations or a safe fallback response.

## 🎯 Problem Statement

Revising from long lecture notes and technical PDFs often means jumping between pages to find specific definitions or concepts. This tool indexes study PDFs locally so you can ask questions and receive concise answers backed by exact source filenames and page numbers—without relying on paid APIs or letting the model guess outside the notes.

## 🛠️ Tech Stack

* **Language & Orchestration:** Python, LangChain (`PyPDFLoader`, `RecursiveCharacterTextSplitter`)
* **Vector Database:** ChromaDB (persistent local storage)
* **Local LLM & Embeddings:** Ollama (`llama3.2`, `nomic-embed-text`)

## 📂 Project Structure

```text
pdf_study_rag_helper/
├── Scripts/
│   ├── __init__.py
│   ├── config.py          # Paths, model names, chunking & threshold settings
│   ├── ingest.py          # PDF loading, page metadata normalization & chunking
│   ├── vectorstore.py     # Ollama embeddings & ChromaDB persistence
│   ├── rag_chain.py       # Retrieval, threshold guard, citations & LLM prompt
│   └── run_query.py       # CLI entry point for indexing & sample queries
├── study_pdfs/            # Place your study PDFs here
├── pdf_study_helper.ipynb # Interactive notebook version
├── requirements.txt
├── .gitignore
├── PROJECT_EXPLAINER.md
└── README.md
```

## ⚙️ How It Works

1. **PDF Ingestion (`Scripts/ingest.py`):** Loads PDFs using `PyPDFLoader`, attaches normalized `source_file` and 1-indexed `page_number` metadata, and splits text into overlapping chunks (`chunk_size=600`, `chunk_overlap=100`).
2. **Vector Indexing (`Scripts/vectorstore.py`):** Embeds chunks using `nomic-embed-text` and persists them to a local ChromaDB collection (`./chroma_study_db`).
3. **Grounded Q&A & Fallback (`Scripts/rag_chain.py`):**
   * Retrieves the top `k` chunks with L2 distance scores.
   * Filters out weak matches exceeding `MAX_DISTANCE_THRESHOLD = 0.85`.
   * Deduplicates `(source_file, page_number)` citations and prompts `llama3.2` to answer strictly from the retrieved context—or return `"Not found in context."` if nothing qualifies.

## 🚀 Setup & Run

1. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

2. **Pull local Ollama models:** Make sure [Ollama](https://ollama.com/) is installed and running locally, then run:

   ```bash
   ollama pull llama3.2
   ollama pull nomic-embed-text
   ```

3. **Add your study PDF:** Place your PDF inside `study_pdfs/` and update `PDF_FILES` in `Scripts/config.py` if using a different filename.

4. **Run the modular script:** From the `pdf_study_rag_helper/` root folder, execute:

   ```bash
   python -m Scripts.run_query
   ```

## 🧪 Example Output

Tested against `MCP_Server_and_Prompt_Engineering_Complete_Notes.pdf`:

* **✅ In-scope query:** *"What is prompt engineering?"*

  > Prompt engineering is the practice of designing, testing, and refining prompts so the AI model produces responses that better meet a task's requirements.\
  > **Sources:** `MCP_Server_and_Prompt_Engineering_Complete_Notes.pdf (Page 10, distance=0.297)`, `(Page 17, distance=0.532)`

* **🚫 Out-of-scope query:** *"What is the capital of Australia?"*

  > Not found in context.\
  > **Sources:** No chunks met the similarity threshold.