# RAG Document Assistant

A local Retrieval-Augmented Generation (RAG) system that lets you upload documents and chat with them using AI. Built with Claude, ChromaDB, and sentence-transformers.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-red)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-green)
![Claude](https://img.shields.io/badge/Claude-Haiku-orange)

---

## How It Works

```
User uploads PDF/DOCX/TXT
        ↓
Document is parsed and split into overlapping chunks
        ↓
Each chunk is embedded using sentence-transformers (all-MiniLM-L6-v2)
        ↓
Embeddings are stored in ChromaDB (local persistent vector store)
        ↓
User asks a question → query is embedded → top-k similar chunks retrieved
        ↓
Retrieved chunks + question sent to Claude claude-haiku-4-5 → streamed answer with citations
```

## Features

- **Multi-format support** — PDF, DOCX, TXT, Markdown
- **Local embeddings** — `all-MiniLM-L6-v2` via sentence-transformers (no external embedding API needed)
- **Persistent vector store** — ChromaDB stores indexed documents across sessions
- **Streaming responses** — Real-time token streaming from Claude
- **Source citations** — Responses reference the exact document they drew from
- **Conversation memory** — Maintains context across multiple turns
- **Deduplication** — Re-uploading the same file doesn't re-index it

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/your-username/rag-document-assistant.git
cd rag-document-assistant
```

### 2. Create a virtual environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set your API key

```bash
cp .env.example .env
# Edit .env and add your Anthropic API key
```

Get a free API key at [console.anthropic.com](https://console.anthropic.com).

### 5. Run the app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Project Structure

```
rag-document-assistant/
├── app.py                   # Streamlit UI and app entrypoint
├── src/
│   ├── document_loader.py   # Parses PDF/DOCX/TXT and chunks text
│   ├── embeddings.py        # Sentence-transformer embedding wrapper
│   ├── vector_store.py      # ChromaDB operations (add, search, clear)
│   └── rag_chain.py         # RAG pipeline: retrieval + Claude streaming
├── data/                    # Drop documents here (gitignored)
├── requirements.txt
├── .env.example
└── .gitignore
```

## Configuration

| Setting | Default | Description |
|---|---|---|
| `chunk_size` | 800 words | Words per chunk |
| `overlap` | 150 words | Overlap between adjacent chunks |
| `n_results` | 5 | Number of chunks retrieved per query |
| LLM model | `claude-haiku-4-5-20251001` | Fast and cost-efficient |

These can be adjusted in `src/document_loader.py` and `src/rag_chain.py`.

## Tech Stack

| Component | Library |
|---|---|
| UI | Streamlit |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Vector Store | ChromaDB |
| LLM | Anthropic Claude claude-haiku-4-5 |
| PDF Parsing | pdfplumber |
| DOCX Parsing | python-docx |

## License

MIT
