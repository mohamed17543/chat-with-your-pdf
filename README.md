# 📄 Chat with your PDF (RAG)

**[Live demo](https://chat-with-your-pdf-rag.streamlit.app)**

A simple Retrieval-Augmented Generation (RAG) app. Upload a PDF, ask questions in a chat interface, and get answers based **only on the file's content**, with the source pages shown under each answer.

## How it works

```
PDF → pages → chunks → embeddings → ChromaDB
                                        ↑
Question → embedding → top-k similar chunks → Gemini → Answer + sources
```

1. **Load**: extract text from each page with `pypdf`.
2. **Chunk**: split each page into ~500-character pieces (50 overlap), keeping the page number.
3. **Embed**: convert chunks to vectors with `all-MiniLM-L6-v2` (sentence-transformers).
4. **Store**: save vectors, text and page metadata in ChromaDB.
5. **Retrieve**: embed the question and fetch the closest chunks.
6. **Generate**: send the chunks and the question to Gemini, which answers from the context only.

## Tech stack

| Part | Tool |
|---|---|
| PDF parsing | pypdf |
| Chunking | langchain-text-splitters |
| Embeddings | sentence-transformers |
| Vector DB | ChromaDB (in-memory, one collection per user session) |
| LLM | Google Gemini API |
| UI | Streamlit |

## Project structure

```
chat_with_bdf/
├── app.py                  # Streamlit chat UI
├── requirements.txt
├── .env                   
└── src/
    ├── __init__.py
    └── modules/
        ├── __init__.py
        ├── data.py         # load_pdf, make_chunks
        ├── model.py        # embedding model, embed_chunks
        ├── Vectordb.py     # ChromaDB collection, store_chunks
        ├── retrieve.py     # retrieve
        └── llm.py          # build_prompt, answer (Gemini)
```

## Setup

```bash
# 1. create and activate a virtual environment
python -m venv RAG_env
RAG_env\Scripts\activate          # Windows
# source RAG_env/bin/activate     # Linux / macOS

# 2. install dependencies
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

Get a free API key from [Google AI Studio](https://aistudio.google.com).

## Run

```bash
streamlit run app.py
```

Then upload a PDF from the sidebar and start asking questions.

## Notes

- Scanned PDFs (images) return empty text. They need OCR first (e.g. `pytesseract`).
- The default embedding model works best with English. For Arabic content use `paraphrase-multilingual-MiniLM-L12-v2`.
- Gemini model names change over time. If you get a `404 NOT_FOUND`, update `GEMINI_MODEL` in `.env`.
- Uploading a new PDF replaces your previous one. Each user session has its own collection, and nothing is kept after the app restarts.

## Ideas for improvement

- Support multiple PDFs at once
- Conversation memory (use previous messages as context)
- Experiment with chunk size and overlap
- Streaming answers
- Re-ranking retrieved chunks
