# AI-Powered Document Assistant using RAG

Upload company PDFs (HR policy, handbook, leave/insurance policy) and ask questions in natural language.
Answers are generated only from the documents, with file and page references.

**Tech stack:** Python, Streamlit, LangChain, Google Gemini (also supports OpenAI / Azure OpenAI), FAISS, pypdf, Git

## Architecture
```
PDF upload -> pypdf extraction -> text cleaning -> RecursiveCharacterTextSplitter (1000/150)
   -> embeddings -> FAISS index (persisted to ./faiss_index_gemini)

Question -> (follow-up rewrite) -> embed -> top-5 similarity search -> relevance threshold
   -> grounded prompt -> LLM -> answer + sources (file, page)
```

## Run
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                  # add GOOGLE_API_KEY
streamlit run app.py
```

## Feature checklist
| # | Feature | Where |
|---|---------|-------|
| 1 | Multiple PDF upload | `app.py` (file_uploader) |
| 2 | Extraction + preprocessing | `load_pdf`, `clean_text` |
| 3 | Chunking | `RecursiveCharacterTextSplitter` |
| 4-5 | Embeddings + vector DB | `get_embeddings`, FAISS (saved to disk) |
| 6 | Retrieval | `similarity_search_with_score` (top-k) |
| 7 | LLM answers | `ANSWER_PROMPT` with `temperature=0` |
| 8 | Source + page references | `Source` objects shown in expanders |
| 9 | Answer not available | Distance threshold + `NOT_FOUND` instruction in prompt |

## Known limitations / ideas
- Scanned PDFs have no text layer (needs OCR, e.g. pytesseract).
- Tune `MAX_DISTANCE`, `CHUNK_SIZE`, `TOP_K` per document set.
- Next steps: swap to ChromaDB, add reranking, per-document delete, evaluation set (RAGAS), auth.
