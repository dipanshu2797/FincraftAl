# Odin AI Assistant — Local (High-Memory)  
_A local RAG assistant for Odin features & docs. Supports multi-format docs, video transcription, separate video index, and exportable summaries._

---

## Quick summary / architecture

- `ingest.py`  
  - Ingests documents (`data/`) -> `chroma_db/chunks.jsonl` (doc chunks).  
  - Ingests **videos placed into** `data/video_data/` -> `chroma_db/video_chunks.jsonl` (video transcript chunks) and `chroma_db/*.transcript.txt`.  
  - Uses `faster-whisper` (optional GPU) to transcribe videos.  
  - Uses `langchain` loaders to parse PDF, DOCX, TXT, CSV, XLSX, PPTX, ODT, etc.

- `backend.py`  
  - Builds two separate vectorstores: **docs** and **videos**. FAISS preferred; Chroma fallback; SKLearn fallback.  
  - Provides `get_doc_retriever()` and `get_video_retriever()`.  
  - Includes `summarize_transcript_refine()` — map (segment summaries) + reduce (aggregate) pipeline for accurate video summaries.  
  - Includes `find_related_items(query, scope='video'|'docs'|'both')`.

- `app.py` (Streamlit)  
  - Tabs: Chat (RAG/Refine), Compare, Recent, PDF Summarize, Video.  
  - Video tab only queries the **video** vectorstore by default.  
  - Upload UI saves to `data/` (for documents) or chosen video folder (for video).

---

## Quick setup (Windows)

1. Create & activate venv:
```powershell
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
