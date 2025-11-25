# backend.py
"""
Backend utilities for Odin Assistant (no reranker, fast video summary)

Features:
- Builds vectorstore for documents (and optional video vectorstore, unused in Option 1)
- Uses SentenceTransformerEmbeddings (cached)
- Uses ChatOllama as LLM (Mistral via Ollama)
- Fast transcript summarization for a single selected video
"""

import os
import json
from functools import lru_cache
from typing import List, Optional

from langchain.schema import Document

# Embeddings
try:
    from langchain_community.embeddings import SentenceTransformerEmbeddings
except Exception:
    from langchain.embeddings import SentenceTransformerEmbeddings

# Vectorstores: prefer FAISS, fallback Chroma, fallback SKLearn
V_FAISS = False
V_CHROMA = False

try:
    from langchain_community.vectorstores import FAISS
    V_FAISS = True
except Exception:
    V_FAISS = False

try:
    from langchain_community.vectorstores import Chroma
    V_CHROMA = True
except Exception:
    V_CHROMA = False

try:
    from langchain_community.vectorstores import SKLearnVectorStore
except Exception:
    try:
        from langchain.vectorstores import SKLearnVectorStore
    except Exception:
        SKLearnVectorStore = None

# Chat model (Ollama)
try:
    from langchain_community.chat_models import ChatOllama
except Exception as e:
    raise ImportError(
        "ChatOllama not available. Install langchain-community>=0.2.9. "
        f"Original error: {e}"
    )

from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

# -------------------
# Configuration via env
# -------------------
CHROMA_DIR = os.environ.get("CHROMA_PERSIST_DIR", "chroma_db")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "all-mpnet-base-v2")
RETRIEVE_K = int(os.environ.get("RETRIEVE_K", "5"))

OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "mistral")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
NUM_CTX = int(os.environ.get("NUM_CTX", "4096"))
NUM_PREDICT = int(os.environ.get("NUM_PREDICT", "512"))
NUM_GPU = int(os.environ.get("NUM_GPU", "1"))   # you have RTX 3060 -> use GPU by default
TEMP = float(os.environ.get("TEMP", "0.12"))

# -------------------
# JSONL loader
# -------------------
def _load_jsonl(path: str) -> List[Document]:
    docs: List[Document] = []
    if not os.path.exists(path):
        return docs
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
                docs.append(
                    Document(
                        page_content=obj.get("text", ""),
                        metadata=obj.get("metadata", {}),
                    )
                )
            except Exception:
                continue
    return docs

# -------------------
# Embedding model (cached)
# -------------------
@lru_cache(maxsize=1)
def get_embedding():
    """Return SentenceTransformerEmbeddings instance (cached)."""
    return SentenceTransformerEmbeddings(model_name=EMBED_MODEL)

# -------------------
# Vectorstores (docs only used in Option 1)
# -------------------
@lru_cache(maxsize=1)
def get_doc_vectorstore():
    """Document vectorstore from chroma_db/chunks.jsonl."""
    path = os.path.join(CHROMA_DIR, "chunks.jsonl")
    docs = _load_jsonl(path)
    if not docs:
        raise FileNotFoundError(f"No document chunks found at {path}. Run ingest.py first.")
    emb = get_embedding()

    if V_FAISS:
        return FAISS.from_documents(docs, embedding=emb)
    if V_CHROMA:
        persist_dir = os.path.join(CHROMA_DIR, "chroma_docs")
        vs = Chroma.from_documents(docs, embedding=emb, persist_directory=persist_dir)
        try:
            vs.persist()
        except Exception:
            pass
        return vs
    if SKLearnVectorStore is not None:
        return SKLearnVectorStore.from_documents(docs, embedding=emb)

    raise RuntimeError("No suitable vectorstore backend available (FAISS/Chroma/SKLearn).")


@lru_cache(maxsize=1)
def get_video_vectorstore():
    """
    Video vectorstore from chroma_db/video_chunks.jsonl.
    Not used in Option 1 (we only summarize the selected video),
    but kept for future extensions.
    """
    path = os.path.join(CHROMA_DIR, "video_chunks.jsonl")
    docs = _load_jsonl(path)
    if not docs:
        return None
    emb = get_embedding()

    if V_FAISS:
        return FAISS.from_documents(docs, embedding=emb)
    if V_CHROMA:
        persist_dir = os.path.join(CHROMA_DIR, "chroma_video")
        vs = Chroma.from_documents(docs, embedding=emb, persist_directory=persist_dir)
        try:
            vs.persist()
        except Exception:
            pass
        return vs
    if SKLearnVectorStore is not None:
        return SKLearnVectorStore.from_documents(docs, embedding=emb)

    raise RuntimeError("No suitable vectorstore backend available (FAISS/Chroma/SKLearn).")

# -------------------
# Retrievers (docs only)
# -------------------
def get_doc_retriever(k: int | None = None):
    vs = get_doc_vectorstore()
    return vs.as_retriever(search_kwargs={"k": k or RETRIEVE_K})


def get_video_retriever(k: int | None = None):
    vs = get_video_vectorstore()
    if vs is None:
        return None
    return vs.as_retriever(search_kwargs={"k": k or RETRIEVE_K})

# -------------------
# LLM (ChatOllama)
# -------------------
@lru_cache(maxsize=1)
def get_llm():
    """Return ChatOllama instance configured via env."""
    return ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=TEMP,
        num_ctx=NUM_CTX,
        num_predict=NUM_PREDICT,
        num_gpu=NUM_GPU,
    )

# -------------------
# FAST transcript summarization (Option 1 behavior)
# -------------------

# Single prompt – one LLM call only (very fast on RTX 3060)
VIDEO_SUMMARY_PROMPT = PromptTemplate.from_template(
    """
You are an expert Odin product trainer.

You are given a transcript of **one training / demo video**.
Write a **short, clear executive summary** with these sections:

1. **What This Video Covers**
2. **Key Features / Concepts Explained**
3. **Who Should Watch / When To Use It**
4. **Step-by-step Workflow (if mentioned)**
5. **Action Items or Next Steps**

Use bullet points where helpful. Be concise but capture all important information.

Transcript (may be truncated if very long):
----------------
{content}
----------------

Executive summary:
"""
)

def summarize_transcript_fast(
    llm,
    transcript_text: str,
    max_chars: int = 16000,
) -> str:
    """
    Fast summarization of a single video transcript:
    - Truncate to ~16k characters (fits into Mistral context even with prompt)
    - Use a single LLM call with a strong summarization prompt
    - No retrieval, no reranker, no multi-step chains
    """

    text = (transcript_text or "").strip()
    if not text:
        return "Transcript is empty or missing."

    # Hard truncate long transcripts but keep both beginning and end for context.
    if len(text) > max_chars:
        half = max_chars // 2
        head = text[:half]
        tail = text[-half:]
        text = head + "\n\n...[middle of transcript omitted for brevity]...\n\n" + tail

    chain = LLMChain(llm=llm, prompt=VIDEO_SUMMARY_PROMPT)
    try:
        out = chain.invoke({"content": text})
        return out.get("text") or out.get("result") or str(out)
    except Exception as e:
        return f"[Video summary failed: {e}]"

# Backwards-compatible name so app.py can import summarize_transcript
def summarize_transcript(llm, transcript_text: str, segments_json_path: Optional[str] = None) -> str:
    """
    Wrapper kept for compatibility. Ignores segments_json_path in Option 1
    and just calls the fast summarizer.
    """
    return summarize_transcript_fast(llm, transcript_text)
