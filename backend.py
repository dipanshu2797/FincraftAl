# backend.py
"""
Backend utilities for Odin Assistant

Features:
- Builds separate vectorstores for documents and videos from chroma_db JSONL files
- Uses SentenceTransformerEmbeddings (cached)
- Uses ChatOllama as LLM (configurable via env)
- Provides retrieval helpers get_doc_retriever(), get_video_retriever()
- Provides summarize_transcript_refine() - map (segment summaries) + reduce (aggregate)
- Implements cross-encoder reranker integration (optional) using sentence-transformers.CrossEncoder
  - retrieves a larger candidate set (RERANK_CANDIDATES), reranks with cross-encoder, returns top_k
"""

import os
import json
from functools import lru_cache
from typing import List, Optional, Tuple
from pathlib import Path

# LangChain / community imports
from langchain.schema import Document

# Embeddings: sentence-transformers through langchain-community wrapper
try:
    from langchain_community.embeddings import SentenceTransformerEmbeddings
except Exception:
    # fallback import path for other versions
    from langchain.embeddings import SentenceTransformerEmbeddings

# Vectorstore imports: prefer FAISS, fallback to Chroma, fallback to SKLearnVectorStore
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
    # as last fallback, attempt import from langchain (older naming)
    try:
        from langchain.vectorstores import SKLearnVectorStore
    except Exception:
        SKLearnVectorStore = None

# Chat model (Ollama)
try:
    from langchain_community.chat_models import ChatOllama
except Exception:
    # fallback import path may vary depending on langchain version
    from langchain.chat_models import ChatOpenAI as ChatOllama  # placeholder fallback if Ollama not available

# Chain/phrasers
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

# Optional reranker (cross-encoder)
try:
    from sentence_transformers import CrossEncoder
    CROSS_ENCODER_AVAILABLE = True
except Exception:
    CROSS_ENCODER_AVAILABLE = False

# -------------------
# Configuration (via env)
# -------------------
CHROMA_DIR = os.environ.get("CHROMA_PERSIST_DIR", "chroma_db")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "all-mpnet-base-v2")
RETRIEVE_K = int(os.environ.get("RETRIEVE_K", "5"))
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "mistral")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
NUM_CTX = int(os.environ.get("NUM_CTX", "4096"))
NUM_PREDICT = int(os.environ.get("NUM_PREDICT", "512"))
NUM_GPU = int(os.environ.get("NUM_GPU", "0"))
TEMP = float(os.environ.get("TEMP", "0.12"))
# Reranker settings
RERANK_MODEL = os.environ.get("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
RERANK_CANDIDATES = int(os.environ.get("RERANK_CANDIDATES", "30"))

# -------------------
# Helpers to load jsonl -> Documents
# -------------------
def _load_jsonl(path: str) -> List[Document]:
    docs = []
    if not os.path.exists(path):
        return docs
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
                docs.append(Document(page_content=obj.get("text", ""), metadata=obj.get("metadata", {})))
            except Exception:
                continue
    return docs

# -------------------
# Embedding model (cached)
# -------------------
@lru_cache(maxsize=1)
def get_embedding():
    """
    Return SentenceTransformerEmbeddings instance (cached).
    Change EMBED_MODEL env to use different embedding.
    """
    return SentenceTransformerEmbeddings(model_name=EMBED_MODEL)

# -------------------
# Vectorstore builders (cached)
# -------------------
@lru_cache(maxsize=1)
def get_doc_vectorstore():
    """
    Build/load document vectorstore from CHROMA_DIR/chunks.jsonl
    Returns a vectorstore object with .as_retriever() API.
    """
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
    # Fallback: SKLearnVectorStore
    if SKLearnVectorStore is not None:
        return SKLearnVectorStore.from_documents(docs, embedding=emb)
    raise RuntimeError("No suitable vectorstore backend available (FAISS/Chroma/SKLearn).")

@lru_cache(maxsize=1)
def get_video_vectorstore():
    """
    Build/load video vectorstore from CHROMA_DIR/video_chunks.jsonl
    Returns None if no video chunks exist.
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
# Retriever helpers
# -------------------
def get_doc_retriever(k: Optional[int] = None):
    vs = get_doc_vectorstore()
    return vs.as_retriever(search_kwargs={"k": k or RETRIEVE_K})

def get_video_retriever(k: Optional[int] = None):
    vs = get_video_vectorstore()
    if vs is None:
        return None
    return vs.as_retriever(search_kwargs={"k": k or RETRIEVE_K})

# -------------------
# LLM wrapper
# -------------------
@lru_cache(maxsize=1)
def get_llm():
    """
    Return ChatOllama instance configured via env vars.
    Requires Ollama server running and langchain-community ChatOllama available.
    """
    # ChatOllama signature: model, base_url, temperature, num_ctx, num_predict, num_gpu
    try:
        return ChatOllama(
            model=os.environ.get("OLLAMA_MODEL", OLLAMA_MODEL),
            base_url=os.environ.get("OLLAMA_BASE_URL", OLLAMA_BASE_URL),
            temperature=TEMP,
            num_ctx=NUM_CTX,
            num_predict=NUM_PREDICT,
            num_gpu=NUM_GPU,
        )
    except Exception as e:
        # If Ollama is not available, raise informative error
        raise RuntimeError(f"Failed to create ChatOllama: {e}")

# -------------------
# Reranker: CrossEncoder integration
# -------------------
@lru_cache(maxsize=1)
def get_reranker():
    """
    Load CrossEncoder model (cached). Raises if not available.
    """
    if not CROSS_ENCODER_AVAILABLE:
        raise RuntimeError("CrossEncoder not available. Install 'sentence-transformers'.")
    device = "cuda" if NUM_GPU != 0 else "cpu"
    try:
        # RERANK_MODEL from env (Hugging Face model id)
        model = CrossEncoder(RERANK_MODEL, device=device)
        return model
    except Exception as e:
        raise RuntimeError(f"Failed to load reranker model {RERANK_MODEL}: {e}")


def rerank_documents(query: str, docs: List[Document], top_k: int = 5) -> List[Tuple[Document, float]]:
    """
    Re-rank candidates using CrossEncoder.
    Returns list of (Document, score) sorted desc by score (limited to top_k).
    If reranker not available, returns docs with score 0.0.
    """
    if not docs:
        return []
    if not CROSS_ENCODER_AVAILABLE:
        # fallback - return first top_k
        return [(d, 0.0) for d in docs[:top_k]]

    reranker = get_reranker()
    texts = [d.page_content for d in docs]
    pairs = [[query, t] for t in texts]
    # predict gives numpy array of scores
    scores = reranker.predict(pairs, convert_to_numpy=True)
    scored = list(zip(docs, [float(s) for s in scores]))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]

# -------------------
# Transcript summarization: segment -> per-segment summaries -> aggregate
# -------------------
SEG_SUMMARY_PROMPT = PromptTemplate.from_template(
    "You are an expert note-taker. Summarize the following short transcript segment in 2-4 concise bullet points focusing on facts, decisions and action items.\n\nSegment:\n{segment}\n\nBullets:\n"
)

AGGREGATE_PROMPT = PromptTemplate.from_template(
    "You are an expert summarizer. Given the segment summaries below, produce a clean executive summary with: WHAT HAPPENED, WHO IS AFFECTED, KEY ACTION ITEMS, and any DEADLINES. Use bullets and be concise.\n\nSegment summaries:\n{segment_summaries}\n\nExecutive summary:\n"
)


def summarize_transcript_refine(llm, transcript_text: str, segments_json_path: Optional[str] = None) -> str:
    """
    Summarize a long transcript by summarizing each short segment (map) and then aggregating.
    If segments_json_path is provided (created by the ingest pipeline), that will be used as segment boundaries.
    """
    seg_texts = []
    if segments_json_path and os.path.exists(segments_json_path):
        try:
            j = json.loads(open(segments_json_path, "r", encoding="utf-8").read())
            seg_texts = [it.get("text", "") for it in j if it.get("text")]
        except Exception:
            seg_texts = []
    # fallback split by char windows
    if not seg_texts:
        s = transcript_text or ""
        maxc = 2000
        i = 0
        while i < len(s):
            seg_texts.append(s[i : i + maxc])
            i += maxc

    # summarize each segment with LLMChain (map)
    seg_chain = LLMChain(llm=llm, prompt=SEG_SUMMARY_PROMPT)
    seg_summaries = []
    for seg in seg_texts:
        try:
            out = seg_chain.invoke({"segment": seg})
            text = out.get("text") or out.get("result") or str(out)
        except Exception:
            # fallback: take first 400 chars
            text = seg[:400]
        seg_summaries.append(text.strip())

    # aggregate summaries (reduce)
    agg_chain = LLMChain(llm=llm, prompt=AGGREGATE_PROMPT)
    joined = "\n\n".join(f"{i+1}. {s}" for i, s in enumerate(seg_summaries))
    try:
        outagg = agg_chain.invoke({"segment_summaries": joined})
        return outagg.get("text") or outagg.get("result") or str(outagg)
    except Exception:
        return joined

# -------------------
# Find related items (supports reranking)
# -------------------
def find_related_items(query_text: str, top_k: int = 5, scope: str = "video") -> List[dict]:
    """
    Find related documents/videos for a given query.
    scope: 'video' | 'docs' | 'both'
    Returns list of dict: {source, snippet, type, score (if reranked)}
    """
    results = []

    candidate_k = max(RERANK_CANDIDATES, top_k)  # number of semantic candidates to fetch

    # Helper to run retrieve+rerank for a vectorstore
    def _retrieve_and_rerank(vs, typ: str):
        if vs is None:
            return []
        # Build retriever with candidate_k
        retr = vs.as_retriever(search_kwargs={"k": candidate_k})
        candidates = retr.get_relevant_documents(query_text)
        if not candidates:
            return []
        if CROSS_ENCODER_AVAILABLE:
            ranked = rerank_documents(query_text, candidates, top_k=top_k)
            out = [{"source": d.metadata.get("source_file", "unknown"), "snippet": d.page_content[:600], "type": typ, "score": float(sc)} for d, sc in ranked]
            return out
        else:
            out = [{"source": d.metadata.get("source_file", "unknown"), "snippet": d.page_content[:600], "type": typ} for d in candidates[:top_k]]
            return out

    if scope in ("video", "both"):
        v_vs = get_video_vectorstore()
        if v_vs:
            results.extend(_retrieve_and_rerank(v_vs, "video"))

    if scope in ("docs", "both"):
        d_vs = get_doc_vectorstore()
        if d_vs:
            results.extend(_retrieve_and_rerank(d_vs, "doc"))

    # If both scopes, we might want to sort by score if available
    if results and CROSS_ENCODER_AVAILABLE:
        # ensure items have 'score'; if not, give -inf
        results_sorted = sorted(results, key=lambda x: x.get("score", float("-inf")), reverse=True)
        return results_sorted[:top_k]
    return results[:top_k]

# -------------------
# Convenience small API for retrieval-only (no reranker)
# -------------------
def doc_search(query_text: str, k: Optional[int] = None) -> List[Document]:
    retr = get_doc_retriever(k=k)
    return retr.get_relevant_documents(query_text)

def video_search(query_text: str, k: Optional[int] = None) -> Optional[List[Document]]:
    retr = get_video_retriever(k=k)
    if retr is None:
        return None
    return retr.get_relevant_documents(query_text)


# -------------------
# End of backend.py
# -------------------
