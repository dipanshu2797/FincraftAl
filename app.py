# app.py
"""
Streamlit UI:
- 💬 Chat (RAG using refine chain)
- 🆚 Compare
- 📰 Recent
- 📄 PDF Summarize (with 'Index now' button)
- 🎥 Video (Option 1: summarize only selected video, with 'Index now' for video)
"""

import os
import sys
import subprocess
import tempfile
from pathlib import Path

import streamlit as st

from backend import (
    get_doc_retriever,
    get_video_retriever,   # not used heavily in Option 1 but kept for future
    get_llm,
    summarize_transcript,  # fast video summary (wrapper)
)

from langchain.chains import RetrievalQA


# ----------------- helper to run ingest.py from inside app -----------------
def run_ingest_from_app():
    """Run ingest.py from inside Streamlit to index new/changed docs & videos."""
    cmd = [
        sys.executable,
        "ingest.py",
        "--data_dir", "data",
        "--video_data_dir", "data/video_data",
        "--persist_dir", "chroma_db",
        "--chunk_size", "600",
        "--chunk_overlap", "200",
        "--workers", "6",
        "--whisper_model", "small",
    ]
    try:
        subprocess.run(cmd, check=False)
        return True, "Index updated successfully."
    except Exception as e:
        return False, f"Ingest failed: {e}"


# ----------------- Streamlit config -----------------
st.set_page_config(page_title="Odin Assistant — Local", layout="wide")
st.title("Odin Assistant — Model: " + os.environ.get("OLLAMA_MODEL", "mistral"))

# ----------------- cached backends -----------------
@st.cache_resource
def cached_doc_retriever():
    return get_doc_retriever()

@st.cache_resource
def cached_video_retriever():
    try:
        return get_video_retriever()
    except Exception:
        return None

@st.cache_resource
def cached_llm():
    return get_llm()

doc_retriever = cached_doc_retriever()
video_retriever = cached_video_retriever()
llm = cached_llm()

tabs = st.tabs(["💬 Chat", "🆚 Compare", "📰 Recent", "📄 PDF Summarize", "🎥 Video"])

# ======================================================================
# 💬 Chat tab
# ======================================================================
with tabs[0]:
    st.header("Chat (RAG)")
    q = st.text_input("Ask a question about your indexed docs...")
    k = st.slider("Retrieve K", 1, 10, value=7)
    if st.button("Ask") and q.strip():
        with st.spinner("Retrieving and generating answer..."):
            qa = RetrievalQA.from_chain_type(
                llm=llm,
                retriever=doc_retriever,
                chain_type="refine",
                return_source_documents=True,
                chain_type_kwargs={"return_intermediate_steps": False},
            )
            try:
                res = qa.invoke({"query": q})
            except Exception as e:
                st.error(f"QA failed: {e}")
                res = {}
        ans = res.get("result") or res.get("text") or str(res)
        st.markdown("### Answer")
        st.write(ans)
        st.markdown("### Sources")
        for i, d in enumerate(res.get("source_documents", [])[:k], start=1):
            st.write(f"{i}. {d.metadata.get('source_file', 'unknown')}")

# ======================================================================
# 🆚 Compare tab
# ======================================================================
with tabs[1]:
    st.header("Compare two indexed documents")
    manifest_path = Path("chroma_db") / "index_manifest.txt"
    files = []
    if manifest_path.exists():
        files = [l.strip() for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not files:
        st.info("No documents indexed. Run ingest (via buttons in PDF/Video tabs) to populate chunks.jsonl.")
    else:
        a = st.selectbox("Document A", files, index=0)
        b = st.selectbox("Document B", files, index=1 if len(files) > 1 else 0)
        if st.button("Compare A vs B"):
            with st.spinner("Generating comparison..."):
                try:
                    text_a = Path(a).read_text(encoding="utf-8", errors="ignore") if Path(a).exists() else ""
                    text_b = Path(b).read_text(encoding="utf-8", errors="ignore") if Path(b).exists() else ""
                except Exception:
                    text_a, text_b = "", ""
                from langchain.prompts import PromptTemplate
                from langchain.chains import LLMChain
                prompt = (
                    "Compare the two documents. A:\n"
                    f"{text_a}\n\nB:\n{text_b}\n\n"
                    "Provide: (1) Key differences, (2) Who is impacted, (3) Action items."
                )
                P = PromptTemplate.from_template(
                    "You are an expert analyst. {prompt}\n\nComparison:"
                )
                chain = LLMChain(llm=llm, prompt=P)
                out = chain.invoke({"prompt": prompt})
                result_text = out.get("text") or out.get("result") or str(out)
                st.write(result_text)
                st.download_button("Download comparison", result_text, file_name="comparison_summary.txt")

# ======================================================================
# 📰 Recent tab
# ======================================================================
with tabs[2]:
    st.header("Summarize recent documents")
    manifest_path = Path("chroma_db") / "index_manifest.txt"
    files = [l.strip() for l in manifest_path.read_text(encoding="utf-8").splitlines()] if manifest_path.exists() else []
    if not files:
        st.info("No files indexed.")
    else:
        files_sorted = sorted(
            files,
            key=lambda p: Path(p).stat().st_mtime if Path(p).exists() else 0,
            reverse=True,
        )
        n = st.slider("How many recent documents", 1, 20, 5)
        selected = files_sorted[:n]
        if st.button("Summarize recent files"):
            from langchain.prompts import PromptTemplate
            from langchain.chains import LLMChain
            with st.spinner("Summarizing..."):
                for f in selected:
                    try:
                        raw = Path(f).read_text(encoding="utf-8", errors="ignore") if Path(f).exists() else ""
                    except Exception:
                        raw = ""
                    P = PromptTemplate.from_template(
                        "Summarize the following document in bullets (what changed, who is affected, actions):\n\n{content}\n\nSummary:"
                    )
                    chain = LLMChain(llm=llm, prompt=P)
                    try:
                        out = chain.invoke({"content": raw})
                        summary_text = out.get("text") or out.get("result") or str(out)
                    except Exception as e:
                        summary_text = f"[Failed to summarize {f}: {e}]"
                    st.markdown(f"#### {Path(f).name}")
                    st.write(summary_text)
                    st.download_button(
                        "Download",
                        summary_text,
                        file_name=f"{Path(f).stem}_summary.txt",
                        key=f"dl_{f}",
                    )

# ======================================================================
# 📄 PDF Summarize tab (with 'Index now' button)
# ======================================================================
with tabs[3]:
    st.header("Summarize a PDF (pick indexed or upload)")

    st.subheader("Upload documents (will be saved to data/)")
    uploaded_docs = st.file_uploader(
        "Upload PDF/docx/txt/pptx/xlsx (they will be saved to data/ and can be indexed now).",
        accept_multiple_files=True,
        key="multi_docs_upload",
    )
    if uploaded_docs:
        saved = []
        data_dir = Path("data")
        data_dir.mkdir(parents=True, exist_ok=True)
        for uf in uploaded_docs:
            dest = data_dir / uf.name
            dest.write_bytes(uf.getbuffer())
            saved.append(str(dest))
        st.success(f"Saved {len(saved)} files to data/.")

        if st.button("Index uploaded documents now"):
            with st.spinner("Indexing documents & videos (ingest.py)..."):
                ok, msg = run_ingest_from_app()
            if ok:
                st.success(msg)
            else:
                st.error(msg)

    st.markdown("---")

    manifest = Path("chroma_db") / "index_manifest.txt"
    pdfs = [
        l.strip()
        for l in manifest.read_text(encoding="utf-8").splitlines()
        if l.strip().lower().endswith(".pdf")
    ] if manifest.exists() else []

    uploaded_pdf = st.file_uploader(
        "Or upload a single PDF to summarize immediately (without indexing)",
        type=["pdf"],
        accept_multiple_files=False,
        key="single_pdf",
    )

    choice = None
    if uploaded_pdf:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
        tmp.write(uploaded_pdf.read())
        tmp.flush()
        choice = tmp.name
    elif pdfs:
        choice = st.selectbox("Pick indexed PDF to summarize", pdfs, index=0)

    if choice and st.button("Summarize PDF"):
        from langchain.prompts import PromptTemplate
        from langchain.chains import LLMChain
        with st.spinner("Summarizing PDF..."):
            try:
                raw = Path(choice).read_text(encoding="utf-8", errors="ignore") if Path(choice).exists() else ""
            except Exception:
                raw = ""
            P = PromptTemplate.from_template(
                "Summarize the following PDF in concise bullets focusing on changes, who is affected, and action items:\n\n{content}\n\nSummary:"
            )
            chain = LLMChain(llm=llm, prompt=P)
            out = chain.invoke({"content": raw})
            summary_text = out.get("text") or out.get("result") or str(out)
            st.markdown("### Summary")
            st.write(summary_text)
            st.download_button(
                "Download summary",
                summary_text,
                file_name=f"{Path(choice).stem}_summary.txt",
            )

# ======================================================================
# 🎥 Video tab (Option 1: summarize only selected video, with 'Index now')
# ======================================================================
with tabs[4]:
    st.header("Video: Summarize selected video (no retrieval, fast)")

    video_folder = st.text_input("Video folder to be indexed for Video tab:", value="data/video_data")
    Path(video_folder).mkdir(parents=True, exist_ok=True)

    video_manifest = Path("chroma_db") / "video_manifest.txt"
    indexed_videos = [
        l.strip()
        for l in video_manifest.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ] if video_manifest.exists() else []

    uploaded_video = st.file_uploader(
        "Upload a video (optional) - it will be saved to the chosen video folder",
        type=None,
        accept_multiple_files=False,
        key="video_upload",
    )

    chosen_video = None
    if uploaded_video:
        dest = Path(video_folder) / uploaded_video.name
        dest.write_bytes(uploaded_video.getbuffer())
        st.success(f"Saved {uploaded_video.name} -> {dest}")
        chosen_video = str(dest)

        if st.button("Index uploaded video now"):
            with st.spinner("Transcribing and indexing video (ingest.py)..."):
                ok, msg = run_ingest_from_app()
            if ok:
                st.success(msg)
            else:
                st.error(msg)

    elif indexed_videos:
        chosen_video = st.selectbox("Pick indexed video", indexed_videos)

    whisper_model = st.selectbox(
        "Transcription model used during ingest (tiny/small/base/medium)",
        ["tiny", "small", "base", "medium"],
        index=1,
        help="This is only for your reference. Ingest.py must be run with this model.",
    )

    if chosen_video and st.button("Process Video"):
        with st.spinner("Summarizing video (1 fast LLM call)..."):
            transcript_path = Path("chroma_db") / (Path(chosen_video).stem + ".transcript.txt")
            if not transcript_path.exists():
                st.warning("Transcript not found. Run ingest from this tab with the 'Index uploaded video now' button.")
            transcript_text = transcript_path.read_text(encoding="utf-8") if transcript_path.exists() else ""

            summary = summarize_transcript(llm, transcript_text)

            st.subheader("Video Summary")
            st.write(summary)
            st.download_button(
                "Download summary",
                summary,
                file_name=f"{Path(chosen_video).stem}_summary.txt",
            )
