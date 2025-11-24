# app.py
"""
Streamlit UI:
- Chat (RAG using refine chain)
- Compare
- Recent
- PDF Summarize (pick indexed or upload)
- Video (separate video-only index; upload to video folder or pick indexed)
"""
import os
import tempfile
from pathlib import Path
import streamlit as st

# backend helpers
from backend import (
    get_doc_retriever,
    get_video_retriever,
    get_llm,
    summarize_transcript_refine,
    get_doc_vectorstore,
    find_related_items,
    get_doc_retriever as _get_doc_retriever,
    get_video_retriever as _get_video_retriever,
)

# langchain utility
from langchain.chains import RetrievalQA

st.set_page_config(page_title="Odin Assistant — Local", layout="wide")
st.title("Odin Assistant — Model: " + os.environ.get("OLLAMA_MODEL", "mistral"))

# cached resources
@st.cache_resource
def cached_doc_retriever():
    return _get_doc_retriever()

@st.cache_resource
def cached_video_retriever():
    try:
        return _get_video_retriever()
    except Exception:
        return None

@st.cache_resource
def cached_llm():
    return get_llm()


doc_retriever = cached_doc_retriever()
video_retriever = cached_video_retriever()
llm = cached_llm()

# tabs
tabs = st.tabs(["💬 Chat", "🆚 Compare", "📰 Recent", "📄 PDF Summarize", "🎥 Video"])

# ---------------- Chat (RAG using refine chain)
with tabs[0]:
    st.header("Chat (RAG)")
    q = st.text_input("Ask a question about your indexed docs...")
    k = st.slider("Retrieve K", 1, 10, value=7)
    if st.button("Ask") and q.strip():
        with st.spinner("Retrieving and generating answer..."):
            # build RetrievalQA refine chain for accuracy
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

# ---------------- Compare
with tabs[1]:
    st.header("Compare two indexed documents")
    # pick docs from manifest
    manifest_path = Path("chroma_db") / "index_manifest.txt"
    files = []
    if manifest_path.exists():
        files = [l.strip() for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not files:
        st.info("No documents indexed. Run ingest.py to populate chunks.jsonl.")
    else:
        a = st.selectbox("Document A", files, index=0)
        b = st.selectbox("Document B", files, index=1 if len(files) > 1 else 0)
        if st.button("Compare A vs B"):
            with st.spinner("Generating comparison..."):
                # simple full-text read; for pdf use backend extract if needed
                try:
                    text_a = Path(a).read_text(encoding="utf-8", errors="ignore") if Path(a).exists() else ""
                    text_b = Path(b).read_text(encoding="utf-8", errors="ignore") if Path(b).exists() else ""
                except Exception:
                    text_a, text_b = "", ""
                prompt = f"Compare the two documents. A:\n{text_a}\n\nB:\n{text_b}\n\nProvide: (1) Key differences, (2) Who is impacted, (3) Action items."
                try:
                    chain = RetrievalQA.from_chain_type(llm=llm, retriever=doc_retriever, chain_type="refine")
                    res = chain.invoke({"query": prompt})
                    result_text = res.get("result") or res.get("text") or str(res)
                except Exception:
                    # fallback short LLM summary
                    result_text = "Comparison failed to run via chain; try smaller inputs."
                st.write(result_text)
                st.download_button("Download comparison", result_text, file_name="comparison_summary.txt")

# ---------------- Recent
with tabs[2]:
    st.header("Summarize recent documents")
    manifest_path = Path("chroma_db") / "index_manifest.txt"
    files = [l.strip() for l in manifest_path.read_text(encoding="utf-8").splitlines()] if manifest_path.exists() else []
    if not files:
        st.info("No files indexed.")
    else:
        files_sorted = sorted(files, key=lambda p: Path(p).stat().st_mtime if Path(p).exists() else 0, reverse=True)
        n = st.slider("How many recent documents", 1, 20, 5)
        selected = files_sorted[:n]
        if st.button("Summarize recent files"):
            with st.spinner("Summarizing..."):
                for f in selected:
                    try:
                        raw = Path(f).read_text(encoding="utf-8", errors="ignore") if Path(f).exists() else ""
                        # call llm directly (refine chain could be applied too)
                        s = llm.generate_prompt  # not used directly; use a lightweight prompt by calling backend functions is better
                        # simple summarization via LLMChain
                        from langchain.prompts import PromptTemplate
                        from langchain.chains import LLMChain
                        P = PromptTemplate.from_template("Summarize the following document in bullets (what changed, who affected, actions):\n\n{content}\n\nSummary:")
                        chain = LLMChain(llm=llm, prompt=P)
                        out = chain.invoke({"content": raw})
                        summary_text = out.get("text") or out.get("result") or str(out)
                    except Exception as e:
                        summary_text = f"[Failed to summarize {f}: {e}]"
                    st.markdown(f"#### {Path(f).name}")
                    st.write(summary_text)
                    st.download_button("Download", summary_text, file_name=f"{Path(f).stem}_summary.txt")

# ---------------- PDF Summarize
with tabs[3]:
    st.header("Summarize a PDF (pick indexed or upload)")
    # allow upload of many filetypes (we save to data/)
    uploaded = st.file_uploader("Or upload a PDF/docx/txt/pptx/xlsx (will be saved to data/)", accept_multiple_files=True)
    if uploaded:
        saved = []
        data_dir = Path("data")
        data_dir.mkdir(parents=True, exist_ok=True)
        for uf in uploaded:
            dest = data_dir / uf.name
            dest.write_bytes(uf.getbuffer())
            saved.append(str(dest))
        st.success(f"Saved {len(saved)} files to data/ (run ingest.py to index them)")

    # pick indexed PDFs from manifest
    manifest = Path("chroma_db") / "index_manifest.txt"
    pdfs = [l.strip() for l in manifest.read_text(encoding="utf-8").splitlines() if l.strip().lower().endswith(".pdf")] if manifest.exists() else []
    choice = None
    uploaded_pdf = st.file_uploader("Or upload a single PDF to summarize immediately", type=["pdf"], accept_multiple_files=False)
    if uploaded_pdf:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
        tmp.write(uploaded_pdf.read()); tmp.flush()
        choice = tmp.name
    else:
        if pdfs:
            choice = st.selectbox("Pick indexed PDF", pdfs, index=0)
    if choice and st.button("Summarize PDF"):
        with st.spinner("Summarizing PDF..."):
            try:
                raw = Path(choice).read_text(encoding="utf-8", errors="ignore") if Path(choice).exists() else ""
            except Exception:
                raw = ""
            if not raw:
                st.info("PDF content could not be read as plain text; consider ingesting with ingest.py (it uses a PDF loader).")
            from langchain.prompts import PromptTemplate
            from langchain.chains import LLMChain
            P = PromptTemplate.from_template("Summarize the following PDF in concise bullets focusing on changes, who is affected, and action items:\n\n{content}\n\nSummary:")
            chain = LLMChain(llm=llm, prompt=P)
            out = chain.invoke({"content": raw})
            summary_text = out.get("text") or out.get("result") or str(out)
            st.markdown("### Summary")
            st.write(summary_text)
            st.download_button("Download summary", summary_text, file_name=f"{Path(choice).stem}_summary.txt")

# ---------------- Video tab
with tabs[4]:
    st.header("Video: Transcribe, Summarize, Suggest (video-only index)")
    # video_data folder that you should use for video ingestion
    video_folder = st.text_input("Video folder (videos to be indexed for Video tab):", value="data/video_data")
    Path(video_folder).mkdir(parents=True, exist_ok=True)

    # list indexed videos
    video_manifest = Path("chroma_db") / "video_manifest.txt"
    indexed_videos = [l.strip() for l in video_manifest.read_text(encoding="utf-8").splitlines() if l.strip()] if video_manifest.exists() else []

    uploaded_video = st.file_uploader("Upload a video (optional) - it will be saved to the chosen video folder", type=None, accept_multiple_files=False)
    chosen_video = None
    if uploaded_video:
        dest = Path(video_folder) / uploaded_video.name
        dest.write_bytes(uploaded_video.getbuffer())
        st.success(f"Saved {uploaded_video.name} -> {dest}")
        chosen_video = str(dest)
    else:
        if indexed_videos:
            chosen_video = st.selectbox("Pick indexed video", indexed_videos)

    whisper_model = st.selectbox("Transcription model (tiny/small/base/medium)", ["tiny", "small", "base", "medium"], index=1)
    topk = st.slider("How many related items to suggest", 1, 8, 5)
    if chosen_video and st.button("Process Video"):
        with st.spinner("Transcribing & summarizing (may take time)..."):
            # transcript path should exist after ingest; else ask user to run ingest
            transcript_path = Path("chroma_db") / (Path(chosen_video).stem + ".transcript.txt")
            segments_json_path = Path("chroma_db") / (Path(chosen_video).stem + ".transcript.segments.json")
            if not transcript_path.exists():
                st.warning("Transcript not found. Run ingest.py with --video_data_dir pointing to your video folder to create transcripts.")
            transcript_text = transcript_path.read_text(encoding="utf-8") if transcript_path.exists() else ""
            segments_json = str(segments_json_path) if segments_json_path.exists() else None
            # summarize with refined pipeline
            summary = summarize_transcript_refine(llm, transcript_text, segments_json_path=segments_json)
            st.subheader("Video Summary")
            st.write(summary)
            st.download_button("Download summary", summary, file_name=f"{Path(chosen_video).stem}_summary.txt")
            # find related (video-only)
            related = find_related_items(transcript_text, top_k=topk, scope="video")
            st.subheader("Related (video-only)")
            if not related:
                st.write("No related videos found.")
            else:
                for r in related:
                    st.write(f"- {r['source']} ({r['type']})")
                    st.text(r["snippet"][:400])
