# ingest.py
"""
Ingest documents and videos into two separate chunk files:
- chroma_db/chunks.jsonl       -> document chunks (pdf/docx/txt/csv/xlsx/pptx/odt)
- chroma_db/video_chunks.jsonl -> video transcript chunks (video_data only)

Usage:
python ingest.py --data_dir data --video_data_dir data/video_data --persist_dir chroma_db \
    --chunk_size 600 --chunk_overlap 200 --workers 6 --whisper_model small
"""
import os
import argparse
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

# third-party libs
import pandas as pd
from pptx import Presentation
from moviepy.editor import VideoFileClip

# LangChain loaders & helpers
try:
    from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
except Exception:
    # fallback import names for different versions
    from langchain.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

# Supported file extensions
DOC_EXTS = {".pdf", ".docx", ".txt", ".md", ".csv", ".pptx", ".xlsx", ".xls", ".odt"}
VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".wmv"}


def load_doc_file(p: Path):
    """Load different document formats into a list of langchain Document objects."""
    try:
        sfx = p.suffix.lower()
        if sfx == ".pdf":
            loader = PyPDFLoader(str(p)); docs = loader.load()
        elif sfx == ".docx":
            loader = Docx2txtLoader(str(p)); docs = loader.load()
        elif sfx in {".txt", ".md", ".odt"}:
            loader = TextLoader(str(p), encoding="utf-8"); docs = loader.load()
        elif sfx == ".csv":
            df = pd.read_csv(p, dtype=str, nrows=500, keep_default_na=False)
            summary = f"CSV: {p.name}\nshape: {df.shape}\ncolumns: {list(df.columns)}\n\nSAMPLE:\n{df.head(20).to_csv(index=False)}"
            docs = [Document(page_content=summary, metadata={"source_file": str(p), "source_type": "document"})]
        elif sfx in {".xlsx", ".xls"}:
            try:
                df = pd.read_excel(p, nrows=300)
                summary = f"Excel: {p.name}\nshape: {df.shape}\ncolumns: {list(df.columns)}\n\nSAMPLE:\n{df.head(20).to_csv(index=False)}"
            except Exception as e:
                summary = f"Excel: {p.name} (could not parse: {e})"
            docs = [Document(page_content=summary, metadata={"source_file": str(p), "source_type": "document"})]
        elif sfx == ".pptx":
            prs = Presentation(str(p))
            text = []
            for slide in prs.slides:
                for shape in slide.shapes:
                    if hasattr(shape, "text") and shape.text:
                        text.append(shape.text)
            docs = [Document(page_content="\n\n".join(text), metadata={"source_file": str(p), "source_type": "document"})]
        else:
            loader = TextLoader(str(p), encoding="utf-8"); docs = loader.load()

        # ensure metadata present
        for d in docs:
            d.metadata.setdefault("source_file", str(p))
            d.metadata.setdefault("source_type", "document")
        return docs
    except Exception as e:
        print(f"[WARN] Failed to load {p}: {e}")
        return []


def transcribe_video(video_path: Path, out_txt: Path, whisper_model="small"):
    """
    Extract audio using moviepy and transcribe with faster-whisper if available.
    Writes transcript to out_txt and also writes out segments JSON for refine pipeline.
    """
    try:
        clip = VideoFileClip(str(video_path))
        audio_tmp = out_txt.with_suffix(".wav")
        clip.audio.write_audiofile(str(audio_tmp), logger=None)
        clip.close()
    except Exception as e:
        print(f"[WARN] Audio extraction failed for {video_path}: {e}")
        return False

    try:
        from faster_whisper import WhisperModel
        device = "cuda" if os.environ.get("NUM_GPU", "0") != "0" else "cpu"
        model = WhisperModel(whisper_model, device=device)
        segments, info = model.transcribe(str(audio_tmp), beam_size=5)
        # segments is generator of Segment objects with start,end,text
        seg_texts = []
        seg_json = []
        for seg in segments:
            text = seg.text.strip()
            if text:
                seg_texts.append(text)
                seg_json.append({"start": getattr(seg, "start", None), "end": getattr(seg, "end", None), "text": text})
        transcript = "\n".join(seg_texts)
        out_txt.write_text(transcript, encoding="utf-8")
        # write segments json
        segments_json_path = out_txt.with_suffix(".segments.json")
        segments_json_path.write_text(json.dumps(seg_json, ensure_ascii=False), encoding="utf-8")
        try:
            audio_tmp.unlink()
        except Exception:
            pass
        return True
    except Exception as e:
        print(f"[WARN] Transcription failed (faster-whisper missing or error): {e}")
        out_txt.write_text("[transcription unavailable: install faster-whisper and torch]", encoding="utf-8")
        return False


def find_files(data_dir: Path):
    all_files = [p for p in data_dir.rglob("*") if p.is_file()]
    docs = [p for p in all_files if p.suffix.lower() in DOC_EXTS]
    videos = [p for p in all_files if p.suffix.lower() in VIDEO_EXTS]
    return docs, videos


def main(args):
    data_dir = Path(args.data_dir)
    persist_dir = Path(args.persist_dir)
    video_data_dir = Path(args.video_data_dir) if args.video_data_dir else data_dir / "video_data"

    persist_dir.mkdir(parents=True, exist_ok=True)
    video_data_dir.mkdir(parents=True, exist_ok=True)

    chunks_file = persist_dir / "chunks.jsonl"
    video_chunks_file = persist_dir / "video_chunks.jsonl"
    manifest = persist_dir / "index_manifest.txt"
    video_manifest = persist_dir / "video_manifest.txt"

    chunk_size = args.chunk_size
    chunk_overlap = args.chunk_overlap
    workers = args.workers
    whisper_model = args.whisper_model

    already_docs = set(manifest.read_text(encoding="utf-8").splitlines()) if manifest.exists() else set()
    already_videos = set(video_manifest.read_text(encoding="utf-8").splitlines()) if video_manifest.exists() else set()

    docs_all, videos_all = find_files(data_dir)
    # Only index videos inside video_data_dir so video index is separate
    videos = [p for p in videos_all if str(p.resolve()).startswith(str(video_data_dir.resolve()))]

    to_docs = [p for p in docs_all if str(p) not in already_docs]
    to_videos = [p for p in videos if str(p) not in already_videos]

    print(f"Found documents: {len(docs_all)}, videos (all): {len(videos_all)}, videos (video_data_dir): {len(videos)}")
    print(f"New docs: {len(to_docs)}, new videos: {len(to_videos)}")

    loaded_docs = []
    if to_docs:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(load_doc_file, p): p for p in to_docs}
            for fut in tqdm(as_completed(futs), total=len(futs), desc="loading docs"):
                res = fut.result()
                if res:
                    loaded_docs.extend(res)

    if loaded_docs:
        splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        chunks = splitter.split_documents(loaded_docs)
        with chunks_file.open("a", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps({"text": c.page_content, "metadata": c.metadata}, ensure_ascii=False) + "\n")
        print(f"Wrote {len(chunks)} document chunks -> {chunks_file}")

    if to_docs:
        with manifest.open("a", encoding="utf-8") as f:
            for p in to_docs:
                f.write(str(p) + "\n")
        print("Updated document manifest.")

    # Process videos (only from video_data_dir)
    if to_videos:
        for v in to_videos:
            v = Path(v)
            transcript_path = persist_dir / (v.stem + ".transcript.txt")
            ok = transcribe_video(v, transcript_path, whisper_model=whisper_model)
            if ok:
                text = transcript_path.read_text(encoding="utf-8")
                meta = {"source_file": str(v), "source_type": "video"}
                # split into smaller chunks for video transcripts
                seg_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
                tmp_docs = [Document(page_content=text, metadata=meta)]
                segs = seg_splitter.split_documents(tmp_docs)
                with video_chunks_file.open("a", encoding="utf-8") as f:
                    for s in segs:
                        f.write(json.dumps({"text": s.page_content, "metadata": s.metadata}, ensure_ascii=False) + "\n")
            with video_manifest.open("a", encoding="utf-8") as f:
                f.write(str(v) + "\n")
        print(f"Processed {len(to_videos)} videos and updated video manifest.")

    print("Ingest complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--video_data_dir", default=None, help="folder specifically for videos (recommended)")
    parser.add_argument("--persist_dir", default="chroma_db")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--chunk_size", type=int, default=600)
    parser.add_argument("--chunk_overlap", type=int, default=200)
    parser.add_argument("--whisper_model", default="small", help="tiny|small|base|medium|large (faster-whisper)")
    main(parser.parse_args())
