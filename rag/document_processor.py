"""PDF extraction and structure-aware chunking for the OpAmp knowledge base."""

from pathlib import Path
import re

import pymupdf


BASE_DIR = Path(__file__).resolve().parent.parent
DOCUMENTS_DIR = BASE_DIR / "knowledge_base" / "raw_docs"
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 180


def extract_text_from_pdf(pdf_path):
    """Extract non-empty PDF pages, retaining stable source and page metadata."""
    extracted_pages = []
    try:
        with pymupdf.open(pdf_path) as pdf:
            for page_number, page in enumerate(pdf, start=1):
                text = page.get_text("text").strip()
                if text:
                    extracted_pages.append({
                        "text": text,
                        "source": Path(pdf_path).name,
                        "page": page_number,
                        "category": Path(pdf_path).parent.name,
                    })
    except Exception as error:
        print(f"[ERROR] Could not process {Path(pdf_path).name}: {error}")
    return extracted_pages


def split_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split near paragraph/sentence boundaries with a bounded overlap."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid chunk_size or overlap.")
    normalized = re.sub(r"[ \t]+", " ", text.replace("\x00", " "))
    text = "\n\n".join(
        re.sub(r"\s+", " ", p).strip()
        for p in re.split(r"\n\s*\n", normalized)
        if p.strip()
    )
    chunks, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            # Prefer a paragraph/sentence boundary, then a word boundary.
            candidates = [text.rfind("\n", start, end), text.rfind(". ", start, end), text.rfind(" ", start, end)]
            boundary = next((position for position in candidates if position > start + chunk_size * 0.6), -1)
            if boundary > 0:
                end = boundary + (1 if text[boundary] == "." else 0)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def process_documents():
    """Return page-aware chunks, their metadata, and stable identifiers."""
    all_chunks, all_metadata, all_ids = [], [], []
    for pdf_path in sorted(DOCUMENTS_DIR.rglob("*.pdf")):
        pages = extract_text_from_pdf(pdf_path)
        for page_data in pages:
            chunks = split_text(page_data["text"])
            for index, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                all_metadata.append({
                    "source": page_data["source"],
                    "page": page_data["page"],
                    "category": page_data["category"],
                    "chunk_index": index,
                })
                all_ids.append(f"{pdf_path.relative_to(DOCUMENTS_DIR).as_posix()}:{page_data['page']}:{index}")
    print(f"Processed {len(all_chunks)} chunks from {len(list(DOCUMENTS_DIR.rglob('*.pdf')))} PDFs.")
    return all_chunks, all_metadata, all_ids


if __name__ == "__main__":
    chunks, metadata, _ = process_documents()
    print(f"Extracted {len(chunks)} chunks.")
    if chunks:
        print(f"\nExample ({metadata[0]}):\n{chunks[0][:500]}")
