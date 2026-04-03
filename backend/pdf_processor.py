"""
pdf_processor.py
----------------
Extracts text chunks with rich metadata (page number, chapter title,
section heading, word count, etc.) from a PDF using PyMuPDF.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import fitz  # PyMuPDF


# ─── Data Model ──────────────────────────────────────────────────────────────

@dataclass
class TextChunk:
    """Atomic unit stored in the vector database."""
    chunk_id: str                       # "<doc_id>_p<page>_c<idx>"
    doc_id: str                         # filename stem
    text: str                           # raw chunk text
    page_number: int                    # 1-based
    chapter_title: Optional[str]        # nearest detected chapter heading
    section_title: Optional[str]        # nearest sub-section heading
    word_count: int
    char_count: int
    metadata: dict = field(default_factory=dict)   # extensible bag


# ─── Heading Detection ────────────────────────────────────────────────────────

# Patterns that strongly suggest a chapter or section heading
_CHAPTER_RE = re.compile(
    r"^\s*(chapter\s+\d+[\.\:]?\s*.+|appendix\s+[a-z][\.\:]?\s*.+)",
    re.IGNORECASE,
)
_SECTION_RE = re.compile(
    r"^\s*(\d+[\.\d]*\s+[A-Z][^\n]{3,60}|[IVXLCDM]+\.\s+[A-Z][^\n]{3,60})",
)


def _detect_heading_level(block_text: str, font_size: float, avg_body_size: float):
    """Return ('chapter'|'section'|None, text) based on font size and regex."""
    line = block_text.strip().splitlines()[0] if block_text.strip() else ""
    if not line:
        return None, None
    if _CHAPTER_RE.match(line):
        return "chapter", line
    size_ratio = font_size / avg_body_size if avg_body_size else 1.0
    if size_ratio >= 1.35:
        return "chapter", line
    if size_ratio >= 1.15 or _SECTION_RE.match(line):
        return "section", line
    return None, None


# ─── Core Extractor ───────────────────────────────────────────────────────────

class PDFProcessor:
    """
    Parses a PDF and yields TextChunk objects with structural metadata.

    Parameters
    ----------
    chunk_size : int
        Approximate target word count per chunk.
    overlap : int
        Words of overlap between adjacent chunks on the same page.
    """

    def __init__(self, chunk_size: int = 150, overlap: int = 30):
        self.chunk_size = chunk_size
        self.overlap = overlap

    # ── public API ──────────────────────────────────────────────────────────

    def process(self, pdf_path: str | Path) -> list[TextChunk]:
        pdf_path = Path(pdf_path)
        doc_id = pdf_path.stem
        doc = fitz.open(str(pdf_path))

        avg_body_size = self._compute_avg_body_font(doc)
        chunks: list[TextChunk] = []

        current_chapter: Optional[str] = None
        current_section: Optional[str] = None
        chunk_counter = 0

        for page_idx in range(len(doc)):
            page = doc[page_idx]
            page_number = page_idx + 1
            page_chunks, current_chapter, current_section, chunk_counter = (
                self._process_page(
                    page, doc_id, page_number,
                    avg_body_size, current_chapter, current_section, chunk_counter
                )
            )
            chunks.extend(page_chunks)

        doc.close()
        return chunks

    # ── internal helpers ────────────────────────────────────────────────────

    def _compute_avg_body_font(self, doc: fitz.Document) -> float:
        """Estimate the dominant body font size across the first 10 pages."""
        sizes: list[float] = []
        for page in doc[:10]:
            for block in page.get_text("dict")["blocks"]:
                if block["type"] != 0:
                    continue
                for line in block["lines"]:
                    for span in line["spans"]:
                        sizes.append(span["size"])
        if not sizes:
            return 12.0
        # Use the mode-ish value (median of the lower half avoids title outliers)
        sizes.sort()
        return sizes[len(sizes) // 3]

    def _process_page(
        self,
        page: fitz.Page,
        doc_id: str,
        page_number: int,
        avg_body_size: float,
        current_chapter: Optional[str],
        current_section: Optional[str],
        chunk_counter: int,
    ) -> tuple[list[TextChunk], Optional[str], Optional[str], int]:
        """Extract and chunk text from a single page."""
        blocks = page.get_text("dict")["blocks"]
        page_paragraphs: list[str] = []

        for block in blocks:
            if block["type"] != 0:          # skip images
                continue
            block_text = self._block_to_text(block)
            if not block_text.strip():
                continue

            # Detect headings for metadata propagation
            max_size = max(
                span["size"]
                for line in block["lines"]
                for span in line["spans"]
            ) if block["lines"] else avg_body_size

            level, heading_text = _detect_heading_level(block_text, max_size, avg_body_size)
            if level == "chapter":
                current_chapter = heading_text
                current_section = None
            elif level == "section":
                current_section = heading_text

            page_paragraphs.append(block_text)

        # Merge paragraphs then chunk by word count
        full_text = "\n".join(page_paragraphs)
        raw_chunks = self._split_into_chunks(full_text)

        result: list[TextChunk] = []
        for raw in raw_chunks:
            if not raw.strip():
                continue
            chunk_id = f"{doc_id}_p{page_number}_c{chunk_counter}"
            chunk_counter += 1
            result.append(TextChunk(
                chunk_id=chunk_id,
                doc_id=doc_id,
                text=raw.strip(),
                page_number=page_number,
                chapter_title=current_chapter,
                section_title=current_section,
                word_count=len(raw.split()),
                char_count=len(raw),
                metadata={
                    "doc_id": doc_id,
                    "page_number": page_number,
                    "chapter_title": current_chapter or "Unknown",
                    "section_title": current_section or "Unknown",
                },
            ))
        return result, current_chapter, current_section, chunk_counter

    def _block_to_text(self, block: dict) -> str:
        lines = []
        for line in block["lines"]:
            line_text = " ".join(span["text"] for span in line["spans"])
            lines.append(line_text)
        return "\n".join(lines)

    def _split_into_chunks(self, text: str) -> list[str]:
        """Sliding-window word-level chunking."""
        words = text.split()
        if not words:
            return []
        step = max(1, self.chunk_size - self.overlap)
        chunks = []
        start = 0
        while start < len(words):
            end = min(start + self.chunk_size, len(words))
            chunks.append(" ".join(words[start:end]))
            if end == len(words):
                break
            start += step
        return chunks
