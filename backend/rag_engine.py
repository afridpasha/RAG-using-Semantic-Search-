"""
rag_engine.py
-------------
High-level RAG engine that:
  1. Parses natural-language user queries to extract metadata filter intent.
  2. Runs two-stage filtered retrieval (metadata pre-filter → ANN).
  3. Builds a grounded prompt and streams an answer via LLM API.
  4. Returns structured results for the frontend.

Supports: Google Gemini (FREE), Anthropic Claude, Groq
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Optional
from dotenv import load_dotenv

from vector_store import VectorStore

# Load environment variables
load_dotenv()

# ─── LLM Client Setup ─────────────────────────────────────────────────────────

LLM_PROVIDER = os.getenv('LLM_PROVIDER', 'gemini').lower()  # gemini, anthropic, groq
_use_new_genai = False  # Track which Genai package is used

if LLM_PROVIDER == 'gemini':
    try:
        # Try new package first, fallback to old
        try:
            from google import genai
            api_key = os.getenv('GEMINI_API_KEY') or os.getenv('GOOGLE_API_KEY')
            if not api_key:
                raise ValueError("GEMINI_API_KEY or GOOGLE_API_KEY not found")
            client = genai.Client(api_key=api_key)
            _llm_client = client
            _MODEL = "gemini-1.5-flash"
            _use_new_genai = True
            print("[OK] Using Google Gemini (FREE)")
        except ImportError:
            # Fallback to old package
            import google.generativeai as genai
            api_key = os.getenv('GEMINI_API_KEY') or os.getenv('GOOGLE_API_KEY')
            if not api_key:
                raise ValueError("GEMINI_API_KEY or GOOGLE_API_KEY not found")
            genai.configure(api_key=api_key)
            _llm_client = genai.GenerativeModel('gemini-1.5-flash')
            _MODEL = "gemini-1.5-flash"
            _use_new_genai = False
            print("[OK] Using Google Gemini (FREE - old package)")
    except Exception as e:
        raise RuntimeError(f"Failed to initialize Gemini: {e}")

elif LLM_PROVIDER == 'groq':
    try:
        from groq import Groq
        api_key = os.getenv('GROQ_API_KEY')
        if not api_key:
            raise ValueError("GROQ_API_KEY not found")
        _llm_client = Groq(api_key=api_key)
        _MODEL = "llama-3.3-70b-versatile"
        print("[OK] Using Groq (FREE)")
    except Exception as e:
        raise RuntimeError(f"Failed to initialize Groq: {e}")

elif LLM_PROVIDER == 'anthropic':
    try:
        import anthropic
        api_key = os.getenv('ANTHROPIC_API_KEY')
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY not found")
        _llm_client = anthropic.Anthropic(api_key=api_key)
        _MODEL = "claude-sonnet-4-20250514"
        print("[OK] Using Anthropic Claude")
    except Exception as e:
        raise RuntimeError(f"Failed to initialize Anthropic: {e}")

else:
    raise ValueError(f"Unknown LLM_PROVIDER: {LLM_PROVIDER}. Use: gemini, groq, or anthropic")


# ─── Filter Intent ────────────────────────────────────────────────────────────

@dataclass
class FilterIntent:
    doc_id: Optional[str] = None
    page_number: Optional[int] = None
    page_range: Optional[tuple[int, int]] = None
    chapter_title: Optional[str] = None
    section_title: Optional[str] = None
    min_word_count: Optional[int] = None
    cleaned_query: str = ""

    @property
    def active_filters(self) -> dict:
        out = {}
        if self.doc_id:          out["doc_id"] = self.doc_id
        if self.page_number:     out["page_number"] = self.page_number
        if self.page_range:      out["page_range"] = list(self.page_range)
        if self.chapter_title:   out["chapter_title"] = self.chapter_title
        if self.section_title:   out["section_title"] = self.section_title
        if self.min_word_count:  out["min_word_count"] = self.min_word_count
        return out


# ─── Query Parser ─────────────────────────────────────────────────────────────

class QueryParser:
    """
    Rule-based parser to extract metadata filters from natural-language query.
    """

    _PAGE_EXACT = re.compile(r"\bon\s+page[s]?\s+(\d+)\b", re.I)
    _PAGE_RANGE = re.compile(r"\bpages?\s+(\d+)\s*[-–to]+\s*(\d+)\b", re.I)
    _CHAPTER    = re.compile(r"\b(?:in|from|of)\s+chapter\s+(\d+|[a-z]+)\b", re.I)
    _SECTION    = re.compile(r"\b(?:in|from|the)\s+(.+?)\s+section\b", re.I)
    _DOC        = re.compile(r"\bfrom\s+(?:document|doc|file)\s+[\"']?(\w[\w\-\.]*)[\"']?\b", re.I)

    def parse(self, query: str, available_chapters: list[str] = None) -> FilterIntent:
        intent = FilterIntent(cleaned_query=query)
        available_chapters = available_chapters or []

        # Page range
        m = self._PAGE_RANGE.search(query)
        if m:
            intent.page_range = (int(m.group(1)), int(m.group(2)))
            query = self._PAGE_RANGE.sub("", query)

        # Exact page
        m = self._PAGE_EXACT.search(query)
        if m and not intent.page_range:
            intent.page_number = int(m.group(1))
            query = self._PAGE_EXACT.sub("", query)

        # Chapter
        m = self._CHAPTER.search(query)
        if m:
            raw_ch = m.group(1).strip()
            matched_title = self._resolve_chapter(raw_ch, available_chapters)
            intent.chapter_title = matched_title
            query = self._CHAPTER.sub("", query)

        # Section
        m = self._SECTION.search(query)
        if m:
            intent.section_title = m.group(1).strip()
            query = self._SECTION.sub("", query)

        # Document
        m = self._DOC.search(query)
        if m:
            intent.doc_id = m.group(1).strip()
            query = self._DOC.sub("", query)

        intent.cleaned_query = query.strip(" ,;.?!")
        return intent

    @staticmethod
    def _resolve_chapter(raw: str, available: list[str]) -> Optional[str]:
        if not available:
            return None
        if raw.isdigit():
            idx = int(raw) - 1
            return available[idx] if 0 <= idx < len(available) else None
        raw_lower = raw.lower()
        for title in available:
            if raw_lower in title.lower():
                return title
        return None


# ─── Prompt Builder ───────────────────────────────────────────────────────────

def _build_system_prompt() -> str:
    return (
        "You are a precise, helpful document assistant. "
        "Answer the user's question using ONLY the provided context chunks. "
        "Cite each piece of evidence with its page number in parentheses, e.g. (p. 12). "
        "If the context does not contain enough information to answer, say so clearly. "
        "Never fabricate information."
    )


def _build_user_prompt(query: str, chunks: list[dict], filters_applied: dict) -> str:
    filter_desc = ""
    if filters_applied:
        parts = [f"{k}={v}" for k, v in filters_applied.items()]
        filter_desc = f"\n[Filters applied: {', '.join(parts)}]\n"

    context_blocks = []
    for i, c in enumerate(chunks, 1):
        context_blocks.append(
            f"[Chunk {i} | Page {c['page_number']} | "
            f"Chapter: {c.get('chapter_title', 'N/A')} | "
            f"Section: {c.get('section_title', 'N/A')} | "
            f"Relevance: {c['score']:.2f}]\n{c['text']}"
        )

    context_str = "\n\n---\n\n".join(context_blocks)
    return (
        f"User question: {query}\n"
        f"{filter_desc}\n"
        f"Context:\n{context_str}\n\n"
        "Answer (cite page numbers):"
    )


# ─── RAG Engine ───────────────────────────────────────────────────────────────

@dataclass
class RAGResult:
    answer: str
    chunks: list[dict]
    filters_applied: dict
    query_used: str
    total_chunks_in_store: int

    def to_dict(self) -> dict:
        return {
            "answer": self.answer,
            "sources": [
                {
                    "chunk_id": c.get("chunk_id", ""),
                    "page": c["page_number"],
                    "chapter": c.get("chapter_title", ""),
                    "section": c.get("section_title", ""),
                    "score": c["score"],
                    "snippet": c["text"][:200] + "…" if len(c["text"]) > 200 else c["text"],
                }
                for c in self.chunks
            ],
            "filters_applied": self.filters_applied,
            "query_used": self.query_used,
            "total_chunks": self.total_chunks_in_store,
        }


class RAGEngine:
    """
    Orchestrates the full RAG pipeline:
      parse → pre-filter → ANN retrieval → LLM generation
    """

    def __init__(self, vector_store: VectorStore, top_k: int = 5):
        self.store = vector_store
        self.top_k = top_k
        self.parser = QueryParser()

    def query(
        self,
        user_query: str,
        *,
        doc_id: Optional[str] = None,
        page_number: Optional[int] = None,
        page_range: Optional[tuple[int, int]] = None,
        chapter_title: Optional[str] = None,
        section_title: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> RAGResult:

        top_k = top_k or self.top_k
        available_chapters = self.store.list_chapters(doc_id=doc_id)

        # Parse query for implicit filters
        intent = self.parser.parse(user_query, available_chapters=available_chapters)

        # Manual overrides take priority
        effective_doc_id       = doc_id or intent.doc_id
        effective_page         = page_number or intent.page_number
        effective_page_range   = page_range or intent.page_range
        effective_chapter      = chapter_title or intent.chapter_title
        effective_section      = section_title or intent.section_title

        # Stage 1 + 2: metadata pre-filter → ANN
        chunks = self.store.search(
            query=intent.cleaned_query or user_query,
            top_k=top_k,
            doc_id=effective_doc_id,
            page_number=effective_page,
            page_range=effective_page_range,
            chapter_title=effective_chapter,
            section_title=effective_section,
        )

        filters_applied = {
            k: v for k, v in {
                "doc_id": effective_doc_id,
                "page_number": effective_page,
                "page_range": effective_page_range,
                "chapter_title": effective_chapter,
                "section_title": effective_section,
            }.items() if v is not None
        }

        if not chunks:
            return RAGResult(
                answer="No relevant chunks found for your query with the applied filters. "
                       "Try relaxing the filters (e.g., remove the page or chapter constraint).",
                chunks=[],
                filters_applied=filters_applied,
                query_used=intent.cleaned_query or user_query,
                total_chunks_in_store=self.store.count(),
            )

        # Stage 3: LLM generation
        answer = self._generate(user_query, chunks, filters_applied)

        return RAGResult(
            answer=answer,
            chunks=chunks,
            filters_applied=filters_applied,
            query_used=intent.cleaned_query or user_query,
            total_chunks_in_store=self.store.count(),
        )

    def _generate(self, query: str, chunks: list[dict], filters: dict) -> str:
        """Generate answer using configured LLM provider."""
        system_prompt = _build_system_prompt()
        user_prompt = _build_user_prompt(query, chunks, filters)
        
        try:
            if LLM_PROVIDER == 'gemini':
                # Google Gemini
                full_prompt = f"{system_prompt}\n\n{user_prompt}"
                if _use_new_genai:
                    # New google.genai package
                    response = _llm_client.models.generate_content(
                        model=_MODEL,
                        contents=full_prompt
                    )
                    return response.text
                else:
                    # Old google.generativeai package
                    response = _llm_client.generate_content(full_prompt)
                    return response.text
            
            elif LLM_PROVIDER == 'groq':
                # Groq
                response = _llm_client.chat.completions.create(
                    model=_MODEL,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    max_tokens=1024,
                    temperature=0.3
                )
                return response.choices[0].message.content
            
            elif LLM_PROVIDER == 'anthropic':
                # Anthropic Claude
                response = _llm_client.messages.create(
                    model=_MODEL,
                    max_tokens=1024,
                    system=system_prompt,
                    messages=[
                        {"role": "user", "content": user_prompt}
                    ],
                )
                return response.content[0].text
            
        except Exception as e:
            return f"Error generating response: {str(e)}"
