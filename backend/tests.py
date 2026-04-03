"""
tests.py
--------
Unit and integration tests for the Filtered Semantic Search RAG Bot.

Run with:  pytest tests.py -v
"""

import os
import textwrap
from unittest.mock import MagicMock, patch

import pytest

from pdf_processor import PDFProcessor, TextChunk
from rag_engine import QueryParser, FilterIntent
from vector_store import VectorStore


# ─────────────────────────────────────────────────────────────────────────────
# QueryParser unit tests
# ─────────────────────────────────────────────────────────────────────────────

class TestQueryParser:
    def setup_method(self):
        self.parser = QueryParser()
        self.chapters = [
            "Chapter 1: Introduction",
            "Chapter 2: Literature Review",
            "Chapter 3: Methodology",
            "Chapter 4: Results",
        ]

    def test_extracts_exact_page(self):
        intent = self.parser.parse("What is said on page 7 about gradients?", self.chapters)
        assert intent.page_number == 7
        assert "gradients" in intent.cleaned_query

    def test_extracts_page_range(self):
        intent = self.parser.parse("Summarize pages 10-20", self.chapters)
        assert intent.page_range == (10, 20)

    def test_extracts_chapter_by_number(self):
        intent = self.parser.parse("In chapter 3, explain the methodology", self.chapters)
        assert intent.chapter_title == "Chapter 3: Methodology"

    def test_extracts_section(self):
        intent = self.parser.parse("What does the results section say about accuracy?", self.chapters)
        assert intent.section_title is not None
        assert "results" in intent.section_title.lower()

    def test_extracts_doc_id(self):
        intent = self.parser.parse("From document ml_paper what are the contributions?", self.chapters)
        assert intent.doc_id == "ml_paper"

    def test_no_filters_on_plain_query(self):
        intent = self.parser.parse("What is a transformer?", [])
        assert intent.page_number is None
        assert intent.chapter_title is None
        assert intent.section_title is None
        assert intent.doc_id is None

    def test_cleaned_query_removes_filter_phrases(self):
        intent = self.parser.parse("On page 5, what is discussed?", [])
        assert "page" not in intent.cleaned_query.lower()

    def test_page_range_with_dash(self):
        intent = self.parser.parse("Pages 1-5 summary please", [])
        assert intent.page_range == (1, 5)

    def test_page_range_with_to(self):
        intent = self.parser.parse("Pages 3 to 8", [])
        assert intent.page_range == (3, 8)


# ─────────────────────────────────────────────────────────────────────────────
# VectorStore._build_where unit tests
# ─────────────────────────────────────────────────────────────────────────────

class TestBuildWhere:
    def test_no_filters_returns_none(self):
        result = VectorStore._build_where(None, None, None, None, None, None)
        assert result is None

    def test_single_filter_no_and_wrapping(self):
        result = VectorStore._build_where("my_doc", None, None, None, None, None)
        assert result == {"doc_id": {"$eq": "my_doc"}}

    def test_page_range_generates_gte_lte(self):
        result = VectorStore._build_where(None, None, (5, 10), None, None, None)
        assert result == {
            "$and": [
                {"page_number": {"$gte": 5}},
                {"page_number": {"$lte": 10}},
            ]
        }

    def test_multiple_filters_wrapped_in_and(self):
        result = VectorStore._build_where("doc1", None, None, "Chapter 1", None, None)
        assert result == {
            "$and": [
                {"doc_id": {"$eq": "doc1"}},
                {"chapter_title": {"$eq": "Chapter 1"}},
            ]
        }

    def test_exact_page_filter(self):
        result = VectorStore._build_where(None, 7, None, None, None, None)
        assert result == {"page_number": {"$eq": 7}}

    def test_min_word_count(self):
        result = VectorStore._build_where(None, None, None, None, None, 50)
        assert result == {"word_count": {"$gte": 50}}


# ─────────────────────────────────────────────────────────────────────────────
# PDFProcessor unit tests (without real PDF)
# ─────────────────────────────────────────────────────────────────────────────

class TestPDFProcessor:
    def setup_method(self):
        self.proc = PDFProcessor(chunk_size=10, overlap=2)

    def test_split_short_text_single_chunk(self):
        chunks = self.proc._split_into_chunks("hello world foo bar")
        assert len(chunks) == 1
        assert "hello" in chunks[0]

    def test_split_long_text_multiple_chunks(self):
        words = ["word"] * 25
        text = " ".join(words)
        chunks = self.proc._split_into_chunks(text)
        assert len(chunks) > 1

    def test_overlap_present_in_adjacent_chunks(self):
        words = [f"w{i}" for i in range(30)]
        text = " ".join(words)
        chunks = self.proc._split_into_chunks(text)
        if len(chunks) >= 2:
            last_words_chunk1 = set(chunks[0].split()[-self.proc.overlap:])
            first_words_chunk2 = set(chunks[1].split()[:self.proc.overlap])
            assert last_words_chunk1 & first_words_chunk2  # overlap exists

    def test_empty_text_returns_empty(self):
        chunks = self.proc._split_into_chunks("")
        assert chunks == []

    def test_heading_detection_chapter(self):
        from pdf_processor import _detect_heading_level
        level, text = _detect_heading_level("Chapter 1: Introduction", 18.0, 12.0)
        assert level == "chapter"

    def test_heading_detection_body(self):
        from pdf_processor import _detect_heading_level
        level, text = _detect_heading_level("This is a normal paragraph.", 12.0, 12.0)
        assert level is None


# ─────────────────────────────────────────────────────────────────────────────
# Integration test: FilterIntent.active_filters
# ─────────────────────────────────────────────────────────────────────────────

class TestFilterIntent:
    def test_active_filters_omits_none(self):
        intent = FilterIntent(doc_id="paper", page_number=None, chapter_title="Intro")
        af = intent.active_filters
        assert "doc_id" in af
        assert "chapter_title" in af
        assert "page_number" not in af

    def test_empty_intent_no_active_filters(self):
        intent = FilterIntent()
        assert intent.active_filters == {}


# ─────────────────────────────────────────────────────────────────────────────
# Edge-case tests
# ─────────────────────────────────────────────────────────────────────────────

class TestEdgeCases:
    def test_parser_with_no_chapters_list(self):
        parser = QueryParser()
        intent = parser.parse("In chapter 2, what is the model?", available_chapters=None)
        # Without chapters list, chapter_title should be None (can't resolve)
        assert intent.chapter_title is None

    def test_build_where_page_range_and_doc_combined(self):
        result = VectorStore._build_where("my_doc", None, (1, 5), None, None, None)
        assert result["$and"][0] == {"doc_id": {"$eq": "my_doc"}}

    def test_processor_chunk_size_1(self):
        proc = PDFProcessor(chunk_size=1, overlap=0)
        chunks = proc._split_into_chunks("a b c d")
        assert len(chunks) == 4

    def test_processor_overlap_clamp(self):
        """overlap >= chunk_size should not cause infinite loop"""
        proc = PDFProcessor(chunk_size=3, overlap=5)
        # step = max(1, 3-5) = max(1,-2) = 1
        chunks = proc._split_into_chunks("a b c d e f")
        assert len(chunks) > 0
