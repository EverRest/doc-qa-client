"""Tests for multi-format document processing: extraction, cleaning, and chunking."""

import io
import json

import pytest

from ingestion.chunker import chunk_text, clean_text
from ingestion.document_parser import SUPPORTED_EXTENSIONS, extract_document
from ingestion.pipeline import TextChunk, process_document

pytestmark = pytest.mark.unit


class TestCleanText:
    def test_removes_page_numbers(self):
        text = "Hello world Page 1 of 5 some text"
        result = clean_text(text)
        assert "Page 1 of 5" not in result
        assert "Hello world" in result

    def test_removes_header_footer_lines(self):
        text = "Header: Company Name\nActual content here\nFooter: Confidential"
        result = clean_text(text)
        assert "Header:" not in result
        assert "Actual content here" in result

    def test_collapses_whitespace(self):
        text = "Hello    world\n\n\n\n\nParagraph two"
        result = clean_text(text)
        assert "    " not in result
        assert "\n\n\n" not in result

    def test_strips_leading_trailing(self):
        assert clean_text("   content   ") == "content"

    def test_empty_string(self):
        assert clean_text("") == ""
        assert clean_text("   ") == ""


class TestChunkText:
    def test_short_text_single_chunk(self):
        chunks = chunk_text("This is a short text.", size=500)
        assert len(chunks) == 1

    def test_empty_text_no_chunks(self):
        assert chunk_text("", size=500) == []

    def test_whitespace_only_no_chunks(self):
        assert chunk_text("   ", size=500) == []

    def test_splits_long_text(self):
        text = "Sentence one. " * 100
        chunks = chunk_text(text, size=200, overlap=20)
        assert len(chunks) > 1
        assert len(chunks[0]) <= 200

    def test_respects_paragraph_boundaries(self):
        text = "Paragraph one about topic A.\n\nParagraph two about topic B.\n\nParagraph three about topic C."
        chunks = chunk_text(text, size=60, overlap=0)
        assert len(chunks) >= 2

    def test_overlap_creates_continuity(self):
        text = "A" * 200 + "\n\n" + "B" * 200
        chunks = chunk_text(text, size=250, overlap=30)
        if len(chunks) > 1:
            assert chunks[1][:30] == chunks[0][-30:]

    def test_chunk_size_respected(self):
        text = "Word " * 500
        chunks = chunk_text(text, size=100, overlap=0)
        assert all(len(c) <= 100 for c in chunks)


class TestPlainTextExtraction:
    def test_txt_file(self):
        content = b"Hello world. This is a test document."
        pages = extract_document(content, "test.txt")
        assert len(pages) == 1
        assert "Hello world" in pages[0][1]

    def test_md_file(self):
        content = b"# Title\n\nParagraph content here."
        pages = extract_document(content, "readme.md")
        assert len(pages) == 1

    def test_rst_file(self):
        content = b"Title\n=====\n\nSome reStructuredText."
        pages = extract_document(content, "doc.rst")
        assert len(pages) == 1

    def test_log_file(self):
        content = b"2026-01-01 INFO Application started\n2026-01-01 ERROR Something failed"
        pages = extract_document(content, "app.log")
        assert len(pages) == 1
        assert "Application started" in pages[0][1]

    def test_yaml_file(self):
        content = b"name: test\nversion: 1.0\ndescription: A test config"
        pages = extract_document(content, "config.yaml")
        assert len(pages) == 1

    def test_yml_file(self):
        content = b"services:\n  web:\n    image: nginx"
        pages = extract_document(content, "docker-compose.yml")
        assert len(pages) == 1

    def test_ini_file(self):
        content = b"[section]\nkey = value\nanother_key = another_value"
        pages = extract_document(content, "config.ini")
        assert len(pages) == 1

    def test_toml_file(self):
        content = b'[tool.poetry]\nname = "my-project"\nversion = "0.1.0"'
        pages = extract_document(content, "pyproject.toml")
        assert len(pages) == 1

    def test_empty_file_returns_empty(self):
        pages = extract_document(b"", "empty.txt")
        assert pages == []


class TestCSVExtraction:
    def test_basic_csv(self):
        content = b"Name,Age,City\nAlice,30,NYC\nBob,25,LA"
        pages = extract_document(content, "data.csv")
        assert len(pages) == 1
        assert "Alice" in pages[0][1]

    def test_csv_with_pipe_separator_output(self):
        content = b"col1,col2\nval1,val2"
        pages = extract_document(content, "data.csv")
        assert "|" in pages[0][1]

    def test_empty_csv(self):
        pages = extract_document(b"", "empty.csv")
        assert pages == []


class TestHTMLExtraction:
    def test_basic_html(self):
        content = b"<html><body><h1>Title</h1><p>Paragraph content.</p></body></html>"
        pages = extract_document(content, "page.html")
        assert len(pages) == 1
        assert "Title" in pages[0][1]
        assert "Paragraph content" in pages[0][1]

    def test_html_strips_scripts_and_styles(self):
        content = (
            b"<html><head><style>body{color:red}</style></head>"
            b"<body><script>alert(1)</script><p>Real content</p></body></html>"
        )
        pages = extract_document(content, "page.html")
        assert "alert" not in pages[0][1]
        assert "Real content" in pages[0][1]

    def test_htm_extension(self):
        content = b"<p>Works with .htm too</p>"
        pages = extract_document(content, "page.htm")
        assert len(pages) == 1

    def test_empty_html(self):
        pages = extract_document(b"<html><body></body></html>", "empty.html")
        assert pages == []


class TestJSONExtraction:
    def test_basic_json(self):
        data = {"name": "Test", "items": [1, 2, 3]}
        content = json.dumps(data).encode()
        pages = extract_document(content, "data.json")
        assert len(pages) == 1
        assert "Test" in pages[0][1]

    def test_invalid_json_treated_as_text(self):
        content = b"not valid json but still text"
        pages = extract_document(content, "broken.json")
        assert len(pages) == 1


class TestXMLExtraction:
    def test_basic_xml(self):
        content = b"<root><item>Hello</item><item>World</item></root>"
        pages = extract_document(content, "data.xml")
        assert len(pages) == 1
        assert "Hello" in pages[0][1]

    def test_invalid_xml_treated_as_text(self):
        content = b"not valid xml"
        pages = extract_document(content, "broken.xml")
        assert len(pages) == 1


class TestDOCXExtraction:
    def _make_docx(self, paragraphs: list[str]) -> bytes:
        from docx import Document

        doc = Document()
        for p in paragraphs:
            doc.add_paragraph(p)
        buf = io.BytesIO()
        doc.save(buf)
        return buf.getvalue()

    def test_basic_docx(self):
        data = self._make_docx(["First paragraph", "Second paragraph"])
        pages = extract_document(data, "test.docx")
        assert len(pages) == 1
        assert "First paragraph" in pages[0][1]

    def test_empty_docx(self):
        data = self._make_docx([])
        pages = extract_document(data, "empty.docx")
        assert pages == []


class TestPPTXExtraction:
    def _make_pptx(self, slides_text: list[str]) -> bytes:
        from pptx import Presentation

        prs = Presentation()
        for text in slides_text:
            slide = prs.slides.add_slide(prs.slide_layouts[1])
            slide.placeholders[1].text = text
        buf = io.BytesIO()
        prs.save(buf)
        return buf.getvalue()

    def test_basic_pptx(self):
        data = self._make_pptx(["Slide one content", "Slide two content"])
        pages = extract_document(data, "presentation.pptx")
        assert len(pages) == 2
        assert pages[0][0] == 1

    def test_empty_pptx(self):
        from pptx import Presentation

        prs = Presentation()
        buf = io.BytesIO()
        prs.save(buf)
        pages = extract_document(buf.getvalue(), "empty.pptx")
        assert pages == []


class TestXLSXExtraction:
    def _make_xlsx(self, rows: list[list]) -> bytes:
        from openpyxl import Workbook

        wb = Workbook()
        ws = wb.active
        for row in rows:
            ws.append(row)
        buf = io.BytesIO()
        wb.save(buf)
        return buf.getvalue()

    def test_basic_xlsx(self):
        data = self._make_xlsx([["Name", "Age"], ["Alice", 30], ["Bob", 25]])
        pages = extract_document(data, "data.xlsx")
        assert len(pages) == 1
        assert "Alice" in pages[0][1]

    def test_empty_xlsx(self):
        from openpyxl import Workbook

        wb = Workbook()
        buf = io.BytesIO()
        wb.save(buf)
        pages = extract_document(buf.getvalue(), "empty.xlsx")
        assert isinstance(pages, list)


class TestRTFExtraction:
    def test_basic_rtf(self):
        rtf_content = rb"{\rtf1\ansi Hello RTF World}"
        pages = extract_document(rtf_content, "test.rtf")
        assert len(pages) == 1
        assert "Hello RTF World" in pages[0][1]

    def test_empty_rtf(self):
        pages = extract_document(rb"{\rtf1\ansi }", "empty.rtf")
        assert pages == []


class TestUnsupportedFormat:
    def test_returns_empty(self):
        pages = extract_document(b"binary data", "unknown.xyz")
        assert pages == []


class TestSupportedExtensions:
    def test_contains_all_expected(self):
        expected = {".pdf", ".docx", ".pptx", ".xlsx", ".csv", ".html", ".htm",
                    ".json", ".xml", ".txt", ".md", ".rtf", ".epub", ".odt",
                    ".rst", ".log", ".yaml", ".yml", ".ini", ".cfg", ".toml"}
        for ext in expected:
            assert ext in SUPPORTED_EXTENSIONS, f"{ext} missing"


class TestProcessDocument:
    def test_txt_processing(self):
        content = b"This is test content for processing.\n\nSecond paragraph here."
        result = process_document(content, "test.txt")
        assert len(result) >= 1
        assert all(isinstance(c, TextChunk) for c in result)

    def test_chunk_indices_sequential(self):
        content = ("Paragraph. " * 200).encode()
        result = process_document(content, "test.txt", chunk_size=100, chunk_overlap=0)
        indices = [c.chunk_idx for c in result]
        assert indices == list(range(len(result)))

    def test_empty_content_returns_empty(self):
        assert process_document(b"", "empty.txt") == []

    def test_custom_chunk_size(self):
        content = ("Hello world. " * 100).encode()
        small = process_document(content, "test.txt", chunk_size=50, chunk_overlap=0)
        large = process_document(content, "test.txt", chunk_size=500, chunk_overlap=0)
        assert len(small) > len(large)

    def test_docx_processing(self):
        from docx import Document

        doc = Document()
        doc.add_paragraph("Test paragraph one with enough content to be meaningful.")
        doc.add_paragraph("Test paragraph two with different content about another topic.")
        buf = io.BytesIO()
        doc.save(buf)
        result = process_document(buf.getvalue(), "test.docx")
        assert len(result) >= 1
        assert "Test paragraph" in result[0].text

    def test_csv_processing(self):
        content = b"Name,Score\nAlice,95\nBob,87\nCharlie,92"
        result = process_document(content, "scores.csv")
        assert len(result) >= 1

    def test_html_processing(self):
        content = b"<html><body><h1>Title</h1><p>Content paragraph.</p></body></html>"
        result = process_document(content, "page.html")
        assert len(result) >= 1
        assert "Content paragraph" in result[0].text
