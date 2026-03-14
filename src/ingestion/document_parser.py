"""Multi-format document text extraction for the RAG pipeline.

Supported formats:
  Binary:  .pdf, .docx, .pptx, .xlsx, .epub, .odt, .rtf
  Text:    .txt, .md, .csv, .html, .htm, .json, .xml, .rst, .log, .yaml, .yml, .ini, .cfg, .toml
"""

import csv
import io
import json
import xml.etree.ElementTree as ET
from collections.abc import Callable

BINARY_FORMATS = {".pdf", ".docx", ".pptx", ".xlsx", ".epub", ".odt", ".rtf"}

SUPPORTED_EXTENSIONS = (
    ".pdf", ".docx", ".pptx", ".xlsx", ".epub", ".odt", ".rtf",
    ".txt", ".md", ".csv", ".html", ".htm", ".json", ".xml",
    ".rst", ".log", ".yaml", ".yml", ".ini", ".cfg", ".toml",
)


# ── Format-specific extractors ────────────────────────────────────────


def _extract_pdf(data: bytes) -> list[tuple[int | None, str]]:
    import fitz

    doc = fitz.open(stream=data, filetype="pdf")
    pages = []
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text()
        if text.strip():
            pages.append((page_num, text))
    doc.close()
    return pages


def _extract_docx(data: bytes) -> list[tuple[int | None, str]]:
    from docx import Document

    doc = Document(io.BytesIO(data))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    return [(None, "\n\n".join(paragraphs))] if paragraphs else []


def _extract_pptx(data: bytes) -> list[tuple[int | None, str]]:
    from pptx import Presentation

    prs = Presentation(io.BytesIO(data))
    pages = []
    for slide_num, slide in enumerate(prs.slides, start=1):
        texts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                for paragraph in shape.text_frame.paragraphs:
                    text = paragraph.text.strip()
                    if text:
                        texts.append(text)
        if texts:
            pages.append((slide_num, "\n".join(texts)))
    return pages


def _extract_xlsx(data: bytes) -> list[tuple[int | None, str]]:
    from openpyxl import load_workbook

    wb = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    pages = []
    for sheet_idx, sheet in enumerate(wb.worksheets, start=1):
        rows = []
        for row in sheet.iter_rows(values_only=True):
            cells = [str(c) for c in row if c is not None]
            if cells:
                rows.append(" | ".join(cells))
        if rows:
            pages.append((sheet_idx, "\n".join(rows)))
    wb.close()
    return pages


def _extract_csv_text(text: str) -> list[tuple[int | None, str]]:
    reader = csv.reader(io.StringIO(text))
    rows = []
    for row in reader:
        cells = [c.strip() for c in row if c.strip()]
        if cells:
            rows.append(" | ".join(cells))
    return [(None, "\n".join(rows))] if rows else []


def _extract_html(text: str) -> list[tuple[int | None, str]]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    content = soup.get_text(separator="\n", strip=True)
    return [(None, content)] if content.strip() else []


def _extract_rtf(data: bytes) -> list[tuple[int | None, str]]:
    from striprtf.striprtf import rtf_to_text

    rtf_content = data.decode("utf-8", errors="replace")
    text = rtf_to_text(rtf_content)
    return [(None, text)] if text.strip() else []


def _extract_epub(data: bytes) -> list[tuple[int | None, str]]:
    import ebooklib
    from bs4 import BeautifulSoup
    from ebooklib import epub

    book = epub.read_epub(io.BytesIO(data))
    pages = []
    chapter_num = 0
    for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
        soup = BeautifulSoup(item.get_content(), "html.parser")
        text = soup.get_text(separator="\n", strip=True)
        if text.strip():
            chapter_num += 1
            pages.append((chapter_num, text))
    return pages


def _extract_odt(data: bytes) -> list[tuple[int | None, str]]:
    from odf import text as odf_text
    from odf.opendocument import load

    doc = load(io.BytesIO(data))
    paragraphs = []
    for p in doc.getElementsByType(odf_text.P):
        content = ""
        for node in p.childNodes:
            if hasattr(node, "data"):
                content += node.data
            elif hasattr(node, "__str__"):
                content += str(node)
        if content.strip():
            paragraphs.append(content.strip())
    return [(None, "\n\n".join(paragraphs))] if paragraphs else []


def _extract_json_text(text: str) -> list[tuple[int | None, str]]:
    """Extract readable content from JSON by pretty-printing it."""
    try:
        data = json.loads(text)
        pretty = json.dumps(data, indent=2, ensure_ascii=False)
        return [(None, pretty)]
    except json.JSONDecodeError:
        return [(None, text)] if text.strip() else []


def _extract_xml_text(text: str) -> list[tuple[int | None, str]]:
    """Extract text content from all XML elements."""
    try:
        root = ET.fromstring(text)
        texts = []
        for elem in root.iter():
            if elem.text and elem.text.strip():
                texts.append(elem.text.strip())
            if elem.tail and elem.tail.strip():
                texts.append(elem.tail.strip())
        return [(None, "\n".join(texts))] if texts else []
    except ET.ParseError:
        return [(None, text)] if text.strip() else []


def _extract_plain_text(text: str) -> list[tuple[int | None, str]]:
    """Fallback for plain-text formats (.txt, .md, .rst, .log, .yaml, .ini, .cfg, .toml)."""
    return [(None, text)] if text.strip() else []


# ── Dispatch table ────────────────────────────────────────────────────

_BINARY_EXTRACTORS: dict[str, Callable[[bytes], list[tuple[int | None, str]]]] = {
    ".pdf": _extract_pdf,
    ".docx": _extract_docx,
    ".pptx": _extract_pptx,
    ".xlsx": _extract_xlsx,
    ".rtf": _extract_rtf,
    ".epub": _extract_epub,
    ".odt": _extract_odt,
}

_TEXT_EXTRACTORS: dict[str, Callable[[str], list[tuple[int | None, str]]]] = {
    ".csv": _extract_csv_text,
    ".html": _extract_html,
    ".htm": _extract_html,
    ".json": _extract_json_text,
    ".xml": _extract_xml_text,
}

_PLAIN_TEXT_EXTENSIONS = {".txt", ".md", ".rst", ".log", ".yaml", ".yml", ".ini", ".cfg", ".toml"}


# ── Public API ────────────────────────────────────────────────────────


def extract_document(content: bytes, filename: str) -> list[tuple[int | None, str]]:
    """Extract text from a document based on its file extension.

    Returns list of (page_or_section_number, text) tuples.
    """
    ext = filename.rsplit(".", 1)[-1] if "." in filename else ""
    ext = f".{ext.lower()}"

    if ext in _BINARY_EXTRACTORS:
        return _BINARY_EXTRACTORS[ext](content)

    text = content.decode("utf-8", errors="replace")

    if ext in _TEXT_EXTRACTORS:
        return _TEXT_EXTRACTORS[ext](text)

    if ext in _PLAIN_TEXT_EXTENSIONS:
        return _extract_plain_text(text)

    return []
