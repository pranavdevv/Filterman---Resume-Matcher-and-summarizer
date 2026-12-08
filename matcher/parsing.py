"""Extract and normalize plain text from uploaded PDF, DOCX, and TXT resume files.

Why: Downstream NLP extractors and scorers expect clean, uniformly formatted plain
text regardless of whether the recruiter uploads PDF, Word, or text documents.
"""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import BinaryIO, Union

import docx
import pdfplumber

# Common Unicode bullet characters mapped to a standard ASCII dash.
_BULLET_PATTERN = re.compile(r"[\u2022\u25cf\u25aa\u25e6\u2023\u2043\u2219\uf0b7]")


def normalize_text(raw_text: str) -> str:
    """Normalize bullets, line endings, and excessive whitespace."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = _BULLET_PATTERN.sub("-", text)
    # Normalize non-breaking spaces and tabs to single spaces.
    text = text.replace("\u00a0", " ").replace("\t", " ")

    cleaned_lines = []
    for line in text.split("\n"):
        # Collapse repeated internal spaces while keeping line boundaries intact.
        collapsed = re.sub(r" {2,}", " ", line).strip()
        cleaned_lines.append(collapsed)

    joined = "\n".join(cleaned_lines)
    # Collapse three or more consecutive newlines into at most one blank line.
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def _extract_pdf_text(data: bytes) -> str:
    """Extract text from all pages of an in-memory PDF."""
    pages_text: list[str] = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            if page_text.strip():
                pages_text.append(page_text)
    return "\n\n".join(pages_text)


def _extract_docx_text(data: bytes) -> str:
    """Extract text from DOCX paragraphs and table cells in memory."""
    document = docx.Document(io.BytesIO(data))
    parts: list[str] = []

    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            parts.append(paragraph.text)

    for table in document.tables:
        for row in table.rows:
            row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_cells:
                parts.append(" | ".join(row_cells))

    return "\n".join(parts)


def _extract_txt_text(data: bytes) -> str:
    """Decode plain text bytes using UTF-8 with a safe fallback."""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1", errors="replace")


def to_text(uploaded_file: Union[str, Path, BinaryIO]) -> str:
    """Convert an uploaded file (or file path) to normalized plain text.

    Raises ValueError if the extension is unsupported or no readable text is found
    (for example, an image-only scanned PDF).
    """
    if isinstance(uploaded_file, (str, Path)):
        path = Path(uploaded_file)
        filename = path.name
        data = path.read_bytes()
    else:
        filename = getattr(uploaded_file, "name", "uploaded_file.txt")
        if hasattr(uploaded_file, "getvalue"):
            data = uploaded_file.getvalue()
        else:
            uploaded_file.seek(0)
            data = uploaded_file.read()

    ext = Path(filename).suffix.lower()

    if ext == ".pdf":
        raw_text = _extract_pdf_text(data)
    elif ext == ".docx":
        raw_text = _extract_docx_text(data)
    elif ext == ".txt":
        raw_text = _extract_txt_text(data)
    else:
        raise ValueError(
            f"Unsupported file format '{ext}' for '{filename}'. Please upload PDF, DOCX, or TXT files."
        )

    cleaned = normalize_text(raw_text)
    if not cleaned:
        raise ValueError(
            f"No readable text found in '{filename}'. If it is a scanned/image PDF, OCR is required."
        )
    return cleaned
