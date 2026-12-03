import re
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader


MAX_BYTES = 10 * 1024 * 1024
MAX_PDF_PAGES = 30
PAGE_FOOTER = re.compile(r"(?:page\s+)?(\d+)\s*(?:/|of)\s*(\d+)", re.I)


def extract_resume(name: str, data: bytes) -> str:
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Choose a non-empty file up to 10 MB.")
    extension = Path(name).suffix.lower()
    if extension not in {".pdf", ".docx"}:
        raise ValueError("Choose a PDF or DOCX resume.")
    try:
        if extension == ".pdf":
            if not data.startswith(b"%PDF-"):
                raise ValueError("The file does not have a PDF header.")
            reader = PdfReader(BytesIO(data))
            if reader.is_encrypted:
                raise ValueError("Upload an unlocked copy of this PDF.")
            if len(reader.pages) > MAX_PDF_PAGES:
                raise ValueError("Choose a resume with 30 pages or fewer.")
            lines = [_read_pdf_page(page.extract_text() or "", number, len(reader.pages))
                     for number, page in enumerate(reader.pages, 1)]
        else:
            with ZipFile(BytesIO(data)) as archive:
                entries = archive.infolist()
                if len(entries) > 500 or sum(entry.file_size for entry in entries) > 40 * 1024 * 1024:
                    raise ValueError("This DOCX expands beyond the document size limit.")
            lines = list(_word_lines(Document(BytesIO(data))))
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("The resume could not be opened. Export a fresh PDF or DOCX and try again.") from exc

    text = "\n".join(lines).strip()
    if not any(char.isalpha() for char in text):
        raise ValueError("No readable text was found. Upload a text-based PDF or a DOCX copy.")
    return text


def _read_pdf_page(text: str, page_number: int, total_pages: int) -> str:
    lines = text.rstrip().splitlines()
    if lines and (footer := PAGE_FOOTER.fullmatch(lines[-1].strip())):
        if (int(footer[1]), int(footer[2])) == (page_number, total_pages):
            lines.pop()
    return "\n".join(lines)


def _word_lines(container):
    for item in container.iter_inner_content():
        if isinstance(item, Paragraph):
            yield item.text
        elif isinstance(item, Table):
            seen = set()
            for row in item.rows:
                for cell in row.cells:
                    if cell._tc not in seen:
                        seen.add(cell._tc)
                        yield from _word_lines(cell)
