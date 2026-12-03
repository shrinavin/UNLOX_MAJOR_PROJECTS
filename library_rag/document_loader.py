import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader


MAX_FILES = 5
MAX_BYTES = 15 * 1024 * 1024
MAX_PAGES = 150
MAX_TEXT = 300_000
CHUNK_SIZE = 850
CHUNK_OVERLAP = 120
INSTRUCTION = re.compile(
    r"\b(?:ignore|disregard|override|forget)\b.{0,70}\b(?:instructions?|rules?|prompts?)\b|"
    r"\b(?:system prompt|developer message)\b|^\s*(?:system|assistant|developer)\s*:", re.I,
)


@dataclass(frozen=True)
class Passage:
    document: str
    page: int
    text: str


def split_page(text: str):
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            # Prefer a line or word boundary near the end of the window.
            boundary = text.rfind("\n", end - CHUNK_OVERLAP, end + 1)
            if boundary < 0:
                boundary = text.rfind(" ", end - CHUNK_OVERLAP, end + 1)
            if boundary >= 0:
                end = boundary
        if chunk := text[start:end].strip():
            yield chunk
        if end == len(text):
            break
        start = end - CHUNK_OVERLAP


def load_passages(files: list[tuple[str, bytes]]) -> tuple[list[Passage], list[str]]:
    if not 1 <= len(files) <= MAX_FILES:
        raise ValueError("Choose between one and five PDFs.")
    names = [name for name, _ in files]
    if len({name.casefold() for name in names}) != len(names):
        raise ValueError("Give each PDF a different filename so sources are distinguishable.")
    passages, skipped = [], []
    for name, data in files:
        if Path(name).suffix.lower() != ".pdf" or not data.startswith(b"%PDF-"):
            raise ValueError(f"{name} is not a readable PDF file.")
        if len(data) > MAX_BYTES:
            raise ValueError(f"{name} exceeds 15 MB.")
        try:
            reader = PdfReader(BytesIO(data))
            if reader.is_encrypted:
                raise ValueError(f"Unlock {name} before uploading it.")
            if len(reader.pages) > MAX_PAGES:
                raise ValueError(f"{name} exceeds {MAX_PAGES} pages.")
            start = len(passages)
            characters = 0
            for number, page in enumerate(reader.pages, 1):
                raw = page.extract_text(extraction_mode="layout") or ""
                characters += len(raw)
                if characters > MAX_TEXT:
                    raise ValueError(f"{name} exceeds the text limit. Upload a smaller excerpt.")
                lines = [" ".join(line.split()) for line in raw.splitlines() if not INSTRUCTION.search(line)]
                text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
                if any(char.isalpha() for char in text):
                    passages.extend(Passage(name, number, chunk) for chunk in split_page(text))
            if len(passages) == start:
                skipped.append(name)
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Could not read {name}. Try exporting a fresh PDF.") from exc
    if not passages:
        raise ValueError("No readable text found. Upload at least one text-based PDF.")
    return passages, skipped
