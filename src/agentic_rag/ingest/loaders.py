"""Files on disk -> Document.

Registered by extension. pypdf/python-docx/bs4 are imported lazily so a text-only
install still works.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterable
from pathlib import Path

from agentic_rag.schema import Document, stable_id

log = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf", ".html", ".htm", ".docx", ".json", ".jsonl"}


def load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def load_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as exc:  # a single malformed page must not kill the run
            log.warning("pdf page %s of %s failed to parse: %s", number, path.name, exc)
            text = ""
        if text.strip():
            pages.append(f"[page {number}]\n{text}")
    return "\n\n".join(pages)


def load_html(path: Path) -> str:
    raw = load_text(path)
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(raw, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "noscript"]):
            tag.decompose()
        text = soup.get_text("\n")
    except ImportError:
        text = re.sub(r"<[^>]+>", " ", raw)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def load_docx(path: Path) -> str:
    import docx

    document = docx.Document(str(path))
    blocks = [p.text for p in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            blocks.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n".join(b for b in blocks if b.strip())


def load_json(path: Path) -> str:
    import json

    raw = load_text(path)
    if path.suffix == ".jsonl":
        records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    else:
        parsed = json.loads(raw)
        records = parsed if isinstance(parsed, list) else [parsed]
    parts = []
    for record in records:
        if isinstance(record, dict):
            parts.append("\n".join(f"{k}: {v}" for k, v in record.items()))
        else:
            parts.append(str(record))
    return "\n\n".join(parts)


LOADERS: dict[str, Callable[[Path], str]] = {
    ".txt": load_text,
    ".md": load_text,
    ".markdown": load_text,
    ".pdf": load_pdf,
    ".html": load_html,
    ".htm": load_html,
    ".docx": load_docx,
    ".json": load_json,
    ".jsonl": load_json,
}


def _derive_title(path: Path, text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip().lstrip("# ").strip()
        if 3 < len(stripped) < 160:
            return stripped
    return path.stem.replace("_", " ").replace("-", " ").title()


def load_file(path: Path) -> Document | None:
    loader = LOADERS.get(path.suffix.lower())
    if loader is None:
        return None
    try:
        text = loader(path)
    except Exception as exc:
        log.error("failed to load %s: %s", path, exc)
        return None
    text = text.strip()
    if not text:
        log.warning("no extractable text in %s", path)
        return None
    return Document(
        id=stable_id(str(path.resolve())),
        text=text,
        source=str(path),
        title=_derive_title(path, text),
        metadata={"filename": path.name, "extension": path.suffix.lower(), "chars": len(text)},
    )


def discover(root: Path) -> Iterable[Path]:
    if root.is_file():
        yield root
        return
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            yield path


def load_directory(root: Path) -> list[Document]:
    documents = []
    for path in discover(root):
        document = load_file(path)
        if document is not None:
            documents.append(document)
    log.info("loaded %d documents from %s", len(documents), root)
    return documents
