"""Structure-aware chunking.

Fixed-window splitting cuts sentences in half and throws away the heading context
that makes a passage mean anything. So instead:

  headings -> paragraphs -> sentences -> hard wrap

with `chunk_overlap` chars of tail carried into the next chunk, and the document
title + heading breadcrumb prepended to every chunk before it gets embedded.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from agentic_rag.schema import Chunk, Document, stable_id

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")
_PAGE_RE = re.compile(r"\[page (\d+)\]")


@dataclass(slots=True)
class Section:
    breadcrumb: str
    text: str


def split_sections(text: str) -> list[Section]:
    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        return [Section(breadcrumb="", text=text)]

    sections: list[Section] = []
    preamble = text[: matches[0].start()].strip()
    if preamble:
        sections.append(Section(breadcrumb="", text=preamble))

    stack: list[tuple[int, str]] = []
    for index, match in enumerate(matches):
        level = len(match.group(1))
        heading = match.group(2).strip()
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, heading))
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[match.end() : end].strip()
        if body:
            sections.append(Section(breadcrumb=" > ".join(h for _, h in stack), text=body))
    return sections


def _split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def _hard_wrap(text: str, size: int) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)]


def _units(text: str, size: int) -> list[str]:
    """Split into the biggest pieces that still fit in `size`."""
    units: list[str] = []
    for paragraph in _split_paragraphs(text):
        if len(paragraph) <= size:
            units.append(paragraph)
            continue
        for sentence in _SENTENCE_RE.split(paragraph):
            sentence = sentence.strip()
            if not sentence:
                continue
            if len(sentence) <= size:
                units.append(sentence)
            else:
                units.extend(_hard_wrap(sentence, size))
    return units


def pack(units: list[str], size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    current: list[str] = []
    length = 0
    for unit in units:
        if current and length + len(unit) + 2 > size:
            chunks.append("\n\n".join(current))
            if overlap > 0:
                tail = "\n\n".join(current)[-overlap:]
                current = [tail] if tail else []
                length = len(tail)
            else:
                current, length = [], 0
        current.append(unit)
        length += len(unit) + 2
    if current:
        chunks.append("\n\n".join(current))
    return [c.strip() for c in chunks if c.strip()]


def chunk_document(
    document: Document,
    *,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
    add_context_header: bool = True,
) -> list[Chunk]:
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks: list[Chunk] = []
    index = 0
    for section in split_sections(document.text):
        for body in pack(_units(section.text, chunk_size), chunk_size, chunk_overlap):
            # The H1 usually *is* the document title; do not print it twice.
            breadcrumb = section.breadcrumb
            if breadcrumb.startswith(document.title):
                header = breadcrumb
            else:
                header = " | ".join(p for p in (document.title, breadcrumb) if p)
            text = f"{header}\n\n{body}" if (add_context_header and header) else body
            page = _PAGE_RE.search(body)
            metadata = {
                **document.metadata,
                "breadcrumb": section.breadcrumb,
                "char_len": len(body),
            }
            if page:
                metadata["page"] = int(page.group(1))
            chunks.append(
                Chunk(
                    id=stable_id(document.id, str(index), body[:80]),
                    text=text,
                    doc_id=document.id,
                    source=document.source,
                    title=document.title,
                    chunk_index=index,
                    metadata=metadata,
                )
            )
            index += 1
    return chunks


def chunk_documents(documents: list[Document], **kwargs) -> list[Chunk]:
    out: list[Chunk] = []
    for document in documents:
        out.extend(chunk_document(document, **kwargs))
    return out
