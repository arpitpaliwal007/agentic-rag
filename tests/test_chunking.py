from agentic_rag.ingest.chunking import chunk_document, pack, split_sections


def test_sections_track_heading_breadcrumbs(sample_document):
    sections = split_sections(sample_document.text)
    breadcrumbs = [s.breadcrumb for s in sections]
    assert "Widget Manual > Installation" in breadcrumbs
    assert "Widget Manual > Troubleshooting" in breadcrumbs


def test_chunks_carry_context_headers(sample_document):
    chunks = chunk_document(sample_document, chunk_size=200, chunk_overlap=40)
    assert chunks
    assert all(chunk.title == "Widget Manual" for chunk in chunks)
    assert any("Installation" in chunk.text for chunk in chunks)
    assert all(chunk.metadata["breadcrumb"] for chunk in chunks if chunk.chunk_index > 0)


def test_chunk_ids_are_stable(sample_document):
    first = chunk_document(sample_document, chunk_size=200, chunk_overlap=40)
    second = chunk_document(sample_document, chunk_size=200, chunk_overlap=40)
    assert [c.id for c in first] == [c.id for c in second]


def test_pack_respects_size_and_overlap():
    units = ["a" * 90 for _ in range(6)]
    chunks = pack(units, size=200, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 260 for c in chunks)  # size + one overlap tail


def test_overlap_must_be_smaller_than_size(sample_document):
    import pytest

    with pytest.raises(ValueError):
        chunk_document(sample_document, chunk_size=100, chunk_overlap=100)


def test_page_markers_become_metadata():
    from agentic_rag.schema import Document

    document = Document(
        id="d", text="[page 7]\nThe answer is 42 and it appears on this page.", source="s.pdf"
    )
    chunks = chunk_document(document)
    assert chunks[0].metadata["page"] == 7
