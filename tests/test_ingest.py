from pathlib import Path

from agentic_rag.ingest.loaders import load_file
from agentic_rag.ingest.pipeline import IngestionPipeline


def test_markdown_loader_derives_a_title(tmp_path):
    path = tmp_path / "guide.md"
    path.write_text("# Deployment Guide\n\nRun the thing.")
    document = load_file(path)
    assert document.title == "Deployment Guide"
    assert document.metadata["extension"] == ".md"


def test_unsupported_and_empty_files_are_skipped(tmp_path):
    binary = tmp_path / "a.bin"
    binary.write_bytes(b"\x00\x01")
    assert load_file(binary) is None
    empty = tmp_path / "b.md"
    empty.write_text("   ")
    assert load_file(empty) is None


def test_reingesting_unchanged_files_is_a_no_op(settings, tmp_path):
    doc = tmp_path / "note.md"
    doc.write_text("# Note\n\nThe activation code is QZ-9981 for the beta program.")
    pipeline = IngestionPipeline(settings)

    first = pipeline.ingest_paths([doc])
    assert first.files_ingested == 1

    second = pipeline.ingest_paths([doc])
    assert second.files_ingested == 0
    assert second.files_skipped == 1

    forced = pipeline.ingest_paths([doc], force=True)
    assert forced.files_ingested == 1


def test_ingested_text_is_retrievable(settings):
    pipeline = IngestionPipeline(settings)
    pipeline.ingest_text(
        "The maintenance window for cluster ZR-7 is every Tuesday at 02:00 UTC.",
        source="runbook",
        title="Runbook",
    )
    from agentic_rag.store import build_retriever

    hits = build_retriever(settings).retrieve("ZR-7 maintenance window", top_k=5)
    assert any("ZR-7" in hit.chunk.text for hit in hits)


def test_missing_paths_are_reported_not_raised(settings):
    stats = IngestionPipeline(settings).ingest_paths([Path("/definitely/not/here")])
    assert stats.errors
