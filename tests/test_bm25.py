from agentic_rag.ingest.chunking import chunk_document
from agentic_rag.retrieval.bm25 import BM25Index, tokenize


def test_tokenize_drops_stopwords():
    assert tokenize("The quick brown fox") == ["quick", "brown", "fox"]


def test_exact_identifier_beats_prose(sample_document):
    index = BM25Index()
    index.add(chunk_document(sample_document, chunk_size=200, chunk_overlap=20))
    hits = index.search("E-204 sensor disconnected", top_k=3)
    assert hits
    assert "E-204" in hits[0].chunk.text


def test_empty_index_and_empty_query_are_safe(sample_document):
    assert BM25Index().search("anything") == []
    index = BM25Index()
    index.add(chunk_document(sample_document))
    assert index.search("the and of") == []


def test_persistence_roundtrip(tmp_path, sample_document):
    index = BM25Index()
    index.add(chunk_document(sample_document, chunk_size=200, chunk_overlap=20))
    path = tmp_path / "bm25.pkl"
    index.save(path)
    restored = BM25Index.load(path)
    assert len(restored) == len(index)
    assert restored.search("WX-4471")[0].chunk.text == index.search("WX-4471")[0].chunk.text


def test_adding_twice_does_not_duplicate(sample_document):
    chunks = chunk_document(sample_document)
    index = BM25Index()
    index.add(chunks)
    index.add(chunks)
    assert len(index) == len(chunks)
