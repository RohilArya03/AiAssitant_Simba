from unittest.mock import patch
from app.rag.chunker import pack_paragraphs
from app.rag.pipeline import run_rag_pipeline
from app.rag.vector_store import build_vector_store
from app.rag.search import search

def test_build_vector_store_drops_removed_chunks_and_reuses_embeddings(tmp_path):
    with patch("app.rag.vector_store.VECTOR_STORE_DIR", str(tmp_path)), \
         patch("app.rag.vector_store.embed_text", return_value=[0.1, 0.2]) as fake_embed:
        build_vector_store(["a", "b"], "store.pkl")
        assert fake_embed.call_count == 2

        store = build_vector_store(["a", "c"], "store.pkl")

    assert [text for text, _ in store] == ["a", "c"]   # "b" is gone
    assert fake_embed.call_count == 3                   # only "c" was newly embedded

def test_pipeline_skips_rerank_when_nothing_relevant(tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_text("Rent is due on the first.")

    with patch("app.rag.vector_store.VECTOR_STORE_DIR", str(tmp_path)), \
         patch("app.rag.vector_store.embed_text", return_value=[1.0, 0.0]), \
         patch("app.rag.pipeline.search", return_value=[]), \
         patch("app.rag.pipeline.rerank") as mock_rerank:
        result = run_rag_pipeline("hello!", notes_file_path=str(notes), store_filename="store.pkl")

    assert result == []
    mock_rerank.assert_not_called()

def test_search_drops_chunks_below_min_score():
    store = [("relevant", [1.0, 0.0]), ("unrelated", [0.0, 1.0])]

    with patch("app.rag.search.embed_text", return_value=[1.0, 0.0]):
        results = search("question", store, top_k=5, min_score=0.5)

    assert results == ["relevant"]

def test_pack_paragraphs_keeps_notes_separate_when_merge_disabled():
    notes = ["Rent is due on the 1st.", "Grocery list: milk, eggs."]

    chunks = pack_paragraphs(notes, max_chunk_size=500, merge_paragraphs=False)

    assert chunks == notes