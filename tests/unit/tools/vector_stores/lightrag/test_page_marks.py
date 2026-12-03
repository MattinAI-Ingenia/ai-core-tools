"""SPIKE: [p.N] marks inside the chunk text the LLM reads (see lightrag_store.annotate_page_marks)."""
import json

from lightrag.utils import render_chunks_context_text

from tools.vector_stores import lightrag_store as ls

PAGES = ["Pagina uno testo. " * 3, "Pagina due: il valore e 175 kg. " * 3, "Pagina tre fine. " * 2]
DOC = ls.page_marked_text(list(enumerate(PAGES, 1)))
CLEAN, STARTS = ls.strip_page_markers(DOC)


def _chunk(a, b):
    return CLEAN[a:b].strip()


def test_marks_each_boundary_inside_chunk():
    content = _chunk(len(PAGES[0]) - 15, len(PAGES[0]) + len(PAGES[1]) + 10)
    first, last, marked = ls.mark_chunk_pages(CLEAN, STARTS, content)
    assert (first, last) == (1, 3)
    assert "\n[p.2]\n" in marked and "\n[p.3]\n" in marked
    assert marked.replace("\n[p.2]\n", "").replace("\n[p.3]\n", "") == content


def test_chunk_inside_one_page_is_untouched():
    content = _chunk(len(PAGES[0]) + 5, len(PAGES[0]) + 40)
    assert ls.mark_chunk_pages(CLEAN, STARTS, content) == (2, 2, content)
    assert ls.mark_chunk_pages(CLEAN, STARTS, "not in the document") is None


def test_annotate_rewrites_real_lightrag_context(monkeypatch):
    monkeypatch.setattr(ls, "_load_marked_doc", lambda ws, doc: (CLEAN, STARTS))
    content = _chunk(len(PAGES[0]) - 15, len(PAGES[0]) + 60)
    other = 'solo "virgolette" e \\ backslash, nessun confine'
    ctx = render_chunks_context_text([
        {"reference_id": "1", "content": content}, {"reference_id": "2", "content": other}])
    response = {"llm_response": {"content": "KG...\n" + ctx},
                "data": {"chunks": [
                    {"chunk_id": "res7-p1-chunk-000", "content": content, "file_path": "a.pdf"},
                    {"chunk_id": "res7-p2-chunk-001", "content": other, "file_path": "a.pdf"}]}}
    ls.annotate_page_marks(response, "silo_1")
    new_ctx = response["llm_response"]["content"]
    assert "[p.2]" in new_ctx and json.dumps(other, ensure_ascii=False) in new_ctx
    assert response["data"]["chunks"][0]["page_end"] == 2
    assert "page_end" not in response["data"]["chunks"][1]
    graph = ls._normalize_lightrag_graph(response)
    assert graph["data"]["chunks"][0]["file_path"] == "a.pdf (p. 1-2)"
    assert ls._page_label("a.pdf (p. 1-2)", 1, 2) == "a.pdf (p. 1-2)"  # idempotent


def test_annotate_is_best_effort(monkeypatch):
    def boom(ws, doc):
        raise RuntimeError("db down")
    monkeypatch.setattr(ls, "_load_marked_doc", boom)
    response = {"llm_response": {"content": "x"}, "data": {"chunks": [
        {"chunk_id": "res7-p1-chunk-000", "content": "c", "file_path": "a.pdf"}]}}
    ls.annotate_page_marks(response, "silo_1")
    assert response["llm_response"]["content"] == "x"


def test_page_marks_on_by_default_and_false_turns_them_off(monkeypatch):
    from tools.vector_stores.lightrag_store import page_marks_enabled

    monkeypatch.delenv("LIGHTRAG_PAGE_MARKS", raising=False)
    assert page_marks_enabled()
    monkeypatch.setenv("LIGHTRAG_PAGE_MARKS", "false")
    assert not page_marks_enabled()
