"""SPIKE: coverage snippets get the page where the searched text is, not where the chunk starts."""
from tools.vector_stores import lightrag_store as ls

PAGES = ["Indice generale e premessa. " * 4, "Sicurezza. Il parametro P20 vale 2 in questa pagina. " * 2, "Fine documento. " * 3]
CLEAN, STARTS = ls.strip_page_markers(ls.page_marked_text(list(enumerate(PAGES, 1))))
CONTENT = CLEAN[len(PAGES[0]) - 30:len(PAGES[0]) + 90].strip()  # starts on p1, the hit is on p2


def test_literal_hit_gets_its_own_page(monkeypatch):
    monkeypatch.setattr(ls, "_load_marked_doc", lambda ws, doc: (CLEAN, STARTS))
    grouped = {7: [("A.pdf (p. 1)", CONTENT, 1, "res7-p1-chunk-000")]}
    out = ls.refine_snippet_pages(grouped, "silo_1", ["p20"])
    assert out[7][0][:3] == ("A.pdf (p. 2)", CONTENT, 2)
    assert out[7][0][3] == "res7-p1-chunk-000"


def test_semantic_window_and_misses_keep_or_fix_page(monkeypatch):
    monkeypatch.setattr(ls, "_load_marked_doc", lambda ws, doc: (CLEAN, STARTS))
    grouped = {7: [("A.pdf (p. 1)", CONTENT, 1, "res7-p1-chunk-000")]}
    out = ls.refine_snippet_pages(grouped, "silo_1", ["zzz"], {"res7-p1-chunk-000": "\u2026Il parametro P20 vale 2"})
    assert out[7][0][2] == 2
    assert ls.refine_snippet_pages(grouped, "silo_1", ["zzz"])[7][0][2] == 1  # not found: unchanged


def test_refine_is_best_effort(monkeypatch):
    def boom(ws, doc):
        raise RuntimeError("db down")
    monkeypatch.setattr(ls, "_load_marked_doc", boom)
    grouped = {7: [("A.pdf (p. 1)", CONTENT, 1, "res7-p1-chunk-000")]}
    assert ls.refine_snippet_pages(grouped, "silo_1", ["p20"]) == grouped
