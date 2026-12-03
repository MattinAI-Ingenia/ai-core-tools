"""LightRAG implementation of the vector store interface.

This module provides a LightRAG-backed implementation of
:class:`VectorStoreInterface`, wrapping ``lightrag-hku==1.5.8``'s embedded
Python API behind the same abstract interface used by PGVectorStore and
QdrantStore.

All ``lightrag`` imports are **lazy** (inside methods) so this file is
importable even when ``lightrag-hku`` is not installed.

Note: Requires ``lightrag-hku`` and its storage extras:
    pip install 'lightrag-hku[offline-storage]==1.5.8'
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import shutil
import threading
import time
import tempfile
import weakref
from bisect import bisect_right
from typing import Any, Dict, List, Optional, Tuple, Union

from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import Field

from tools.vector_stores.vector_store_interface import VectorStoreInterface
from utils.logger import get_logger

logger = get_logger(__name__)


class _DropUnconfiguredRoleLog(logging.Filter):
    """Hide LightRAG's per-role config line for the ``query`` role.

    We deliberately never configure the ``query`` role — we use
    ``only_need_context=True`` so the agent's own LLM produces the answer — so
    its config line renders as noise (``- query: None/None, host=None, ...``).
    We drop only that role's line and keep every other role (including
    ``vlm``, which should show whenever it is configured).
    """

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if (
            isinstance(args, tuple)
            and len(args) == 6
            and isinstance(record.msg, str)
            and record.msg.lstrip().startswith("- %s: %s/%s")
            and args[0] == "query"
        ):
            return False  # suppress only the unconfigurable query role
        return True


# Installed once at import; LightRAG's logger is the module-level "lightrag".
logging.getLogger("lightrag").addFilter(_DropUnconfiguredRoleLog())

# (no constant) — the feeder waits out pipeline fences for as long as they
# last. A resume's manual-retry request freezes ingress until the pipeline
# drains to idle: that is the WHOLE first pass, which on this corpus runs
# ~45 min. The fence is guaranteed to clear when the pass exits (LightRAG
# clears it in the run's finally), so waiting is always bounded by the pass;
# a fixed cap here instead killed the feeder mid-run and stranded every
# resource the primed window hadn't reached.

# Upper bound for one adelete_by_doc_id call. Covers entity-rebuild LLM
# summary calls (LLM workers time out at 120/240s).
LIGHTRAG_DOC_DELETE_TIMEOUT_S = 600.0

# How long a SINGLE enqueue call may take before it is treated as hung.
# _aenqueue does no LLM work (just a doc_status/storage write, normally
# sub-second), so this is far below the LLM worker timeouts (120s/240s,
# logged at RAG init) on purpose — those bound genuine generation time, this
# bounds a call that should never be slow. Found live: a stale pooled
# connection (CLOSE_WAIT to Qdrant/the LLM host, left behind by an earlier
# transient disconnect) can wedge this call forever with no exception raised,
# which wedges the feeder — a single sequential loop — with it. Nothing else
# in the batch notices: already-fed resources keep finishing on their own
# connections while every resource still waiting simply never gets fed,
# completely silently. Nearly an hour of a real run's silence traced back to
# exactly this before this timeout existed.
FEED_ENQUEUE_CALL_TIMEOUT_S = 60

# Valid LightRAG query modes — used for pass-through validation.
_LIGHTRAG_MODES = frozenset({"local", "global", "hybrid", "naive", "mix", "bypass"})

# Maps a silo's chunking strategy to LightRAG's native ``process_options``
# selector char (see lightrag.constants.PROCESS_OPTION_CHUNK_*). Unknown or
# legacy values (e.g. the old "token_window") fall back to fixed-token "F".
# Not fed to LightRAG's own selector anymore (see _ainsert) -- every document
# now goes through the page-aware ``chunking_func`` hook, and this feeds
# _resolve_strategy_options there instead.
_CHUNK_STRATEGY_OPTION = {
    "fixed_token": "F",
    "recursive_character": "R",
    "semantic_vector": "V",
    "paragraph_semantic": "P",
}

# Spanish translation of LightRAG's own English default entity-type list
# (Person, Creature, Organization, Location, Event, Concept, Method, Content,
# Data, Artifact, NaturalObject). Used only when a silo's language is Spanish
# and no explicit lightrag_entity_types was configured — LightRAG does not
# localize this list itself, so this project maintains the translation.
# Keep in sync with the frontend copy in
# frontend/src/components/forms/LightRAGAdvancedSettings.tsx.
_SPANISH_DEFAULT_ENTITY_TYPES = [
    "Persona", "Criatura", "Organización", "Lugar", "Evento",
    "Concepto", "Método", "Contenido", "Datos", "Artefacto", "ObjetoNatural",
]


def _parse_entity_types(raw: Optional[str]) -> List[str]:
    """Split a comma-separated entity-types string into a clean list.

    Trims whitespace, drops empty items, and drops case-insensitive
    duplicates (keeping the first occurrence).
    """
    if not raw:
        return []
    seen: set[str] = set()
    result: List[str] = []
    for item in raw.split(","):
        cleaned = item.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(cleaned)
    return result


def _build_entity_types_guidance(entity_types: List[str]) -> str:
    """Render a type list into LightRAG's ``entity_types_guidance`` shape.

    LightRAG 1.5.8 does not accept a bare type list — its extraction
    prompt only reads ``addon_params['entity_types_guidance']``, a
    multi-line instruction string (see ``lightrag/prompt.py``'s
    ``default_entity_types_guidance``). This mirrors that shape (header
    sentence + one bullet per type) without per-type descriptions, since
    this project only collects type names from the user, not descriptions.
    """
    bullets = "\n".join(f"- {entity_type}" for entity_type in entity_types)
    return (
        "Classify each entity using one of the following types. "
        "If no type fits, use `Other`.\n\n" + bullets
    )


def _source_label_from_metadata(metadata: dict) -> str:
    """Build a human-readable source label for a chunk from its document metadata.

    Prefers the original file name and appends the page number when available
    (PDFs carry ``page``). Falls back through other known location keys, and
    finally to LightRAG's own ``"unknown_source"`` sentinel so the UI can detect
    and label truly source-less chunks consistently. A whole-file Resource
    Document has no ``page`` key in its metadata, so its label is just the bare
    file name; readers (``_page_label``) rebuild the "(p. N)" suffix from the
    chunk id instead.
    """
    name = (
        metadata.get("name")
        or metadata.get("file_name")
        or metadata.get("source")
        or metadata.get("ref")
    )
    if not name:
        return "unknown_source"

    # Keep just the file name, not the full path.
    label = str(name).replace("\\", "/").split("/")[-1]

    page = metadata.get("page")
    if page is not None:
        label = f"{label} (p. {page})"
    return label


# A page marker is a whole line matching ``^<<<page:([1-9]\d*)>>>$`` with
# exactly one "\n" immediately after it; text counts as page-marked only when
# it STARTS with such a line (see strip_page_markers). Used to carry PDF page
# boundaries through a single whole-file chunking call (see
# _achunk_page_aware) instead of chunking one LightRAG document per page.
# The digit group is capped at 6 digits (no real PDF has anywhere near
# 999999 pages) so a pathological page number can never hit Python's
# int-string conversion limit or risk overflowing the ~255-char chunk-id
# column once prefixed.
_PAGE_MARKER_RE = re.compile(r"^<<<page:([1-9][0-9]{0,5})>>>$", re.MULTILINE)

# A line that merely LOOKS like a marker (real page content, not our own
# join) — neutralised by page_marked_text before marking so it can never be
# mistaken for a real marker later. Same digit cap as _PAGE_MARKER_RE.
_PAGE_MARKER_LOOKALIKE_RE = re.compile(r"^([ \t]*)<<<(page:[0-9]{1,6}>>>[ \t]*)$", re.MULTILINE)


def neutralize_page_text(text: str) -> str:
    """Sanitize *text* and defuse lines that look like ``<<<page:N>>>`` markers.

    Runs LightRAG's own ``sanitize_text_for_encoding`` first, so an encoded
    lookalike (``&lt;&lt;&lt;page:9&gt;&gt;&gt;``) is caught too, then re-escapes
    every ``&``: LightRAG unescapes the stored text once more later, and an
    escaped ``&amp;`` can only come back as ``&``, never as a new entity that
    forges a page boundary. Used for PDF pages (``page_marked_text``) and for
    whole-file non-PDF Documents, which also get a ``res{N}`` id.
    """
    from lightrag.utils import sanitize_text_for_encoding  # noqa: WPS433

    return _PAGE_MARKER_LOOKALIKE_RE.sub(
        r"\1<<\2", sanitize_text_for_encoding(text)
    ).replace("&", "&amp;")


def page_marked_text(pages) -> str:
    """Join ``(page_number, cleaned_text)`` pairs into one page-marked string.

    Each page is prefixed with its own ``<<<page:N>>>`` marker line so a
    single whole-file chunking call can still recover which page a chunk
    came from (see strip_page_markers / _achunk_page_aware). Each page's text
    is neutralised first (see ``neutralize_page_text``) so a line in it that
    merely looks like a marker can never be parsed back as a real one.
    """
    neutralized = ((n, neutralize_page_text(text)) for n, text in pages)
    return "\n\n".join(f"<<<page:{n}>>>\n{text}" for n, text in neutralized)


def strip_page_markers(text: str) -> Tuple[str, List[Tuple[int, int]]]:
    """Remove page markers, returning ``(clean_text, [(offset, page), ...])``.

    ``offset`` is the position in the OUTPUT (marker-stripped) string where
    that page's text begins. Text that does not START with a marker is
    returned unchanged with an empty list — a marker-like line appearing
    later in otherwise-unmarked text is just content, not a real marker
    sequence, and must not be touched.
    """
    if not _PAGE_MARKER_RE.match(text):
        return text, []

    pieces: List[str] = []
    starts: List[Tuple[int, int]] = []
    pos = 0
    out_len = 0
    for m in _PAGE_MARKER_RE.finditer(text):
        pieces.append(text[pos:m.start()])
        out_len += m.start() - pos
        end = m.end()
        if end < len(text) and text[end] == "\n":
            end += 1
        starts.append((out_len, int(m.group(1))))
        pos = end
    pieces.append(text[pos:])
    return "".join(pieces), starts


def _resolve_strategy_options(rag, option: str) -> Tuple[int, dict]:
    """Resolve ``(chunk_token_size, kwargs)`` for one chunking strategy letter.

    Mirrors LightRAG's own explicit-selector dispatch (``pipeline.py``'s
    ``process_single_document``) so this hook uses the library's exact
    per-strategy option resolution instead of reinventing it.
    """
    from lightrag.parser.routing import chunk_strategy_key, resolve_chunk_options  # noqa: WPS433

    strategy_key = chunk_strategy_key(option)
    chunk_opts = resolve_chunk_options(rag.addon_params, process_options=option)
    resolved = int(chunk_opts.get("chunk_token_size") or rag.chunk_token_size)
    opts = dict(chunk_opts.get(strategy_key) or {})
    size = int(opts.pop("chunk_token_size", resolved))
    if option == "R" and "separators" in opts:
        from lightrag.chunker.recursive_character import normalize_r_separators  # noqa: WPS433

        seps = normalize_r_separators(opts["separators"])
        if seps:
            opts["separators"] = seps
        else:
            opts.pop("separators")
    return size, opts


def _assign_start_pages(chunks: list, clean: str, starts: List[Tuple[int, int]]) -> None:
    """Set ``chunk["chunk_id"] = f"p{page}-chunk-{order:03d}"`` on every chunk.

    ``starts`` is ``[(offset_in_clean_text, page_number), ...]`` in order (see
    strip_page_markers). A chunk's page comes from its own ``_source_span``
    when the chunker emitted one; otherwise from a ``clean.find()`` fallback
    anchored at the previous chunk's start, so overlapping/out-of-order
    chunks never walk the page backward. A chunk whose start can't be
    determined either way carries forward the previous chunk's page.
    """
    offsets = [o for o, _ in starts]
    page = starts[0][1]
    cursor = 0
    for order, chunk in enumerate(chunks):
        start = (chunk.get("_source_span") or {}).get("start")
        if not isinstance(start, int):
            # Theoretical O(k * n) ceiling if many consecutive chunks lack
            # _source_span (k = chunk count, n = len(clean)). Currently
            # dormant: F always emits spans here, and R/V/P-via-R all emit
            # spans on lightrag-hku 1.5.6 and 1.5.8 — flagged so this isn't
            # silently reintroduced as a real hot path on a future bump.
            found = clean.find(chunk.get("content") or "", cursor)
            if found >= 0:
                start = found
        if isinstance(start, int):
            page = starts[bisect_right(offsets, start) - 1][1]
            cursor = start
        chunk["chunk_id"] = f"p{page}-chunk-{order:03d}"


async def _achunk_page_aware(rag, option: str, tokenizer, content: str) -> list:
    """LightRAG ``chunking_func`` hook: chunk the whole file with *option*, page-aware.

    Page-marked text gets ``p{page}-chunk-{order}`` chunk ids; unmarked text is
    returned exactly as the chunker produced it. F/R/P are sync and run in
    ``asyncio.to_thread`` (not the library's single-worker chunking executor,
    which would serialise chunking app-wide); V needs ``rag.embedding_func`` on
    the loop, so only marker handling is offloaded.

    Divergences from LightRAG's own selector dispatch: (1) V skips
    ``apply_trusted_sentence_split_regex`` (addon_params is read live, so the
    GHSA-32jh-39m7-8x84 snapshot issue does not apply); (2) P has no
    blocks_path/doc_id and falls back to recursive-character (P is disabled in
    the UI); (3) options are resolved at chunking time, not enqueue time.
    """
    size, opts = _resolve_strategy_options(rag, option)

    if option == "V":
        from lightrag.chunker import chunking_by_semantic_vector  # noqa: WPS433

        clean, starts = await asyncio.to_thread(strip_page_markers, content)
        chunks = await chunking_by_semantic_vector(
            tokenizer, clean, size, embedding_func=rag.embedding_func, **opts
        )
        if starts:
            await asyncio.to_thread(_assign_start_pages, chunks, clean, starts)
    else:
        def _sync_chunk():
            from lightrag.chunker import (  # noqa: WPS433
                chunking_by_fixed_token,
                chunking_by_paragraph_semantic,
                chunking_by_recursive_character,
            )

            clean, starts = strip_page_markers(content)
            if option == "F":
                opts["_emit_source_span"] = True
            # P falls back to recursive-character here (see divergence 2 above).
            chunker = {
                "F": chunking_by_fixed_token,
                "R": chunking_by_recursive_character,
            }.get(option, chunking_by_paragraph_semantic)
            result = chunker(tokenizer, clean, size, **opts)
            if starts:
                _assign_start_pages(result, clean, starts)
            return result, starts

        chunks, starts = await asyncio.to_thread(_sync_chunk)

    logger.info(
        "[%s] Page-aware chunking %s: %d chunk(s), %d page marker(s)",
        getattr(rag, "workspace", None), option, len(chunks), len(starts),
    )
    return chunks


# Matches a chunk id LightRAG derives from an id _lightrag_doc_id returned
# (f"{doc_id}-chunk-{n}"): resource id and page, straight out of the id
# instead of re-parsing the human-readable file_path label. Covers both the
# old per-page PDF shape ("res7-p12-chunk-037", page in group 2) and the new
# per-file shape ("res7-chunk-000", with an optional "-p{P}" for PDF chunks —
# page absent for DOCX/TXT/MD). The chunk index must still be digits ("-chunk-
# abc" does not match); no end anchor after it so it also matches a "-sNN"
# hard-split suffix on the chunk id.
CHUNK_ID_RESOURCE_PAGE_RE = re.compile(r"^res(\d+)(?:-p(\d+))?-chunk-\d+")


def _lightrag_doc_id(doc: Document) -> str:
    """Stable LightRAG document id, so chunk ids parse back to (resource, page).

    - ``doc.id`` shaped ``res{N}``: set only by the whole-file Resource
      extraction (``SiloService.extract_documents_from_file``, split=False);
      returned as-is. The shape check keeps an untrusted id from passing through.
    - ``resource_id`` + ``page`` in metadata: legacy ``res{id}-p{page}``.
    - Otherwise (e.g. crawled Domain pages): LightRAG's content hash.

    Content-hash dedup is independent of this id, so resume/dedup are unchanged.
    """
    if doc.id and re.fullmatch(r"res\d+", doc.id):
        return doc.id

    metadata = doc.metadata or {}
    resource_id = metadata.get("resource_id")
    page = metadata.get("page")
    if resource_id is not None and page is not None:
        return f"res{resource_id}-p{page}"
    from lightrag.utils import compute_mdhash_id  # noqa: WPS433

    return compute_mdhash_id(doc.page_content, prefix="doc-")


# Matches the PARENT doc id (no "-chunk-N" suffix) — see _lightrag_doc_id and
# CHUNK_ID_RESOURCE_PAGE_RE just above, which matches the CHUNK id instead.
# Covers both the old per-page doc id ("res7-p12") and the new per-file one
# ("res7").
_FULL_DOC_ID_RESOURCE_RE = re.compile(r"^res(\d+)(?:-p\d+)?$")

# Trailing "(p. N)" already baked into an old-shape file_path label — used by
# _page_label to avoid double-appending the page when rebuilding the label.
_PAGE_SUFFIX_RE = re.compile(r"\s\(p\. \d+(?:-\d+)?\)$")


def _page_label(file_path: str, page: Optional[int], page_end: Optional[int] = None) -> str:
    """Human-readable source label with the page appended, idempotently.

    Returns *file_path* unchanged when there is no page to add, when it
    already ends in a "(p. N)" suffix (old-shape labels bake the page in
    already — appending again would double it up), or when there is no real
    file name to attach a page to (empty, or LightRAG's "unknown_source"
    sentinel — see _source_label_from_metadata) so the frontend's "Unknown
    source" fallback (an exact/empty match) still fires instead of showing a
    bare "(p. N)" or "unknown_source (p. N)".
    """
    if page is None or not file_path or file_path == "unknown_source" or _PAGE_SUFFIX_RE.search(file_path):
        return file_path
    if page_end and page_end != page:
        return f"{file_path} (p. {page}-{page_end})"
    return f"{file_path} (p. {page})"


# --- Page marks inside the chunk text the LLM reads (LIGHTRAG_PAGE_MARKS) ----
# A chunk's id carries the page where it STARTS; a chunk that crosses a page
# boundary is then cited with the wrong page. The full marked text is kept in
# lightrag_doc_full, so at query time we find each cited chunk inside it, add
# "[p.N]" at every page boundary inside the chunk, and swap that text into
# LightRAG's context string (one JSON object per line, see
# lightrag.utils.render_chunks_context_text).
def page_marks_enabled() -> bool:
    return os.getenv("LIGHTRAG_PAGE_MARKS", "true").strip().lower() not in ("0", "false", "no", "off")


def mark_chunk_pages(clean: str, starts: List[Tuple[int, int]], content: str) -> Optional[Tuple[int, int, str]]:
    """``(first_page, last_page, marked_content)`` for *content* inside *clean*.

    ``clean``/``starts`` come from ``strip_page_markers``. ``None`` when the
    chunk text is not found. ``marked_content`` is *content* itself when no page
    boundary falls inside it.
    """
    start = clean.find(content) if content else -1
    if start < 0:
        return None
    end = start + len(content)
    offsets = [o for o, _ in starts]
    first = starts[bisect_right(offsets, start) - 1][1]
    inside = [(o, p) for o, p in starts if start < o < end]
    marked = content
    for offset, page in reversed(inside):
        cut = offset - start
        marked = f"{marked[:cut]}\n[p.{page}]\n{marked[cut:]}"
    return first, (inside[-1][1] if inside else first), marked


def _load_marked_doc(workspace: str, doc_id: str) -> Optional[Tuple[str, List[Tuple[int, int]]]]:
    from db.database import SessionLocal  # noqa: WPS433
    from sqlalchemy import text  # noqa: WPS433

    db = SessionLocal()
    try:
        row = db.execute(
            text("SELECT content FROM lightrag_doc_full WHERE workspace = :ws AND id = :id"),
            {"ws": workspace, "id": doc_id},
        ).first()
    finally:
        db.close()
    if not row or not row[0]:
        return None
    clean, starts = strip_page_markers(row[0])
    return (clean, starts) if starts else None


def annotate_page_marks(response: Any, workspace: str) -> None:
    """Mutate an ``aquery_llm`` response: ``[p.N]`` marks in the context, ``page_end`` on chunks.

    Best effort: any failure leaves the response untouched.
    """
    try:
        if not isinstance(response, dict):
            return
        llm = response.get("llm_response")
        chunks = (response.get("data") or {}).get("chunks") if isinstance(response.get("data"), dict) else None
        if not isinstance(llm, dict) or not chunks or not llm.get("content"):
            return
        context, docs = llm["content"], {}
        for chunk in chunks:
            match = CHUNK_ID_RESOURCE_PAGE_RE.match(chunk.get("chunk_id") or chunk.get("id") or "")
            content = chunk.get("content") or ""
            if not (match and match.group(2) and content):
                continue
            doc_id = f"res{match.group(1)}"
            if doc_id not in docs:
                docs[doc_id] = _load_marked_doc(workspace, doc_id)
            if not docs[doc_id]:
                continue
            result = mark_chunk_pages(*docs[doc_id], content)
            if not result:
                continue
            first, last, marked = result
            if last == first:
                continue
            old = json.dumps(content, ensure_ascii=False)[1:-1]
            if old in context:
                context = context.replace(old, json.dumps(marked, ensure_ascii=False)[1:-1], 1)
                chunk["page_end"] = last
        llm["content"] = context
        logger.info("[LightRAG] page marks: %d of %d chunk(s) crossed a page", sum(1 for c in chunks if c.get("page_end")), len(chunks))
    except Exception:  # noqa: BLE001 — never break retrieval for a label
        logger.warning("[LightRAG] page marks skipped", exc_info=True)


def _needle_regex(texts) -> Optional["re.Pattern"]:
    """Regex matching any of *texts* the way the literal coverage search does:
    separators (spaces, hyphens, line breaks) match any run of them, and the
    match starts at a word start."""
    parts = []
    for text in texts:
        tokens = [t for t in re.split(r"[\s\-]+", text or "") if t]
        if tokens:
            parts.append("[\\s-]+".join(re.escape(t) for t in tokens))
    return re.compile(r"(?<!\w)(?:" + "|".join(parts) + ")", re.IGNORECASE) if parts else None


def refine_snippet_pages(grouped: Dict[Any, list], workspace: str, needles, excerpts=None) -> Dict[Any, list]:
    """Coverage snippets carry the page where their chunk STARTS; return them with
    the page where the searched text (or, for semantic hits, the shown window)
    actually is. (label, content, page, chunk_id) tuples in, same shape out.
    Best effort: a snippet whose text is not found keeps its page."""
    needles = [needles] if isinstance(needles, str) else list(needles or [])
    needle_re = _needle_regex(needles)
    excerpts, docs, out = excerpts or {}, {}, {}
    for resource_id, snippets in grouped.items():
        refined = []
        for snippet in snippets:
            # snippets may come without a chunk id (3 fields): pad before unpacking
            label, content, page, chunk_id = (list(snippet) + [None] * 4)[:4]
            try:
                if page is not None and chunk_id and content:
                    if resource_id not in docs:
                        docs[resource_id] = _load_marked_doc(workspace, f"res{resource_id}")
                    window = (excerpts.get(chunk_id) or excerpts.get(label) or "").strip("\u2026 ")[:60]
                    doc = docs[resource_id]
                    for pattern in (needle_re, _needle_regex([window])):
                        match = pattern.search(content) if pattern else None
                        base = doc[0].find(content) if doc else -1
                        if match and base >= 0:
                            offsets = [o for o, _ in doc[1]]
                            new_page = doc[1][bisect_right(offsets, base + match.start()) - 1][1]
                            if new_page != page:
                                label = _page_label(_PAGE_SUFFIX_RE.sub("", label), new_page)
                                page = new_page
                            break
            except Exception:  # noqa: BLE001 - a label must never break coverage
                logger.warning("[LightRAG] coverage page refine skipped", exc_info=True)
            refined.append((label, content, page, chunk_id) + tuple(snippet[4:]))
        out[resource_id] = refined
    return out


def _group_chunk_rows(
    rows: list[tuple[str, str, str, str]], per_doc_cap: int = 3,
) -> dict[str, list[tuple[str, str, Optional[int], str]]]:
    """Group (full_doc_id, file_path, content, chunk_id) rows by resource id.

    Handles both the old per-page doc id shape (full_doc_id "res7-p12", page
    baked into full_doc_id) and the new per-file shape (full_doc_id "res7",
    page — if any — read from the chunk id instead, via
    CHUNK_ID_RESOURCE_PAGE_RE). Rows whose full_doc_id doesn't match either
    shape (non-PDF sources, e.g. crawled Domain pages — see
    _lightrag_doc_id's content-hash fallback) are skipped: there is no
    resource_id to group them under.

    per_doc_cap: at most this many snippets per document — the FIRST match
    per document already answers "does it appear here", which is the whole
    point; the rest is round-tripped for content, not to be exhaustive here.

    file_path travels alongside each snippet (not just the content) because
    Task 3's citation block needs the real "file.pdf p.N" label, not a
    synthetic one — rebuilt (idempotently) via _page_label so a new-shape row
    with a bare file name still gets its page appended. page travels too —
    the frontend's "Open PDF at page N" button needs it (see agentTools.py's
    chunk dicts), and is None when the chunk carries no page (new DOCX/TXT/MD
    shape).

    chunk_id is LightRAG's own id for the chunk ("res319-p71-chunk-000"), the
    string the graph's source_id fields use: the playground marks a cited chunk
    and the entities extracted from it by matching it. It is read from the row,
    never rebuilt from the page — a page can hold more than one chunk.
    """
    grouped: dict[str, list[tuple[str, str, Optional[int], str]]] = {}
    for full_doc_id, file_path, content, chunk_id in rows:
        match = _FULL_DOC_ID_RESOURCE_RE.match(full_doc_id)
        if not match:
            continue
        resource_id = match.group(1)
        chunk_match = CHUNK_ID_RESOURCE_PAGE_RE.match(chunk_id)
        page = int(chunk_match.group(2)) if chunk_match and chunk_match.group(2) else None
        snippets = grouped.setdefault(resource_id, [])
        if len(snippets) < per_doc_cap:
            snippets.append((_page_label(file_path, page), content.strip(), page, chunk_id))
    return grouped


def documents_to_lightrag_payload(documents) -> Tuple[List[str], List[str], List[str]]:
    """Split Documents into the ``(texts, file_paths, ids)`` triple LightRAG takes.

    Shared by the plain enqueue path and the feeder, which needs the payload
    without touching LightRAG (it builds it in a worker thread, then enqueues on
    the pipeline's own loop). Empty-content documents are skipped, keeping the
    three lists aligned.
    """
    texts: List[str] = []
    file_paths: List[str] = []
    ids: List[str] = []
    for doc in documents:
        if not doc.page_content:
            continue
        texts.append(doc.page_content)
        file_paths.append(_source_label_from_metadata(doc.metadata or {}))
        ids.append(_lightrag_doc_id(doc))
    return texts, file_paths, ids


def _silo_id_from_collection(collection_name: str) -> Optional[int]:
    """Extract the silo id from a LightRAG workspace name (``silo_{id}``).

    Returns None for any other collection shape — variant bookkeeping is
    silo-scoped, so an unmatched collection simply skips persistence.
    """
    if not collection_name or not collection_name.startswith("silo_"):
        return None
    try:
        return int(collection_name[len("silo_"):])
    except ValueError:
        return None


# Display-map cache: per-silo canonical→variant map, refreshed when an
# indexing run persists (invalidate) or when the TTL lapses. The map lives on
# the hot RAG query path (every retrieval/graph render), so lookups must not
# pay a pool checkout each turn.
_VARIANT_NAME_TTL_SECONDS = 60.0
_VARIANT_NAME_CACHE_MAX_SILOS = 256
_VARIANT_NAME_CACHE: Dict[int, tuple] = {}
_VARIANT_NAME_CACHE_LOCK = threading.Lock()


def invalidate_variant_name_cache(silo_id: int) -> None:
    """Drop the cached display map for *silo_id* — called after a persist."""
    with _VARIANT_NAME_CACHE_LOCK:
        _VARIANT_NAME_CACHE.pop(silo_id, None)


def _persist_variant_counts(collection_name: str, collector) -> None:
    """Persist a drained variant collector for one silo. Best-effort.

    A persistence failure must never fail the indexing run: the variant map
    is presentation bookkeeping (display-name selection), so errors are
    logged and dropped — the next run re-accumulates what it sees. The
    session construction is inside the guard too: this runs from the ``finally``
    of an indexing run, and an escape here would mask the real error (or
    fail a completed run).
    """
    silo_id = _silo_id_from_collection(collection_name)
    if not silo_id or not collector.has_data():
        return
    counts = collector.drain()
    if not counts:
        return
    db = None
    try:
        from db.database import SessionLocal  # noqa: WPS433
        from repositories.entity_name_variant_repository import (
            EntityNameVariantRepository,
        )
        db = SessionLocal()
        EntityNameVariantRepository.record_mentions(silo_id, counts, db)
        # The silo's display map just changed — drop its cached copy.
        invalidate_variant_name_cache(silo_id)
    except Exception as exc:  # noqa: WPS433 - deliberate: indexing must not fail here
        logger.warning(
            "Failed to persist entity-name variants for silo %d: %s",
            silo_id, exc,
        )
    finally:
        if db is not None:
            db.close()


def _best_variant_names(collection_name: str, names) -> Dict[str, str]:
    """Display-name map (canonical → most-mentioned variant) for a graph render.

    Cached per silo with a short TTL: the map only changes when an indexing
    run persists, yet this lookup runs on every retrieval and graph render —
    the hot RAG path — so uncached it would cost a pool checkout + query per
    turn (and 3-4 near-identical queries per agent turn with
    rag_max_retrieval_calls). Best-effort like the persistence path: an
    error or empty map degrades gracefully to LightRAG's canonical names.
    """
    import time as _time  # noqa: WPS433 - local keeps module import surface stable

    silo_id = _silo_id_from_collection(collection_name)
    unique_names = {name for name in names if name}
    if not silo_id or not unique_names:
        return {}

    now = _time.monotonic()
    with _VARIANT_NAME_CACHE_LOCK:
        entry = _VARIANT_NAME_CACHE.get(silo_id)
        if entry and now < entry[0]:
            cached = entry[1]
        else:
            cached = None
    if cached is not None:
        return {k: v for k, v in cached.items() if k in unique_names}

    db = None
    try:
        from db.database import SessionLocal  # noqa: WPS433
        from repositories.entity_name_variant_repository import (
            EntityNameVariantRepository,
        )
        db = SessionLocal()
        silo_map = EntityNameVariantRepository.best_variant_map(
            silo_id, sorted(unique_names), db
        )
    except Exception as exc:  # noqa: WPS433 - deliberate: rendering must not fail here
        logger.warning(
            "Failed to resolve entity display names for silo %d: %s",
            silo_id, exc,
        )
        silo_map = {}
    finally:
        if db is not None:
            db.close()

    # Cache the silo-wide result (not just the requested names) so the next
    # turn with different entities still hits it; entries expire without a
    # persist-invalidation so a drift can never outlive _VARIANT_NAME_TTL.
    with _VARIANT_NAME_CACHE_LOCK:
        if len(_VARIANT_NAME_CACHE) >= _VARIANT_NAME_CACHE_MAX_SILOS:
            # Evict expired entries first, then the soonest-to-expire ones,
            # so an idle burst of silos cannot push out the active working set.
            now2 = _time.monotonic()
            expired = [k for k, (exp, _) in _VARIANT_NAME_CACHE.items() if exp <= now2]
            for k in expired:
                _VARIANT_NAME_CACHE.pop(k, None)
            while len(_VARIANT_NAME_CACHE) >= _VARIANT_NAME_CACHE_MAX_SILOS:
                oldest = min(_VARIANT_NAME_CACHE, key=lambda k: _VARIANT_NAME_CACHE[k][0])
                _VARIANT_NAME_CACHE.pop(oldest, None)
        _VARIANT_NAME_CACHE[silo_id] = (
            now + _VARIANT_NAME_TTL_SECONDS,
            silo_map,
        )
    return {k: v for k, v in silo_map.items() if k in unique_names}


def _query_raw_data(response) -> Dict:
    """Extract the graph payload (``data.*`` holder) from a LightRAG query result.

    ``aquery_llm`` returns a dict carrying everything; the legacy
    ``QueryResult`` object exposes it under ``raw_data``.
    """
    if isinstance(response, dict):
        return response
    return getattr(response, "raw_data", None) or {}


def _graph_entity_name(entity) -> str:
    """Entity name from a LightRAG payload entry (single fallback chain).

    Shared by ``_collect_graph_names`` and ``_normalize_lightrag_graph`` so a
    lightrag-hku upgrade that renames a response key cannot make one copy stop
    producing names while the other keeps working.
    """
    if not isinstance(entity, dict):
        return ""
    return entity.get("entity_name") or entity.get("name") or ""


def _graph_relation_endpoints(relation) -> tuple:
    """(source, target) from a LightRAG payload relationship (single fallback chain)."""
    if not isinstance(relation, dict):
        return "", ""
    src = relation.get("src_id") or relation.get("entity1") or relation.get("source") or ""
    tgt = relation.get("tgt_id") or relation.get("entity2") or relation.get("target") or ""
    return src, tgt


def _collect_graph_names(response) -> set:
    """Canonical entity names referenced by a LightRAG query result.

    Entities plus BOTH relationship endpoints — LightRAG truncates them by
    independent token budgets, so endpoints can appear without their node.
    Used to scope the display-name lookup (canonical → most-mentioned variant).
    """
    names = set()
    payload = _query_raw_data(response)
    data = payload.get("data", {}) if isinstance(payload, dict) else {}
    if not isinstance(data, dict):
        return names
    for e in data.get("entities", []) or []:
        name = _graph_entity_name(e)
        if name:
            names.add(name)
    for r in data.get("relationships", []) or []:
        src, tgt = _graph_relation_endpoints(r)
        names.update(n for n in (src, tgt) if n)
    return names


async def _abest_variant_names(collection_name: str, names) -> Dict[str, str]:
    """Async twin of ``_best_variant_names`` — keeps the event loop unblocked."""
    return await asyncio.to_thread(_best_variant_names, collection_name, list(names))


async def _ainsert(rag, texts, file_paths=None, ids=None):
    """Enqueue and process through LightRAG's legacy ``chunking_func`` hook.

    No ``process_options`` selector on purpose: the legacy hook is the only
    extension point that can both set page-aware chunk ids and run the silo's
    F/R/V/P strategy over the whole file (see ``_achunk_page_aware``; LightRAG
    logs it as ``Chunking F(legacy)`` whatever strategy ran).

    Trade-off: chunk options are no longer snapshotted at enqueue time, so a
    document enqueued before a chunking-config change and processed after it
    uses the new config.
    """
    await rag.apipeline_enqueue_documents(texts, ids=ids, file_paths=file_paths)
    await rag.apipeline_process_enqueue_documents()


async def _ainsert_with_progress(rag, texts, progress_callback=None, file_paths=None, ids=None):
    """Run the insert with optional sub-document progress reporting.

    Polls the workspace's doc_status counts every 0.5s while the insert runs.

    ``file_paths`` (one per text) is forwarded to LightRAG for citation so the
    retrieved chunks carry a human-readable source instead of "unknown_source".

    ``progress_callback`` is called as ``(done, total)`` where both are counted
    in LightRAG documents — the same unit, so the caller can render a
    percentage without mixing it with its own estimates.

    ``done`` counts documents that actually **finished**.  The obvious counter,
    ``pipeline_status["cur_batch"]``, is incremented when a document *enters*
    the ``max_parallel_insert`` semaphore (``lightrag/pipeline.py:2155-2178``),
    so the first 3 pages complete "instantly" and the bar stays exactly
    ``max_parallel_insert`` ahead of reality — which also biased the ETA, since
    it is extrapolated from the first samples.  doc_status is the only source
    of true completions: pipeline_status has no such counter.
    """
    if progress_callback is None:
        await _ainsert(rag, texts, file_paths=file_paths, ids=ids)
        return

    total = len(texts)

    async def _finished_docs():
        """Documents of this workspace in a terminal state, as one GROUP BY."""
        counts = await rag.doc_status.get_status_counts()
        return counts.get("processed", 0) + counts.get("failed", 0)

    # Earlier resources indexed into the same silo are already 'processed', so
    # only the delta belongs to this run.  Read before the insert starts: a
    # cache hit can finish a document inside the first poll interval.
    # doc_status is always PostgreSQL in this project (see storage_config.py).
    try:
        baseline = await _finished_docs()
    except Exception:
        baseline = 0

    async def _real_total() -> int:
        """How many documents this run will actually process.

        On a resumed file most pages are already ``PROCESSED`` and LightRAG skips
        them, so ``len(texts)`` overstates the work left and the bar would sit at
        3/10 and snap to 100%. LightRAG publishes the real figure as
        ``pipeline_status["docs"] = len(to_process_docs)`` (``pipeline.py:1085``).

        Guarded because that value is per-workspace state: during the first ticks
        the enqueue may not have run yet and it still holds the previous run's
        number. Outside ``1..len(texts)`` it is ignored.
        """
        try:
            from lightrag.kg.shared_storage import get_namespace_data

            status = await get_namespace_data(
                "pipeline_status", workspace=getattr(rag, "workspace", None)
            )
            docs = int(status.get("docs") or 0)
        except Exception:
            return total
        return docs if 0 < docs <= total else total

    # Last known real total, so the final 100% call uses the same denominator
    # the bar has been showing instead of jumping back to len(texts).
    run_total = [total]

    async def _poll():
        while True:
            await asyncio.sleep(0.5)
            try:
                done = await _finished_docs() - baseline
                run_total[0] = await _real_total()
                # Offload the (synchronous, DB-writing) callback to a worker
                # thread — same reason as should_cancel below: a slow/
                # contended write must not stall this poll's event loop.
                await asyncio.to_thread(
                    progress_callback, max(0, min(run_total[0] - 1, done)), run_total[0]
                )
            except Exception:
                pass  # polling is best-effort

    poll_task = asyncio.create_task(_poll())
    try:
        await _ainsert(rag, texts, file_paths=file_paths, ids=ids)
    finally:
        poll_task.cancel()
        await asyncio.gather(poll_task, return_exceptions=True)

    await asyncio.to_thread(progress_callback, run_total[0], run_total[0])


async def _aenqueue(rag, texts, file_paths=None, ids=None):
    """Enqueue documents WITHOUT processing them yet (no LLM calls).

    Split out of :func:`_ainsert` so a caller can enqueue several resources'
    pages before running a single :func:`_aprocess_enqueued_with_progress`
    over all of them — that single call is what lets LightRAG's
    ``MAX_PARALLEL_INSERT``/``MAX_ASYNC_LLM`` concurrency slots be shared
    across resources instead of each resource being capped by its own page
    count because it ran a whole enqueue+process cycle alone.
    """
    await rag.apipeline_enqueue_documents(texts, ids=ids, file_paths=file_paths)


async def _arequest_lightrag_cancellation(rag) -> None:
    """Set LightRAG's own cancellation flag for this workspace's pipeline.

    This is the mechanism LightRAG's REST server exposes as its cancel endpoint
    (``api/routers/document_routes.py``): the pipeline checks
    ``pipeline_status["cancellation_requested"]`` at each stage, stops taking
    new documents, cancels in-flight ones and marks them FAILED with "user
    cancelled" — documents already PROCESSED stay indexed.

    ``pipeline_status`` is per-process shared state, so this only works when
    called from the process that is running the pipeline. That is why the
    cross-worker half of the cancel is a row state in Postgres (see
    ``ResourceService.request_ingestion_cancel``) and only its actuation
    happens here, inside the owning worker's indexing thread.
    """
    from lightrag.kg.shared_storage import (  # noqa: WPS433
        get_namespace_data, get_namespace_lock,
    )

    workspace = getattr(rag, "workspace", None)
    pipeline_status = await get_namespace_data("pipeline_status", workspace=workspace)
    pipeline_status_lock = get_namespace_lock("pipeline_status", workspace=workspace)
    async with pipeline_status_lock:
        if not pipeline_status.get("busy", False):
            return
        if pipeline_status.get("cancellation_requested"):
            return  # already asked; do not spam the status history
        pipeline_status["cancellation_requested"] = True
        pipeline_status["latest_message"] = "Pipeline cancellation requested by user"
        history = pipeline_status.get("history_messages")
        if history is not None:
            history.append("Pipeline cancellation requested by user")
    logger.info("[%s] Requested LightRAG pipeline cancellation", workspace)


def _build_rerank_func():
    """LightRAG's ``rerank_model_func`` hook, or None when no endpoint is set.

    Wired at this layer on purpose. LightRAG reranks inside its own
    ``process_chunks_unified`` (``lightrag/utils.py``) **before** the
    ``chunk_top_k`` cut, so the reranker decides WHICH chunks survive that cut
    instead of leaving it to raw vector/graph order. Wrapping our retriever
    from the outside cannot do this: by then LightRAG has already chosen and
    concatenated the chunks into the single context Document that
    ``_wrap_query_response`` returns — there is nothing left to reorder.

    Delegates to the library's own ``generic_rerank_api``, so any
    Cohere/Jina-shaped endpoint works with no request/response parsing of ours.
    """
    import config  # noqa: WPS433

    if not config.LIGHTRAG_RERANK_URL:
        return None

    from lightrag.rerank import generic_rerank_api  # noqa: WPS433

    async def _rerank(query, documents, top_n=None, **_kwargs):
        # Timed so rerank latency can be grepped out of the logs ("[rerank]")
        # and aggregated per run; finally so a failing/slow endpoint is logged too.
        started = time.perf_counter()
        try:
            return await generic_rerank_api(
                query=query,
                documents=documents,
                model=config.LIGHTRAG_RERANK_MODEL,
                base_url=config.LIGHTRAG_RERANK_URL,
                api_key=config.LIGHTRAG_RERANK_API_KEY,
                top_n=top_n,
            )
        finally:
            logger.info(
                "[rerank] elapsed_ms=%d n_docs=%d top_n=%s",
                (time.perf_counter() - started) * 1000, len(documents), top_n,
            )

    return _rerank


async def _arequest_failed_retry(rag) -> None:
    """Publish a sticky manual-retry request so FAILED documents are retried.

    Without this, a page that ended FAILED — a cancelled run, an LLM timeout —
    is never re-processed, no matter how many times its resource is re-indexed:
    re-enqueuing the same id is rejected by LightRAG's dedup ("File name
    already exists. Original doc_id: …, Status: failed") and the pipeline only
    takes PENDING work. LightRAG is explicit about it
    (``api/routers/document_routes.py``, ``/documents/reprocess_failed``):

        "FAILED documents re-enter the pipeline ONLY through such an explicit
        request — each request grants at most ONE retry attempt per FAILED
        document; a document that fails again stays FAILED until the next
        explicit request."

    This is the same publish that endpoint performs, minus its background-task
    plumbing: the caller drives the pipeline itself right after. Because one
    request buys exactly one retry per document, it belongs on an explicit
    resume, not on every indexing run — otherwise a permanently broken page
    would burn extraction tokens on every pass.

    A refusal (fenced workspace, destructive job in flight) is logged and
    swallowed: the run still proceeds with the PENDING work.
    """
    from uuid import uuid4  # noqa: WPS433
    from lightrag.kg.shared_storage import (  # noqa: WPS433
        commit_manual_retry_request,
        get_namespace_data,
        get_namespace_lock,
        get_pipeline_ingress,
    )

    workspace = getattr(rag, "workspace", None)
    try:
        pipeline_status = await get_namespace_data("pipeline_status", workspace=workspace)
        pipeline_status_lock = get_namespace_lock("pipeline_status", workspace=workspace)
        # Must be resolved before the status lock is taken — never lazily inside it.
        ingress = await get_pipeline_ingress(workspace)
        refusal = await commit_manual_retry_request(
            pipeline_status, pipeline_status_lock, ingress, uuid4().hex, {},
        )
    except Exception as exc:  # noqa: BLE001 — a failed retry request must not abort the run
        logger.warning("[%s] Could not request FAILED-document retry: %s", workspace, exc)
        return

    if refusal:
        logger.warning("[%s] FAILED-document retry refused: %s", workspace, refusal)
    else:
        logger.info("[%s] Requested retry of FAILED documents", workspace)


def _doc_chunk_progress(workspace: str, doc_ids: List[str]) -> Dict[str, Tuple[int, int]]:
    """``{doc_id: (chunks_done, chunks_total)}`` for docs that have started chunking.

    ``chunks_total`` is the doc's own ``chunks_count`` (set once LightRAG has
    split it); ``chunks_done`` counts chunks that have run entity/relation
    extraction (``llm_cache_list`` populated). A doc with ``chunks_count == 0``
    (not yet chunked) has no row in the result — callers must treat a missing
    key as "unknown total", not zero.

    Module-level sync query (like ``_best_variant_names``), always called via
    ``asyncio.to_thread``; raises on failure — the caller (``_report``) is
    what makes it best-effort.
    """
    if not doc_ids:
        return {}

    from db.database import SessionLocal  # noqa: WPS433
    from sqlalchemy import text  # noqa: WPS433

    db = SessionLocal()
    try:
        # ponytail: runs every 0.5s over only the currently-open doc ids of a
        # batch; if a single file ever reaches tens of thousands of chunks,
        # this may need throttling — not a concern at today's realistic file
        # sizes.
        #
        # Explicit JOIN LATERAL + LEFT JOIN on (workspace, id) — the only
        # index lightrag_doc_chunks has — instead of a correlated subquery:
        # that shape leaves Postgres no path except per-id PK lookups driven
        # from each doc's own bounded chunks_list, so cost scales with
        # chunks-per-doc, never with every chunk ever ingested into the silo.
        rows = db.execute(
            text(
                "SELECT s.id, s.chunks_count, "
                "count(c.id) FILTER (WHERE jsonb_array_length(c.llm_cache_list) > 0) AS chunks_done "
                "FROM lightrag_doc_status s "
                "JOIN LATERAL jsonb_array_elements_text(s.chunks_list) AS chunk_id ON true "
                "LEFT JOIN lightrag_doc_chunks c ON c.workspace = s.workspace AND c.id = chunk_id "
                "WHERE s.workspace = :ws AND s.id = ANY(:ids) AND s.chunks_count > 0 "
                "GROUP BY s.id, s.chunks_count"
            ),
            {"ws": workspace, "ids": list(doc_ids)},
        ).fetchall()
        return {row[0]: (row[2], row[1]) for row in rows}
    finally:
        db.close()


async def _aprocess_enqueued_with_progress(
    rag, doc_ids_by_resource, progress_callback=None, should_cancel=None,
    retry_failed=False, feed=None, window=3,
):
    """Run ONE ``apipeline_process_enqueue_documents()`` for everything
    currently enqueued in this workspace, reporting progress PER RESOURCE.

    ``doc_ids_by_resource`` maps ``resource_id -> [doc_id, ...]`` for that
    resource's LightRAG doc ids — ``res{resource_id}`` (one per file; see
    ``_lightrag_doc_id``) for newly-ingested resources, though an old
    pre-migration silo may still hold ``res{resource_id}-p{page}`` docs
    indexed before this unit switch. Known up front because ids are assigned
    deterministically at enqueue time, before any processing happens.

    ``progress_callback(resource_id, done, total)`` fires whenever a
    resource's progress changes (poll, not push — same 0.5s cadence as
    ``_ainsert_with_progress``). Unlike that function, here ``done``/``total``
    are counted in CHUNKS, not documents: a resource is now one LightRAG
    document, so a doc-level 0/1 -> 1/1 jump would no longer show real
    progress. ``(None, None)`` means "finished but the real chunk count is
    unknown" (e.g. a content-dedup hit, a doc that failed before it was ever
    chunked, or the chunk-progress query itself failing) — the caller keeps
    showing its own estimate in that case. Doc-level completion (used to
    decide *when* a resource is done) is unaffected by any of this.

    ``apipeline_process_enqueue_documents()`` itself drains **everything**
    pending in the workspace, not just what was just enqueued here (see its
    own docstring) — so this also picks up, and reports progress for, any
    other resource whose docs were left pending by an earlier interrupted run.

    ``feed`` is an optional async callable returning
    ``(resource_id, texts, file_paths, ids)`` for the next resource to add, or
    ``None`` when there is nothing left. It is called from a feeder task that
    keeps ``window`` resources in flight, so the pool never drains at a batch
    boundary — see ``_feed``. ``should_cancel`` may return the stop mode as a
    string; ``'cancel'`` stops the feeder without cancelling LightRAG, so the
    documents already started finish whole.

    Returns ``{resource_id: {"processed": N, "failed": N, "total": N}}`` once
    the whole batch is drained (still doc-level — unrelated to the chunk-level
    numbers handed to ``progress_callback``).
    """
    # Mutable: the feeder adds resources to these as it enqueues them.
    doc_ids_by_resource = dict(doc_ids_by_resource)
    id_to_resource = {
        doc_id: rid for rid, ids in doc_ids_by_resource.items() for doc_id in ids
    }
    # doc_id -> file_path, only populated for docs added through _enqueue_next
    # (the only path that has file_paths available) — see _counts' dedup check.
    id_to_file_path: Dict[str, str] = {}
    totals = {rid: len(ids) for rid, ids in doc_ids_by_resource.items()}

    async def _dedup_processed_file_paths(file_paths) -> set:
        """file_path -> already indexed under another doc_id, content-hash-deduped.

        A page LightRAG rejects as "Identical content already exists under
        another filename" (e.g. a shared boilerplate/legal page reused across
        several manuals) never gets its own doc_status row — it only leaves a
        ``dup-*`` bookkeeping row under its file_path. Without this, such a
        page never counts as done and the resource sits at done < total
        forever, even though its content is genuinely indexed (just under the
        other resource's doc_id).

        LightRAG marks a page's content as present elsewhere with either
        ``Status: processed`` (the other doc existed before this batch) or
        ``Status: batch_duplicate`` (its twin was processed in this same
        batch). Both mean the content is indexed, so both count as done;
        ``Status: failed`` — the only other state a dup row records — means
        the original document failed and its content is NOT indexed, so it
        must not count.
        """
        if not file_paths:
            return set()
        workspace = getattr(rag, "workspace", None)

        def _query():
            from db.database import SessionLocal  # noqa: WPS433
            from sqlalchemy import text  # noqa: WPS433

            db = SessionLocal()
            try:
                rows = db.execute(
                    text(
                        "SELECT DISTINCT file_path FROM lightrag_doc_status "
                        "WHERE workspace = :ws AND id LIKE 'dup-%' "
                        "AND file_path = ANY(:paths) "
                        "AND (error_msg LIKE '%Status: processed%' "
                        "OR error_msg LIKE '%Status: batch_duplicate%')"
                    ),
                    {"ws": workspace, "paths": list(file_paths)},
                ).fetchall()
                return {row[0] for row in rows}
            finally:
                db.close()

        try:
            return await asyncio.to_thread(_query)
        except Exception:
            return set()  # best-effort — a resource just stays pending, not stuck wrong

    async def _counts():
        """{resource_id: {"processed": N, "failed": N}} for this batch's doc ids."""
        all_ids = list(id_to_resource)
        records = await rag.doc_status.get_docs_by_ids(all_ids) if all_ids else {}
        counts = {rid: {"processed": 0, "failed": 0} for rid in doc_ids_by_resource}
        for doc_id, record in records.items():
            rid = id_to_resource.get(doc_id)
            if rid is None:
                continue
            status = str(getattr(record.status, "value", record.status)).lower()
            if status in counts[rid]:
                counts[rid][status] += 1

        missing_ids = [doc_id for doc_id in id_to_resource if doc_id not in records]
        missing_paths = {id_to_file_path[i] for i in missing_ids if i in id_to_file_path}
        deduped = await _dedup_processed_file_paths(missing_paths)
        for doc_id in missing_ids:
            if id_to_file_path.get(doc_id) in deduped:
                counts[id_to_resource[doc_id]]["processed"] += 1
        return counts

    last_done = {rid: -1 for rid in doc_ids_by_resource}
    stop_mode: List[Optional[str]] = [None]

    workspace = getattr(rag, "workspace", None)
    # Chunk-level reporting layer, parallel to the doc-level bookkeeping
    # above (last_done/totals/_counts stay exactly doc-level — they still
    # drive completion and the feeder window). last_reported holds the
    # (done, total) last sent per resource so _report can skip no-op calls
    # and stay monotonic; finished_reported marks resources that no longer
    # need a chunk-progress query (their doc-level work is already done).
    last_reported: Dict[Any, tuple] = {}
    finished_reported: set = set()
    chunk_query_failure_logged = False

    async def _report(counts) -> None:
        """Best-effort chunk-level progress_callback fan-out for *counts*.

        ``counts`` is a doc-level {rid: {"processed", "failed"}} dict, same
        shape as ``_counts()`` returns — completion is still decided purely
        from that doc-level state. A chunk-progress query failure must never
        abort the run: it just means the bar keeps showing the Phase-1
        estimate instead of a real count.
        """
        if progress_callback is None:
            return
        open_rids = [rid for rid in counts if rid not in finished_reported]
        ids = [d for rid in open_rids for d in doc_ids_by_resource[rid]]
        try:
            chunk = await asyncio.to_thread(_doc_chunk_progress, workspace, ids) if ids else {}
        except Exception as exc:
            # WARNING once per run — this query depends on LightRAG-owned
            # column names (chunks_list/llm_cache_list/chunks_count); a
            # schema change there would otherwise degrade the bar to the
            # Phase-1 estimate silently, forever, at DEBUG level. Only the
            # first failure needs to be loud; the rest would just spam this
            # every 0.5s for the remainder of the run.
            nonlocal chunk_query_failure_logged
            level = logger.debug if chunk_query_failure_logged else logger.warning
            chunk_query_failure_logged = True
            level("[%s] Chunk-progress query failed (best-effort): %s", workspace, exc)
            chunk = {}

        for rid in open_rids:
            c = counts[rid]
            finished = c["processed"] + c["failed"] >= totals[rid]
            parts = [chunk.get(d) for d in doc_ids_by_resource[rid]]
            total = sum(t for _, t in parts) if parts and all(parts) else None

            if finished:
                report = (total, total)
                finished_reported.add(rid)
            elif total:
                done = min(sum(d for d, _ in parts), total - 1)
                prev = last_reported.get(rid)
                if prev is not None and prev[1] == total:
                    done = max(done, prev[0])
                report = (done, total)
            else:
                continue  # total still unknown: leave the Phase-1 estimate showing

            if report != last_reported.get(rid):
                last_reported[rid] = report
                try:
                    await asyncio.to_thread(progress_callback, rid, *report)
                except Exception:
                    # One resource's write failing must not blank the final
                    # per-resource counts for every OTHER resource in the
                    # batch — _poll's own blanket except already covers this
                    # during polling, but the one-time final flush has no
                    # other safety net around it.
                    logger.warning(
                        "[%s] progress_callback failed for resource %s (chunk-level)",
                        workspace, rid, exc_info=True,
                    )

    async def _poll():
        cancel_sent = False
        while True:
            await asyncio.sleep(0.5)
            try:
                counts = await _counts()
                for rid, c in counts.items():
                    done = c["processed"] + c["failed"]
                    if last_done.get(rid, -1) != done:
                        last_done[rid] = done
                await _report(counts)
                # Stop handling rides this same poll: it is already the loop that
                # runs beside the long apipeline_process_enqueue_documents call,
                # in the right process for LightRAG's per-process flag. The DB
                # read goes to a thread so a slow query cannot stall the event
                # loop that the pipeline itself is running on.
                if should_cancel is not None and not cancel_sent:
                    mode = await asyncio.to_thread(should_cancel)
                    if mode:
                        cancel_sent = True
                        stop_mode[0] = mode if isinstance(mode, str) else 'pause'
                        # 'cancel' means "add nothing new, finish what started",
                        # so it must NOT reach LightRAG: its native cancel kills
                        # pages mid-flight and would leave half-indexed
                        # documents — the very thing cancel exists to avoid
                        # (there is no per-document delete to undo them with).
                        # The feeder stopping is the whole mechanism.
                        if stop_mode[0] != 'cancel':
                            await _arequest_lightrag_cancellation(rag)
            except Exception:
                pass  # polling is best-effort

    async def _feed_guarded():
        """``_feed`` with its failure made loud.

        The task is awaited via ``gather(..., return_exceptions=True)``, which
        swallows whatever it raises: a feeder that dies silently just stops
        topping the pipeline up, and the run finishes early looking successful
        (it did exactly that — 28 of 67 chunks, three resources never fed).
        """
        try:
            await _feed()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception(
                "[%s] Feeder failed — remaining resources will NOT be indexed by this run",
                getattr(rag, "workspace", None),
            )
            raise

    async def _feed():
        """Keep ``window`` resources in flight, topping up as they complete.

        LightRAG explicitly supports this ("Concurrent indexing is permitted —
        the running loop is notified via the ingress mailbox and picks up the
        newly-enqueued doc mid-batch (feeder)", ``apipeline_enqueue_documents``),
        so the next resource starts the moment one finishes instead of waiting
        for a batch barrier. Fixed batches would drain the concurrency pool at
        every boundary; this never lets it empty.

        It is also what makes 'cancel' meaningful: stop feeding and the pipeline
        finishes exactly the documents it already had, leaving none half-done.
        """
        while True:
            if stop_mode[0] is not None:
                logger.info("[%s] Stop requested (%s): feeding no further resources",
                            getattr(rag, "workspace", None), stop_mode[0])
                return
            in_flight = sum(1 for rid, t in totals.items() if last_done.get(rid, 0) < t)
            if in_flight >= window:
                await asyncio.sleep(0.5)
                continue
            if not await _enqueue_next():
                return  # nothing left to enqueue

    # Published before the drive, so this run's pipeline pass is the one that
    # consumes the request and retries the FAILED pages.
    if retry_failed:
        await _arequest_failed_retry(rag)

    async def _aenqueue_with_backpressure(rid, texts, file_paths, ids) -> None:
        """Enqueue one resource, waiting out LightRAG's ingress fences.

        A resume publishes a manual-retry request that freezes ingress
        (``manual_freeze_requested``) until the pipeline drains to idle — i.e.
        for the whole first pass, ~45 min on this corpus. LightRAG refuses
        enqueues with ``PipelineReservationConflictError`` for that window by
        design (plain busy does NOT block: the running pass picks up new docs
        from its mailbox), so the only correct behavior is to wait the fence
        out. A 300s cap here killed the feeder twice on 2026-11-03: the run
        "finished" after draining the primed window and left every remaining
        resource pending. The fence always clears when the draining pass
        exits, so the wait is bounded by that pass's lifetime.
        """
        from lightrag.exceptions import PipelineReservationConflictError  # noqa: WPS433

        conflicts = 0
        while True:
            try:
                await asyncio.wait_for(
                    _aenqueue(rag, texts, file_paths=file_paths, ids=ids),
                    timeout=FEED_ENQUEUE_CALL_TIMEOUT_S,
                )
                return
            except PipelineReservationConflictError:
                conflicts += 1
                if conflicts == 1 or conflicts % 120 == 0:  # first, then every ~60 s
                    logger.info(
                        "[%s] Pipeline fence holds ingress (manual retry drain); "
                        "holding resource %s (%d s so far)",
                        getattr(rag, "workspace", None), rid, conflicts // 2,
                    )
                await asyncio.sleep(0.5)
            except asyncio.TimeoutError:
                # Deliberately not retried: a hung call here has been a stale
                # pooled connection every time it's been diagnosed, and
                # retrying reuses the SAME pool — likely the same dead socket.
                # Raising loudly is what lets _feed_guarded log it and end the
                # run instead of hanging silently for however long nobody
                # notices; a fresh pool only comes from restarting the run.
                raise TimeoutError(
                    f"Enqueuing resource {rid} did not complete within "
                    f"{FEED_ENQUEUE_CALL_TIMEOUT_S}s — likely a stale pooled "
                    "connection (see FEED_ENQUEUE_CALL_TIMEOUT_S). Restarting "
                    "the run gets a fresh connection pool."
                )

    async def _enqueue_next() -> bool:
        """Pull one resource from *feed* and enqueue it. False when exhausted."""
        nxt = await feed()
        if nxt is None:
            return False
        rid, texts, file_paths, ids = nxt
        if ids:
            await _aenqueue_with_backpressure(rid, texts, file_paths, ids)
            doc_ids_by_resource[rid] = ids
            totals[rid] = len(ids)
            last_done.setdefault(rid, -1)
            for doc_id, file_path in zip(ids, file_paths):
                id_to_resource[doc_id] = rid
                id_to_file_path[doc_id] = file_path
            logger.info("[%s] Fed resource %s (%d document(s)) into the pipeline",
                        getattr(rag, "workspace", None), rid, len(ids))
        return True

    # Prime the window before the pipeline starts: with nothing enqueued,
    # apipeline_process_enqueue_documents() would find no work and return
    # immediately, ending the run before the feeder got going.
    exhausted = False
    if feed is not None:
        for _ in range(max(1, window)):
            if not await _enqueue_next():
                exhausted = True
                break

    poll_task = asyncio.create_task(_poll())
    feed_task = asyncio.create_task(_feed_guarded()) if feed is not None and not exhausted else None
    try:
        await rag.apipeline_process_enqueue_documents()
        # The pipeline can reach quiescence while the feeder still has work to
        # hand over, so keep driving until the feeder is finished — then drive
        # once more, since whatever it enqueued last may have arrived after the
        # previous pass had already gone idle.
        if feed_task is not None:
            while not feed_task.done():
                await asyncio.sleep(0.5)
                await rag.apipeline_process_enqueue_documents()
            await rag.apipeline_process_enqueue_documents()
    finally:
        for task in (feed_task, poll_task):
            if task is not None:
                task.cancel()
        await asyncio.gather(
            *(t for t in (feed_task, poll_task) if t is not None),
            return_exceptions=True,
        )

    final_counts = await _counts()
    await _report(final_counts)
    return {rid: {**c, "total": totals[rid]} for rid, c in final_counts.items()}


class _SharedPostgresLoop:
    """One persistent background thread + event loop for the WHOLE process,
    dedicated to ``lightrag.kg.postgres_impl.ClientManager``'s Postgres
    client pool.

    ``ClientManager`` keeps exactly ONE asyncpg pool for the entire process,
    shared by every silo/workspace regardless of which vector-db backend that
    silo uses (kv_storage/doc_status_storage are always Postgres — see
    ``storage_config.py``), bound forever to whichever event loop first
    created it ("the first successful initialization defines the pool... for
    the lifetime of the shared client" — its own docstring). Unlike
    ``_CollectionEventLoop`` (one per collection, torn down when its
    ``LightRAGStore`` is garbage-collected), that pool is a library-level
    singleton, not something we can make per-collection — so instead every
    caller (any silo, indexing or querying) is routed through this one
    process-wide loop, created lazily on first use and never closed for the
    life of the process. See ``_ensure_shared_postgres_loop_patch`` for how
    every Postgres-touching entry point is dispatched here.
    """

    _instance: Optional["_SharedPostgresLoop"] = None
    _instance_lock = threading.Lock()

    def __init__(self):
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        ready = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            args=(ready,),
            name="lightrag-postgres-shared-loop",
            daemon=True,
        )
        self._thread.start()
        ready.wait()

    def _run(self, ready: threading.Event) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        ready.set()
        loop.run_forever()  # deliberately never closed — see class docstring

    def run(self, coro):
        """Run *coro* on this loop from a SYNC caller (any thread); blocks for the result."""
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result()

    async def arun(self, coro):
        """Run *coro* on this loop from an ASYNC caller, without blocking the caller's own loop."""
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return await asyncio.wrap_future(future)

    @classmethod
    def instance(cls) -> "_SharedPostgresLoop":
        """Return the process-wide singleton, creating it race-free on first use."""
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance


_postgres_impl_patch_lock = threading.Lock()
_postgres_impl_patch_applied = False


def _ensure_shared_postgres_loop_patch() -> None:
    """Monkeypatch lightrag-hku so its Postgres client-pool entry points always
    run on the one process-wide :class:`_SharedPostgresLoop`.

    The asyncpg pool ``ClientManager`` builds (via ``PostgreSQLDB.initdb``)
    binds every subsequent operation to whichever event loop was running when
    it was created; reusing it from a different loop raises errors like
    "Future attached to a different loop" or asyncpg's own "connection is
    bound to a different event loop". Every actual Postgres touch — pool
    (de)registration and every query/execute — funnels through exactly three
    seams in ``lightrag.kg.postgres_impl``: ``ClientManager.get_client``,
    ``ClientManager.release_client``, and ``PostgreSQLDB._run_with_retry``
    (which ``query``/``execute``/every storage class's DB call ultimately
    call, and which also lazily (re)builds the pool via ``_ensure_pool``).
    Routing just those three through the shared loop is therefore enough to
    guarantee the pool is always created AND used from the same loop, for
    every silo, whether it's being indexed or queried, concurrently or not —
    without needing to know which higher-level LightRAG call (insert, query,
    ``initialize_storages``...) triggered them.

    Idempotent and safe to call repeatedly (e.g. once per ``LightRAGStore``
    instance) — only the first call actually patches anything, process-wide.
    """
    global _postgres_impl_patch_applied
    if _postgres_impl_patch_applied:
        return
    with _postgres_impl_patch_lock:
        if _postgres_impl_patch_applied:
            return

        from lightrag.kg.postgres_impl import ClientManager, PostgreSQLDB  # noqa: WPS433

        shared_loop = _SharedPostgresLoop.instance()

        _orig_get_client = ClientManager.get_client.__func__
        _orig_release_client = ClientManager.release_client.__func__
        _orig_run_with_retry = PostgreSQLDB._run_with_retry

        @classmethod
        async def _shared_get_client(cls, vector_storage=None):
            return await shared_loop.arun(_orig_get_client(cls, vector_storage=vector_storage))

        @classmethod
        async def _shared_release_client(cls, db):
            return await shared_loop.arun(_orig_release_client(cls, db))

        async def _shared_run_with_retry(
            self, operation, *, with_age=False, graph_name=None, timing_label=None
        ):
            return await shared_loop.arun(
                _orig_run_with_retry(
                    self,
                    operation,
                    with_age=with_age,
                    graph_name=graph_name,
                    timing_label=timing_label,
                )
            )

        ClientManager.get_client = _shared_get_client
        ClientManager.release_client = _shared_release_client
        PostgreSQLDB._run_with_retry = _shared_run_with_retry

        _postgres_impl_patch_applied = True
        logger.info(
            "Patched lightrag ClientManager/PostgreSQLDB: Postgres pool access "
            "now always routes through one shared, persistent event loop."
        )


async def ashutdown_shared_lightrag_postgres_pool() -> None:
    """Best-effort close of the shared Postgres pool at app shutdown.

    Not load-bearing for correctness — the shared loop's thread is a daemon
    thread and would vanish with the process anyway (same as every
    per-collection ``_CollectionEventLoop``, which this project also never
    tears down at shutdown). This only saves the DB server a few idle
    connections on a graceful restart; a hard kill just skips it, same as any
    other in-flight cleanup. No-op if LightRAG's Postgres pool was never
    touched (the shared loop is only created lazily, on first use).
    """
    if _SharedPostgresLoop._instance is None:
        return
    try:
        from lightrag.kg.postgres_impl import ClientManager  # noqa: WPS433

        db = ClientManager._instances.get("db")
        if db is not None:
            await ClientManager.release_client(db)  # patched to the shared loop
    except Exception:
        logger.warning("Error closing shared LightRAG Postgres pool at shutdown", exc_info=True)


def _run_async(coro):
    """Run an async coroutine from synchronous code that is NOT bound to a
    specific LightRAG collection's cached ``rag``/Neo4j-driver instance.

    Reuses the current thread's event loop when available, so that Neo4j and
    other async clients that bind futures to a specific loop stay on the same
    loop across multiple calls (avoids "Future attached to a different loop").

    If an event loop is already running (e.g. inside an async FastAPI handler),
    offloads to a fresh worker thread instead to avoid blocking. That
    "throwaway loop per call" is fine for coroutines that touch neither a
    cached ``rag``/Neo4j-driver instance nor LightRAG's Postgres storage (the
    latter is now handled separately — see ``_SharedPostgresLoop`` /
    ``_ensure_shared_postgres_loop_patch``) — but it used to ALSO be how every
    LightRAG query/insert ran, which was unsafe:
    the Neo4j driver opened by ``rag.initialize_storages()`` stays alive with
    connections bound to whichever throwaway loop happened to run it, and a
    LATER call reusing the cached ``rag`` from a *different* throwaway loop
    corrupted that driver (confirmed live: two LightRAG-touching tool calls
    in one chat turn killed the uvicorn worker with no Python traceback).

    FIXED (2026-09-10): every coroutine that touches a cached ``rag``/Neo4j-
    driver instance now runs on that collection's own dedicated, persistent
    loop+thread instead (see ``_CollectionEventLoop`` and
    ``LightRAGStore._run_on_collection_loop`` / ``_arun_on_collection_loop``).
    This function keeps its old throwaway-loop behavior for the few callers
    that never touch a per-collection ``rag`` instance.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop is None:
        # Synchronous context (e.g. a background threading.Thread).
        # Prefer the thread's own persistent loop so all coroutines within this
        # thread share one loop — keeps Neo4j connections consistent.
        try:
            thread_loop = asyncio.get_event_loop()
            if thread_loop.is_closed():
                raise RuntimeError("loop is closed")
        except RuntimeError:
            thread_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(thread_loop)

        return thread_loop.run_until_complete(coro)

    # An event loop is already running — offload to a new thread.
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(asyncio.run, coro)
        return future.result()


# LightRAG guards initialize_storages() with a MODULE-level asyncio.Lock. Every
# store has its own collection loop, so two overlapping initialisations contend
# on that lock from different loops and one fails with "bound to a different
# event loop". Serialising them here keeps the lock uncontended.
_INIT_STORAGES_LOCK = threading.Lock()


class _CollectionEventLoop:
    """Owns one persistent background thread + event loop for ONE LightRAG
    collection (``collection_name`` / silo workspace).

    LightRAG's async storages — the Neo4j driver in particular — bind
    internal futures/connections to whichever event loop is running when
    ``rag.initialize_storages()`` executes. Reusing them from a *different*
    loop later is invalid and (see ``_run_async``'s history) crashes the
    process. Every coroutine that touches this collection's cached ``rag``
    instance, for as long as it stays cached, must therefore run on THIS
    loop — never on a fresh throwaway one.

    Created lazily, once per ``collection_name``, the first time that
    collection's ``LightRAG`` instance is built (see
    ``LightRAGStore._get_or_create_collection_loop``). Two different
    collections never share one, so a hang/crash in one collection's loop
    cannot affect another collection's searches.
    """

    def __init__(self, collection_name: str):
        self.collection_name = collection_name
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        ready = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            args=(ready,),
            name=f"lightrag-loop-{collection_name}",
            daemon=True,
        )
        self._thread.start()
        ready.wait()

    def _run(self, ready: threading.Event) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        ready.set()
        try:
            loop.run_forever()
        finally:
            loop.close()

    def run(self, coro, timeout: Optional[float] = None):
        """Run *coro* on this loop from a SYNC caller (any thread); blocks for the result."""
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout=timeout)

    async def arun(self, coro):
        """Run *coro* on this loop from an ASYNC caller, without blocking the caller's own loop."""
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return await asyncio.wrap_future(future)

    def close(self) -> None:
        """Stop and join the dedicated thread. Safe to call more than once."""
        if self._loop is None or not self._thread.is_alive():
            return
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)


# Seconds an evicted LightRAG instance keeps running before it is finalised, so a
# request that started on it just before a configuration change can still finish
# (an agent turn that searches both silos can take several minutes).
_RETIRE_GRACE_S = 900

# Rows per transaction when wiping a workspace's Neo4j nodes (bounds memory/lock size).
_NEO4J_DELETE_BATCH_ROWS = 5000


def _close_retired_instance(collection_name: str, rag, loop: "_CollectionEventLoop") -> None:
    """Release what an evicted *rag* holds (Neo4j driver, Qdrant client, its
    reference on the shared Postgres pool) on its own loop, then stop that loop."""
    try:
        loop.run(rag.finalize_storages(), timeout=30)
    except Exception:
        logger.warning("Error finalising LightRAG storages of '%s'", collection_name, exc_info=True)
    finally:
        loop.close()


class _SharedRagRuntime:
    """The built ``LightRAG`` instances, their dedicated loops and init locks,
    shared by every ``LightRAGStore`` created with ``shared_runtime=True``.

    ``VectorStoreFactory`` builds a fresh store per call, and each store used to
    build (and never close) its own ``LightRAG`` per collection: a Neo4j driver,
    a Qdrant client, an embedding probe and a 1-13 s handshake per agent turn,
    until the backend held ~100 sockets and Postgres refused new connections.
    Stores that carry the same configuration now reuse one instance per
    collection; ``fingerprints`` records the configuration each cached instance
    was built with, so a changed silo setting replaces it (see ``retire``).
    """

    def __init__(self):
        self.rag_instances: Dict[str, Any] = {}
        self.init_locks: Dict[str, threading.RLock] = {}
        self.collection_loops: Dict[str, "_CollectionEventLoop"] = {}
        self.fingerprints: Dict[str, str] = {}
        self._dir_lock = threading.Lock()
        self._working_dir: Optional[str] = None

    def working_dir(self) -> str:
        """One scratch directory for the whole process (LightRAG only needs a
        path for ancillary local caches; the data lives in Neo4j/Qdrant/Postgres)."""
        if self._working_dir is None:
            with self._dir_lock:
                if self._working_dir is None:
                    self._working_dir = tempfile.mkdtemp(prefix="lightrag_")
        return self._working_dir

    def retire(self, collection_name: str) -> None:
        """Drop *collection_name*'s cached instance and finalise it after the
        grace period. The init lock is kept: a concurrent builder may hold it."""
        rag = self.rag_instances.pop(collection_name, None)
        loop = self.collection_loops.pop(collection_name, None)
        self.fingerprints.pop(collection_name, None)
        if loop is None:
            return
        if rag is None:
            loop.close()
            return
        timer = threading.Timer(
            _RETIRE_GRACE_S, _close_retired_instance, args=(collection_name, rag, loop)
        )
        timer.daemon = True
        timer.start()


def _service_signature(service) -> Optional[Tuple[str, str]]:
    """Stable digest of an ``AIService``/``EmbeddingService`` row, or ``None``
    when *service* is not a readable ORM object (the caller then keeps a private
    runtime). Hashed so no api key is kept in memory beyond the row itself."""
    if service is None:
        return ("none", "")
    try:
        from sqlalchemy import inspect as sa_inspect  # noqa: WPS433

        values = [
            (attr.key, repr(getattr(service, attr.key)))
            for attr in sa_inspect(service).mapper.column_attrs
        ]
    except Exception:  # noqa: BLE001 - not an ORM row, or detached/expired
        return None
    return (type(service).__name__, hashlib.sha256(repr(values).encode()).hexdigest())


def _config_fingerprint(services: Tuple[Any, ...], settings: Tuple[Any, ...]) -> Optional[str]:
    """Digest of everything a built ``LightRAG`` instance depends on, or ``None``
    when any service cannot be fingerprinted."""
    signatures = [_service_signature(service) for service in services]
    if any(signature is None for signature in signatures):
        return None
    return hashlib.sha256(repr((signatures, settings)).encode()).hexdigest()


_SHARED_RUNTIME = _SharedRagRuntime()


def _close_all_collection_loops(loops: Dict[str, "_CollectionEventLoop"]) -> None:
    """Close every ``_CollectionEventLoop`` in *loops* — used both by
    ``LightRAGStore.delete_collection`` (one collection) and as the
    ``weakref.finalize`` callback that tears every remaining one down when a
    ``LightRAGStore`` itself is garbage collected (it is not a process-wide
    singleton — see ``VectorStoreFactory``/``SiloService._get_vector_store``,
    which build a fresh store per call — so without this, each dedicated
    thread+Neo4j-connection would otherwise leak forever)."""
    for name, loop in list(loops.items()):
        try:
            loop.close()
        except Exception:
            logger.warning("Error closing LightRAG collection loop for '%s'", name, exc_info=True)


# MAX_TOTAL_TOKENS is passed to LightRAG's own QueryParam, but its entity/
# relation expansion can still overshoot it (seen live: 155k tokens against a
# 120k budget, crashing the synthesis call with a 400 from the LLM). This is
# the hard stop LightRAG itself doesn't provide: truncate the assembled
# context ourselves before it ever reaches the LLM.
def _clamp_docs_to_token_budget(docs: List[Document], max_total_tokens: Optional[int]) -> None:
    import os  # noqa: WPS433
    import tiktoken  # noqa: WPS433

    # Per-agent override, else the same env var LightRAG's own QueryParam
    # defaults from (see docker-compose.yaml) — never unlimited.
    max_total_tokens = max_total_tokens or int(os.getenv("MAX_TOTAL_TOKENS", "120000"))

    enc = tiktoken.get_encoding("o200k_base")
    for doc in docs:
        tokens = enc.encode(doc.page_content)
        if len(tokens) > max_total_tokens:
            doc.page_content = enc.decode(tokens[:max_total_tokens])


def _is_vector_storage_empty(exc: BaseException) -> bool:
    """True for LightRAG 1.5.8's empty-vector gate (graph alive, vectors gone)."""
    try:
        from lightrag.exceptions import VectorStorageEmptyError
    except ImportError:  # pragma: no cover - lightrag always present when this runs
        return False
    return isinstance(exc, VectorStorageEmptyError)


def _set_silo_error(silo_id: int, message: str) -> None:
    """Record a silo-level failure (own short session: the caller may be mid-rollback)."""
    from datetime import datetime

    from db.database import SessionLocal  # noqa: WPS433
    from models.silo import Silo  # noqa: WPS433

    db = SessionLocal()
    try:
        db.query(Silo).filter(Silo.silo_id == silo_id).update(
            {"last_error": message, "last_error_at": datetime.now()},
            synchronize_session=False,
        )
        db.commit()
    except Exception as exc:
        db.rollback()
        logger.warning("Could not record failure on Silo %s: %s", silo_id, exc)
    finally:
        db.close()


def _silo_app_id(silo_id: int):
    """The silo's app id, for repair links in typed errors (None when it cannot be read)."""
    from db.database import SessionLocal  # noqa: WPS433
    from models.silo import Silo  # noqa: WPS433

    db = SessionLocal()
    try:
        row = db.query(Silo.app_id).filter(Silo.silo_id == silo_id).first()
        return row[0] if row else None
    except Exception as exc:
        logger.warning("Could not read Silo %s app_id: %s", silo_id, exc)
        return None
    finally:
        db.close()


def _clear_silo_error_if_set(silo_id: int) -> None:
    """Clear a silo-level failure after a successful query (write only when set)."""
    from db.database import SessionLocal  # noqa: WPS433
    from models.silo import Silo  # noqa: WPS433

    db = SessionLocal()
    try:
        db.query(Silo).filter(Silo.silo_id == silo_id, Silo.last_error.isnot(None)).update(
            {"last_error": None, "last_error_at": None}, synchronize_session=False
        )
        db.commit()
    except Exception as exc:
        db.rollback()
        logger.warning("Could not clear failure on Silo %s: %s", silo_id, exc)
    finally:
        db.close()


class LightRAGRetriever(BaseRetriever):
    """LangChain retriever backed by a LightRAG instance.

    This retriever wraps ``LightRAG.aquery`` so it can be plugged into any
    LangChain chain that expects a :class:`~langchain_core.retrievers.BaseRetriever`.

    The retriever always calls LightRAG with ``only_need_context=True``,
    skipping LightRAG's own LLM generation and returning the raw graph context
    instead. The agent's LLM handles query synthesis. The ``raw_data``
    (entities, relationships, chunks, references) is stored in the Document
    metadata under the ``lightrag_raw_data`` key so the streaming layer can
    surface it as a knowledge-graph bubble in the playground UI.

    ``store`` + ``collection_name`` are used instead of a pre-built
    ``rag_instance`` so every call — sync or async — goes through
    ``store._get_rag_instance``/``_aget_rag_instance`` and then
    ``store._run_on_collection_loop``/``_arun_on_collection_loop``, which
    dispatch onto that collection's own dedicated event loop (see
    ``_CollectionEventLoop``). Using a pre-built instance directly would risk
    running ``aquery()`` on a DIFFERENT loop than the one that ran
    ``initialize_storages()``, causing "Future attached to a different loop"
    errors (or worse — see ``_run_async``'s history).
    """

    store: Any = Field(exclude=True)
    collection_name: str
    query_mode: str = "hybrid"
    top_k: int = 5
    # None keeps LightRAG's own default (its dataclass field reads CHUNK_TOP_K /
    # MAX_TOTAL_TOKENS from the environment at import time). Passed explicitly
    # so a per-silo value doesn't depend on import ordering.
    chunk_top_k: Optional[int] = None
    max_total_tokens: Optional[int] = None

    class Config:  # noqa: D106
        arbitrary_types_allowed = True

    def _query_param(self):
        """Build the QueryParam for this retriever, omitting unset overrides."""
        from lightrag.base import QueryParam  # noqa: WPS433

        kwargs = {
            "mode": self.query_mode,
            "top_k": self.top_k,
            "only_need_context": True,
        }
        if self.chunk_top_k is not None:
            kwargs["chunk_top_k"] = self.chunk_top_k
        if self.max_total_tokens is not None:
            kwargs["max_total_tokens"] = self.max_total_tokens
        return QueryParam(**kwargs)

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Optional[CallbackManagerForRetrieverRun] = None,
    ) -> List[Document]:
        try:
            rag = self.store._get_rag_instance(self.collection_name)
            param = self._query_param()
            # aquery_llm returns a dict with both the context string
            # (llm_response.content) and the structured graph data (data.*).
            # The legacy aquery() wrapper discards raw_data, so we can't use it.
            # Dispatched onto this collection's OWN dedicated loop (not the
            # generic _run_async) — see _CollectionEventLoop.
            response = self.store._run_on_collection_loop(
                self.collection_name, rag.aquery_llm(query, param=param)
            )
        except Exception as exc:
            self.store._record_retrieval_failure(self.collection_name, exc)
            raise
        if page_marks_enabled():
            annotate_page_marks(response, self.collection_name)
        docs = _wrap_query_response(
            response,
            self.query_mode,
            name_map=_best_variant_names(
                self.collection_name, _collect_graph_names(response)
            ),
        )
        _clamp_docs_to_token_budget(docs, self.max_total_tokens)
        logger.debug("[LightRAG retriever] query=%r mode=%s top_k=%d → %d doc(s)", query, self.query_mode, self.top_k, len(docs))
        self.store._record_retrieval_success(self.collection_name)
        return docs

    async def _aget_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Optional[AsyncCallbackManagerForRetrieverRun] = None,
    ) -> List[Document]:
        try:
            # _aget_rag_instance builds/caches this collection's rag instance (and
            # its dedicated loop) without blocking this coroutine's own loop.
            rag = await self.store._aget_rag_instance(self.collection_name)
            param = self._query_param()
            # aquery_llm returns both context (llm_response.content) and graph
            # data (data.*); the legacy aquery() wrapper discards raw_data.
            # Dispatched onto this collection's OWN dedicated loop (not this
            # coroutine's own loop) — see _CollectionEventLoop.
            response = await self.store._arun_on_collection_loop(
                self.collection_name, rag.aquery_llm(query, param=param)
            )
        except Exception as exc:
            self.store._record_retrieval_failure(self.collection_name, exc)
            raise
        if page_marks_enabled():
            await asyncio.to_thread(annotate_page_marks, response, self.collection_name)
        docs = _wrap_query_response(
            response,
            self.query_mode,
            # DB lookup off the loop (asyncio.to_thread) so a slow metadata read
            # can never stall streaming for the turn.
            name_map=await _abest_variant_names(
                self.collection_name, _collect_graph_names(response)
            ),
        )
        _clamp_docs_to_token_budget(docs, self.max_total_tokens)
        logger.debug("[LightRAG retriever] query=%r mode=%s top_k=%d → %d doc(s)", query, self.query_mode, self.top_k, len(docs))
        self.store._record_retrieval_success(self.collection_name)
        return docs


_LIGHTRAG_KEYWORDS_RE = re.compile(
    r'\{[^{}]*"high_level_keywords"[^{}]*\}', re.DOTALL
)
# LightRAG global-mode context embeds community-report citation tags like
# [Data: Reports (1, 2, 3)] or [Data: Entities (4)].  The outer LLM reads
# these IDs and echoes them as "[N]" citations — meaningless to users.
_LIGHTRAG_DATA_TAG_RE = re.compile(r'\[Data:[^\]]+\]')


def _extract_lightrag_keywords(text: str) -> tuple[str, dict]:
    """Split LightRAG context string into (clean_content, keywords_dict).

    Strips two kinds of LightRAG metadata from page_content so the outer LLM
    never sees them:
    - The query-keyword JSON block (high_level_keywords / low_level_keywords)
    - [Data: Reports (N, N)] citation tags from global-mode community reports
    Both are internal LightRAG artefacts, not retrieved knowledge.
    """
    import json as _json
    m = _LIGHTRAG_KEYWORDS_RE.search(text)
    keywords = {}
    if m:
        try:
            keywords = _json.loads(m.group())
        except Exception:
            pass
        text = _LIGHTRAG_KEYWORDS_RE.sub("", text).strip()
    text = _LIGHTRAG_DATA_TAG_RE.sub("", text).strip()
    return text, keywords


def _wrap_response(response: str, query_mode: str) -> List[Document]:
    """Wrap a plain string LightRAG response into a LangChain Document."""
    if not response or not str(response).strip():
        return []
    content, keywords = _extract_lightrag_keywords(str(response))
    return [
        Document(
            page_content=content,
            metadata={"source": "lightrag", "query_mode": query_mode, "lightrag_keywords": keywords},
        )
    ]


def _wrap_query_response(response: Any, query_mode: str, name_map: Optional[Dict[str, str]] = None) -> List[Document]:
    """Wrap a LightRAG ``aquery_llm`` response into LangChain Documents.

    *response* is the dict returned by ``rag.aquery_llm`` — it carries the
    context string under ``llm_response.content`` (because we always query with
    ``only_need_context=True``) and the structured graph data under ``data``.
    That graph data is stored in Document metadata under ``lightrag_raw_data``
    so the streaming layer can surface it as a knowledge-graph bubble in the
    playground UI. A plain ``QueryResult``/string is still accepted as a
    fallback for backward compatibility.

    ``name_map`` (canonical → display variant) is applied to the graph data so
    the bubble shows the same names the graph explorer shows — and so the
    streaming layer's ``merge_lightrag_graph`` (which dedups entities by id)
    keeps treating spelling variants of one entity as ONE node. The LLM's own
    context string is NOT rewritten: it must keep matching what LightRAG
    actually indexed.
    """
    if not response:
        return []

    if isinstance(response, dict):
        content = (response.get("llm_response") or {}).get("content") or ""
        raw_data = response
    else:
        llm_r = getattr(response, "llm_response", None)
        content = getattr(llm_r, "content", None) if llm_r else None
        content = content or getattr(response, "content", None) or str(response)
        raw_data = getattr(response, "raw_data", None) or {}
    raw_content = str(content)
    content, keywords = _extract_lightrag_keywords(raw_content)
    if keywords:
        logger.info("[LightRAG] stripped keywords from content (found=%s)", list(keywords.keys()))
    if "high_level_keywords" in raw_content and not keywords:
        logger.warning("[LightRAG] keyword JSON in content but regex did NOT strip it; tail=%r", raw_content[-200:])
    graph_data = _normalize_lightrag_graph(raw_data, name_map)
    graph = graph_data.get("data", {})
    has_graph = bool(graph.get("entities") or graph.get("chunks"))
    if not content:
        logger.warning("[LightRAG] content empty after strip for mode=%s (has_graph=%s)", query_mode, has_graph)
        if not has_graph:
            return []
        # Return a doc with a minimal placeholder so the artifact carries graph data
        # even when LightRAG produces no context string (e.g. empty corpus, global mode).
        content = "(no context retrieved)"
    logger.info("[LightRAG] graph_data entities=%d relationships=%d chunks=%d",
                len(graph_data.get("data", {}).get("entities", [])),
                len(graph_data.get("data", {}).get("relationships", [])),
                len(graph_data.get("data", {}).get("chunks", [])))
    return [
        Document(
            page_content=str(content),
            metadata={
                "source": "lightrag",
                "query_mode": query_mode,
                "lightrag_raw_data": graph_data,
                "lightrag_keywords": keywords,
            },
        )
    ]


def _normalize_lightrag_graph(raw_data: dict, name_map: Optional[Dict[str, str]] = None) -> dict:
    """Normalize LightRAG raw_data to the shape expected by the frontend LightRAGGraphData type.

    LightRAG returns entity_name/entity_type/description and entity1/entity2 for
    relationships. The frontend expects id/name for entities and id/source/target
    for relationships.

    ``name_map`` (canonical node name → display variant, from the
    ``entity_name_variant`` table) rewrites names for presentation ONLY — the
    graph node identity stays the canonical merge key LightRAG fused on.
    """
    if not isinstance(raw_data, dict):
        return {}
    data = raw_data.get("data", {})
    if not isinstance(data, dict):
        try:
            data = vars(data)
        except TypeError:
            logger.warning("[LightRAG] _normalize: cannot coerce %s to dict", type(data).__name__)
            return {}

    def display(name: str) -> str:
        if name_map:
            return name_map.get(name, name)
        return name

    entities = []
    known = set()
    for e in data.get("entities", []):
        name = display(_graph_entity_name(e))
        if name:
            known.add(name)
        entities.append({
            "id": name,
            "name": name,
            "entity_type": e.get("entity_type", ""),
            "description": e.get("description", ""),
            "file_path": e.get("file_path", ""),
            # <SEP>-joined chunk ids this entity was extracted from — lets the
            # frontend highlight entities that came from cited chunks.
            "source_id": e.get("source_id", ""),
        })

    relationships = []
    # Names LightRAG actually returned in the entity list — the anchor set for
    # the truncated-relationship rule below (stubs synthesized later must NOT
    # count as anchors, so the decision stays order-independent).
    real = set(known)
    for i, r in enumerate(data.get("relationships", [])):
        raw_src, raw_tgt = _graph_relation_endpoints(r)
        src = display(raw_src)
        tgt = display(raw_tgt)
        # A relationship whose BOTH endpoints were truncated anchors nothing to
        # the returned knowledge (neither entity made the entity list): drop it
        # instead of synthesizing a stub-to-stub gray island in the canvas.
        if not (src and src in real) and not (tgt and tgt in real):
            continue
        relationships.append({
            "id": r.get("id") or f"rel_{i}",
            "source": src,
            "target": tgt,
            "description": r.get("description", ""),
            "keywords": r.get("keywords", ""),
            "source_id": r.get("source_id", ""),
        })
        # LightRAG truncates entities and relationships by independent token
        # budgets, so a relationship may reference an entity absent from the
        # entity list. Add that endpoint as a minimal "partial" node so the edge
        # can still be drawn; the frontend renders these in a muted color.
        # Relationships with no real endpoint were dropped above, so a stub is
        # always anchored to a real entity.
        for endpoint in (src, tgt):
            if endpoint and endpoint not in known:
                known.add(endpoint)
                entities.append({
                    "id": endpoint,
                    "name": endpoint,
                    "entity_type": "",
                    "description": "",
                    "file_path": "",
                    "partial": True,
                })

    chunks = []
    for c in data.get("chunks", []):
        chunk_id = c.get("chunk_id") or c.get("id") or ""
        entry = {
            "id": chunk_id,
            "content": c.get("content") or c.get("text") or "",
            "file_path": c.get("file_path", ""),
        }
        page_end = c.get("page_end")
        match = CHUNK_ID_RESOURCE_PAGE_RE.match(chunk_id)
        if match:
            entry["resource_id"] = int(match.group(1))
            if match.group(2):
                entry["page"] = int(match.group(2))
                entry["file_path"] = _page_label(entry["file_path"], entry["page"], page_end)
                if page_end:
                    entry["page_end"] = page_end
        chunks.append(entry)

    return {
        "data": {
            "entities": entities,
            "relationships": relationships,
            "chunks": chunks,
            "references": data.get("references", []),
        }
    }


def _resolve_query_mode(search_type: str) -> str:
    """Map a ``search_type`` string to a LightRAG query mode.

    Recognises the standard ``VectorStoreInterface`` values (``similarity``,
    ``mmr``) and also passes through native LightRAG modes unchanged.
    """
    if search_type in _LIGHTRAG_MODES:
        return search_type
    mapping = {
        "similarity": "hybrid",
        "similarity_score_threshold": "hybrid",
        "mmr": "mix",
    }
    return mapping.get(search_type, "hybrid")


class LightRAGStore(VectorStoreInterface):
    """LightRAG implementation of the vector store interface.

    Each *collection* (``silo_{id}``) maps to a separate ``LightRAG``
    workspace.  Instances are created lazily on first use and cached for the
    lifetime of this store.
    """

    def __init__(
        self,
        db,
        ai_service,
        embedding_service,
        workspace_prefix: str = "silo",
        *,
        keywords_service=None,
        vlm_service=None,
        lightrag_vector_db_type: Optional[str] = None,
        lightrag_chunk_token_size: Optional[int] = None,
        lightrag_chunk_overlap_token_size: Optional[int] = None,
        lightrag_chunk_strategy: Optional[str] = None,
        lightrag_language: Optional[str] = None,
        lightrag_entity_extract_max_gleaning: Optional[int] = None,
        lightrag_max_source_ids_per_entity: Optional[int] = None,
        lightrag_max_source_ids_per_relation: Optional[int] = None,
        lightrag_entity_types: Optional[str] = None,
        shared_runtime: bool = False,
    ):
        self.db = db
        # ``ai_service`` is the legacy single-LLM parameter — it acts as the
        # EXTRACT role and as a fallback for KEYWORDS/VLM when those are
        # not configured. The new role-specific services let callers
        # override each role independently.
        self.ai_service = ai_service
        self.extract_service = ai_service
        self.keywords_service = keywords_service
        self.vlm_service = vlm_service
        self.lightrag_vector_db_type = (lightrag_vector_db_type or "QDRANT").upper()
        self._chunk_token_size = lightrag_chunk_token_size
        self._chunk_overlap_token_size = lightrag_chunk_overlap_token_size
        self._chunk_process_option = _CHUNK_STRATEGY_OPTION.get(
            lightrag_chunk_strategy, "F"
        )
        self.language = lightrag_language
        self.entity_extract_max_gleaning = lightrag_entity_extract_max_gleaning
        self.max_source_ids_per_entity = lightrag_max_source_ids_per_entity
        self.max_source_ids_per_relation = lightrag_max_source_ids_per_relation
        self.entity_types = lightrag_entity_types
        self.embedding_service = embedding_service
        self.workspace_prefix = workspace_prefix
        # With ``shared_runtime`` the built instances, their loops and locks live
        # in the process-wide _SHARED_RUNTIME and are reused by every store with
        # the same configuration (``_fingerprint``); the store only borrows them.
        # A configuration that cannot be fingerprinted keeps the private runtime.
        self._fingerprint: Optional[str] = None
        if shared_runtime:
            self._fingerprint = _config_fingerprint(
                (self.extract_service, keywords_service, vlm_service, embedding_service),
                (
                    self.lightrag_vector_db_type, lightrag_chunk_token_size,
                    lightrag_chunk_overlap_token_size, lightrag_chunk_strategy,
                    lightrag_language, lightrag_entity_extract_max_gleaning,
                    lightrag_max_source_ids_per_entity, lightrag_max_source_ids_per_relation,
                    lightrag_entity_types, workspace_prefix,
                ),
            )
        if self._fingerprint is not None:
            self._rag_instances = _SHARED_RUNTIME.rag_instances
            self._init_locks = _SHARED_RUNTIME.init_locks
            self._collection_loops = _SHARED_RUNTIME.collection_loops
            self._working_dir = _SHARED_RUNTIME.working_dir()
        else:
            self._rag_instances: Dict[str, Any] = {}
            # Per-collection reentrant locks guarding "check cache, build+cache if
            # absent" for BOTH the rag instance and its dedicated event loop below
            # — reentrant because _get_rag_instance calls
            # _get_or_create_collection_loop while already holding this same lock.
            self._init_locks: Dict[str, threading.RLock] = {}
            # One persistent background thread+loop per collection — see
            # _CollectionEventLoop. Every coroutine touching a collection's cached
            # ``rag``/Neo4j-driver instance runs on ITS loop (never a throwaway
            # one), for as long as that instance stays cached.
            self._collection_loops: Dict[str, "_CollectionEventLoop"] = {}
            # A private store owns what it builds: close every dedicated loop it
            # ever created once the store itself is garbage collected, so a
            # short-lived store never leaks a thread + live Neo4j connection.
            weakref.finalize(self, _close_all_collection_loops, self._collection_loops)
            # Scratch directory so LightRAG's working_dir requirement is met
            # without polluting the project tree.  The directory is only used for
            # ancillary local caches (e.g. tiktoken); actual data lives in
            # Neo4j / Qdrant / PostgreSQL. Removed together with the store.
            self._working_dir = tempfile.mkdtemp(prefix="lightrag_")
            weakref.finalize(self, shutil.rmtree, self._working_dir, True)

    def _get_or_create_init_lock(self, collection_name: str) -> threading.RLock:
        """Return the per-collection lock, creating it race-free if absent.

        ``dict.setdefault`` is a single dict method call, so it's already
        atomic under the GIL — no extra guard lock needed here (unlike
        ``_get_or_create_collection_loop`` below, whose value has a real side
        effect — spawning a thread — so a throwaway one can't just be
        discarded).
        """
        return self._init_locks.setdefault(collection_name, threading.RLock())

    def _get_or_create_collection_loop(self, collection_name: str) -> "_CollectionEventLoop":
        """Return *collection_name*'s dedicated event loop, creating it
        race-free (under its per-collection lock) if this is the first touch.
        """
        loop = self._collection_loops.get(collection_name)
        if loop is not None:
            return loop
        lock = self._get_or_create_init_lock(collection_name)
        with lock:
            loop = self._collection_loops.get(collection_name)
            if loop is None:
                loop = _CollectionEventLoop(collection_name)
                self._collection_loops[collection_name] = loop
            return loop

    def _run_on_collection_loop(self, collection_name: str, coro):
        """Run *coro* — built against *collection_name*'s cached ``rag``
        instance — on that collection's dedicated loop, from a SYNC caller.

        Every coroutine that touches a cached ``rag``/Neo4j-driver instance
        must go through this (or ``_arun_on_collection_loop``) instead of the
        generic ``_run_async``, which has no notion of which collection its
        throwaway loop belongs to — exactly the mismatch this used to crash
        on.
        """
        return self._get_or_create_collection_loop(collection_name).run(coro)

    async def _arun_on_collection_loop(self, collection_name: str, coro):
        """Async twin of ``_run_on_collection_loop`` — schedules *coro* on the
        collection's dedicated loop without blocking the caller's own loop."""
        return await self._get_or_create_collection_loop(collection_name).arun(coro)

    def _record_retrieval_failure(self, collection_name: str, exc: Exception) -> None:
        """Passive service-health recording for a failed retrieval (no probing).

        Coarse by design: the provider exception does not reveal which role failed, so
        every query-time service of the silo is marked; a healthy one clears itself on
        its next success. ``concerns_service`` keeps our own bugs off the services.
        """
        silo_id = _silo_id_from_collection(collection_name)
        if not silo_id:
            return
        app_id = _silo_app_id(silo_id)
        if _is_vector_storage_empty(exc):
            _set_silo_error(silo_id, f"LightRAG index inconsistent: {exc}")
            from utils.service_failure_errors import silo_index_inconsistent  # noqa: WPS433

            raise silo_index_inconsistent(silo_id, str(exc), app_id=app_id) from exc
        from models.ai_service import AIService  # noqa: WPS433
        from models.embedding_service import EmbeddingService  # noqa: WPS433
        from services.service_health_service import ServiceHealthService  # noqa: WPS433
        from utils.provider_errors import classify_provider_error  # noqa: WPS433

        err = classify_provider_error(exc, "Knowledge index (LightRAG)")
        if not err.concerns_service or err.is_transient:
            return
        ServiceHealthService.record_failure(AIService, self.extract_service, err)
        ServiceHealthService.record_failure(AIService, self.keywords_service, err)
        ServiceHealthService.record_failure(EmbeddingService, self.embedding_service, err)
        if not err.is_transient:
            from utils.service_failure_errors import silo_service_failure  # noqa: WPS433

            raise silo_service_failure(
                silo_id, err, service_name=getattr(self.extract_service, "description", None),
                app_id=app_id,
            ) from exc

    def _record_retrieval_success(self, collection_name: str) -> None:
        """Clear silo/service failures after a successful retrieval (writes only when set)."""
        silo_id = _silo_id_from_collection(collection_name)
        if not silo_id:
            return
        from models.ai_service import AIService  # noqa: WPS433
        from models.embedding_service import EmbeddingService  # noqa: WPS433
        from services.service_health_service import ServiceHealthService  # noqa: WPS433

        ServiceHealthService.record_success(AIService, self.extract_service)
        ServiceHealthService.record_success(AIService, self.keywords_service)
        ServiceHealthService.record_success(EmbeddingService, self.embedding_service)
        _clear_silo_error_if_set(silo_id)

    def _get_rag_instance(self, collection_name: str, rebuilding_vector_storage: bool = False):
        """Return a cached ``LightRAG`` instance for *collection_name*.

        Thread-safe: checking the cache and, if absent, building the
        instance, initialising its storages (Neo4j driver included) on its
        own dedicated loop (see ``_CollectionEventLoop``), and caching both,
        all happen under that collection's lock — so two threads racing to
        first-touch the same collection can never both build it, matching
        ``_aget_rag_instance``'s guarantee (which now simply delegates here).

        ``rebuilding_vector_storage=True`` builds the instance with 1.5.8's
        gate bypass so a silo whose vectors are gone while the graph survives
        (a previously failed wipe) can still be opened. Only the wipe path
        uses it; a cached instance already initialised ignores the flag.

        Used by synchronous callers (indexing, background threads); async
        callers should use ``_aget_rag_instance`` instead.
        """
        self._evict_if_stale(collection_name)
        if collection_name in self._rag_instances:
            return self._rag_instances[collection_name]

        lock = self._get_or_create_init_lock(collection_name)
        with lock:
            # Re-check after acquiring the lock — another thread may have
            # built + cached the instance while we were waiting.
            if collection_name in self._rag_instances:
                return self._rag_instances[collection_name]

            rag = self._build_rag(collection_name)
            if rebuilding_vector_storage:
                # LightRAG dataclass field, read by the vector-space gate at
                # initialize_storages() (expect_empty_vector_storage): set
                # after the build so _build_rag's signature stays unchanged.
                rag.rebuilding_vector_storage = True
            collection_loop = self._get_or_create_collection_loop(collection_name)
            # initialize_storages() opens the Neo4j driver — run it on this
            # collection's OWN dedicated loop so every later call (query,
            # insert, ...) can keep reusing that same loop instead of a fresh
            # throwaway one.
            with _INIT_STORAGES_LOCK:
                try:
                    collection_loop.run(rag.initialize_storages())
                except Exception:
                    # 1.5.8's init-time checks (vector-space gate, config
                    # identity, vector-index dimension) raise AFTER the
                    # storages opened; finalise here or every retry on a
                    # rejected silo leaks the Neo4j driver / Qdrant client /
                    # Postgres pool reference. The instance is NOT cached,
                    # so the next attempt starts clean.
                    try:
                        collection_loop.run(rag.finalize_storages(), timeout=30)
                    except Exception:
                        logger.warning(
                            "Error finalising LightRAG storages of '%s' after "
                            "a failed initialize", collection_name, exc_info=True,
                        )
                    raise
            self._rag_instances[collection_name] = rag
            if self._fingerprint is not None:
                _SHARED_RUNTIME.fingerprints[collection_name] = self._fingerprint
            logger.info("Created LightRAG instance for workspace '%s'", collection_name)
            return rag

    def _evict_if_stale(self, collection_name: str) -> None:
        """Replace the shared instance of *collection_name* when it was built with
        another configuration (the silo's settings changed since). No-op for a
        private store and on the common path, where the fingerprints match."""
        fingerprint = self._fingerprint
        if fingerprint is None:
            return
        fingerprints = _SHARED_RUNTIME.fingerprints
        if fingerprints.get(collection_name, fingerprint) == fingerprint:
            return
        with self._get_or_create_init_lock(collection_name):
            if fingerprints.get(collection_name, fingerprint) != fingerprint:
                logger.info(
                    "LightRAG configuration of '%s' changed; replacing its cached instance",
                    collection_name,
                )
                _SHARED_RUNTIME.retire(collection_name)

    def _build_rag(self, collection_name: str):
        """Build a fresh (uninitialised) LightRAG instance for *collection_name*."""
        from lightrag import LightRAG  # noqa: WPS433

        # Every silo's kv_storage/doc_status_storage (and vector_storage when
        # PGVECTOR) is Postgres-backed (see storage_config.py) and shares one
        # process-wide asyncpg pool — patch it onto the shared loop before
        # this (or any) collection ever touches it. Idempotent/no-op after
        # the first call.
        _ensure_shared_postgres_loop_patch()

        # Fold entity names ("MCF-40"/"mcf 40"/"Mcf 40") into one canonical
        # merge key so LightRAG fuses them natively, and count the raw
        # spellings for display-name selection (see §6.1 of
        # docs/dependencies/lightrag.md). Idempotent global patch.
        from tools.vector_stores.lightrag.entity_name_normalization import (
            ensure_entity_name_normalization_patch,
        )
        ensure_entity_name_normalization_patch()

        from tools.vector_stores.lightrag.adapters import (
            build_embedding_func,
            build_llm_model_func,
            build_role_llm_configs,
        )
        from tools.vector_stores.lightrag.storage_config import build_storage_config

        import config  # noqa: WPS433

        storage_cfg = build_storage_config(vector_db_type=self.lightrag_vector_db_type)
        base_llm_func = build_llm_model_func(self.extract_service)
        role_configs = build_role_llm_configs(
            extract_service=self.extract_service,
            keywords_service=self.keywords_service,
            vlm_service=self.vlm_service,
        )
        emb_func = build_embedding_func(self.embedding_service)

        # Forward the silo's chunking/source-id-cap config to LightRAG.
        # Omit each key when unset so LightRAG keeps its own defaults.
        extra_kwargs: Dict[str, Any] = {}

        # Force JSON-structured extraction unconditionally — LightRAG's own
        # default (env var ENTITY_EXTRACTION_USE_JSON, false unless set) causes
        # silent, severe data loss with the delimited-text format on several
        # LLMs (open-source and cloud alike): runaway/repetitive generation
        # that never reaches the completion marker, and record-prefix/newline
        # collapse on repetitive content that the parser can't recover from.
        # JSON mode can't have either failure by construction (schema-validated
        # objects, not free text). See docs/testing/lightrag_extraction_benchmark_corpus.md.
        # Passed as a kwarg (not the env var) so no deployment can silently
        # regress to the broken default.
        extra_kwargs["entity_extraction_use_json"] = True

        if self._chunk_token_size:
            extra_kwargs["chunk_token_size"] = self._chunk_token_size
        if self._chunk_overlap_token_size is not None:
            extra_kwargs["chunk_overlap_token_size"] = self._chunk_overlap_token_size
        if self.max_source_ids_per_entity:
            extra_kwargs["max_source_ids_per_entity"] = self.max_source_ids_per_entity
        if self.max_source_ids_per_relation:
            extra_kwargs["max_source_ids_per_relation"] = self.max_source_ids_per_relation

        # Logged, not silent: LightRAG's own warning for "rerank enabled but no
        # model configured" is easy to miss, and an unnoticed no-op here looks
        # exactly like a reranker that simply isn't helping.
        rerank_func = _build_rerank_func()
        if rerank_func is not None:
            extra_kwargs["rerank_model_func"] = rerank_func
            logger.info(
                "[%s] Rerank enabled: model=%s endpoint=%s",
                collection_name, config.LIGHTRAG_RERANK_MODEL, config.LIGHTRAG_RERANK_URL,
            )

        gleaning = (
            self.entity_extract_max_gleaning
            if self.entity_extract_max_gleaning is not None
            else config.ENTITY_EXTRACT_MAX_GLEANING
        )

        # Page-aware chunking via LightRAG's legacy chunking_func hook — see
        # _ainsert / _achunk_page_aware. ``rag`` is late-bound: the closure
        # captures the variable, not its value now, so by the time LightRAG
        # actually CALLS this (during indexing) ``rag`` already points at the
        # instance built two lines below.
        option = self._chunk_process_option

        def _page_aware_chunking(
            tokenizer, content, _split_by_character, _split_by_character_only,
            _overlap, _size,
        ):
            # The overlap/size positional args LightRAG passes here are the
            # stale top-level legacy params — ignored, since
            # _achunk_page_aware re-resolves per-strategy options itself via
            # resolve_chunk_options (addon_params['chunker']), not these.
            return _achunk_page_aware(rag, option, tokenizer, content)

        rag = LightRAG(
            working_dir=self._working_dir,
            workspace=collection_name,
            llm_model_func=base_llm_func,
            role_llm_configs=role_configs,
            embedding_func=emb_func,
            graph_storage=storage_cfg["graph_storage"],
            vector_storage=storage_cfg["vector_storage"],
            kv_storage=storage_cfg["kv_storage"],
            doc_status_storage=storage_cfg["doc_status_storage"],
            entity_extract_max_gleaning=gleaning,
            chunking_func=_page_aware_chunking,
            **extra_kwargs,
        )
        # Mutate in place (not a constructor kwarg) so LightRAG's own
        # addon_params defaults (e.g. entity_types) aren't clobbered.
        # Shared by both entity extraction (indexing) and keyword extraction
        # (query) — LightRAG has no per-role language override.
        if self.language:
            rag.addon_params["language"] = self.language

        # entity_types resolution — LightRAG 1.5.8 (like 1.5.6) reads
        # addon_params['entity_types_guidance'] (a guidance string), not a
        # bare type list. LightRAG does not localize its own default
        # guidance, so a Spanish silo left blank gets this project's Spanish
        # translation instead; an English/unset silo left blank keeps
        # LightRAG's own built-in English default guidance untouched.
        explicit_entity_types = _parse_entity_types(self.entity_types)
        if explicit_entity_types:
            rag.addon_params["entity_types_guidance"] = _build_entity_types_guidance(
                explicit_entity_types
            )
        elif self.language == "Spanish":
            rag.addon_params["entity_types_guidance"] = _build_entity_types_guidance(
                _SPANISH_DEFAULT_ENTITY_TYPES
            )
        return rag

    async def _aget_rag_instance(self, collection_name: str):
        """Async twin of ``_get_rag_instance``.

        Delegates the actual build+cache work to ``_get_rag_instance`` via a
        worker thread (``asyncio.to_thread``), so this coroutine's own event
        loop is never blocked while Neo4j/Postgres/Qdrant handshake for a
        brand-new collection. Sharing ``_get_rag_instance``'s per-collection
        lock this way (instead of a separate lock/code path here) is what
        guarantees the sync and async entry points can never race each other,
        or build two different dedicated loops for the same collection_name.
        """
        self._evict_if_stale(collection_name)
        if collection_name in self._rag_instances:
            return self._rag_instances[collection_name]
        return await asyncio.to_thread(self._get_rag_instance, collection_name)

    # ------------------------------------------------------------------
    # VectorStoreInterface implementation
    # ------------------------------------------------------------------

    def index_documents(
        self,
        collection_name: str,
        documents: List[Document],
        embedding_service=None,
        progress_callback=None,
    ) -> Optional[Dict]:
        """Index documents and return token/timing metrics dict, or None when skipped."""
        if not documents:
            return None

        logger.info(
            "Indexing %d documents into LightRAG workspace '%s'",
            len(documents),
            collection_name,
        )

        rag = self._get_rag_instance(collection_name)
        # Keep texts, source labels and ids aligned (skip empty-content docs).
        texts: List[str] = []
        file_paths: List[str] = []
        ids: List[str] = []
        for doc in documents:
            if not doc.page_content:
                continue
            texts.append(doc.page_content)
            file_paths.append(_source_label_from_metadata(doc.metadata or {}))
            ids.append(_lightrag_doc_id(doc))

        if not texts:
            logger.debug("No non-empty texts to index; skipping.")
            return None

        from tools.vector_stores.lightrag.token_accumulator import IndexingTokenAccumulator
        from tools.vector_stores.lightrag.adapters import (
            set_active_accumulator,
            reset_active_accumulator,
        )
        from tools.vector_stores.lightrag.entity_name_normalization import (
            EntityNameVariantCollector,
            reset_active_variant_collector,
            set_active_variant_collector,
        )

        accumulator = IndexingTokenAccumulator()
        variant_collector = EntityNameVariantCollector()
        ctx_token = set_active_accumulator(accumulator)
        variant_token = set_active_variant_collector(variant_collector)
        t_start = time.perf_counter()
        try:
            self._run_on_collection_loop(
                collection_name,
                _ainsert_with_progress(rag, texts, progress_callback, file_paths=file_paths, ids=ids),
            )
        finally:
            reset_active_variant_collector(variant_token)
            reset_active_accumulator(ctx_token)
            # Drain last: the pipeline coroutine is complete, so no further
            # mentions can be recorded. Best-effort persistence.
            _persist_variant_counts(collection_name, variant_collector)

        duration = time.perf_counter() - t_start
        totals = accumulator.totals()
        totals["duration_seconds"] = round(duration, 3)

        logger.info(
            "Successfully indexed %d texts into workspace '%s' in %.1fs "
            "(LLM %d tokens: %d input + %d output, %d calls; embeddings %d tokens, %d calls)",
            len(texts),
            collection_name,
            duration,
            totals["total_tokens"],
            totals["prompt_tokens"],
            totals["completion_tokens"],
            totals["llm_calls"],
            totals["embedding_tokens"],
            totals["embedding_calls"],
        )
        return totals

    def enqueue_documents(
        self,
        collection_name: str,
        documents: List[Document],
        embedding_service=None,
    ) -> Dict[int, List[str]]:
        """Enqueue documents for LATER processing — see ``process_enqueued_documents``.

        Fast: only ``apipeline_enqueue_documents`` (chunking metadata, dedup
        checks), no LLM calls.

        Returns ``{resource_id: [doc_id, ...]}`` for the enqueued documents
        (read from the ``resource_id`` metadata every ``Document`` already
        carries — see ``silo_service.index_resource``), so the caller can pass
        it straight to ``process_enqueued_documents`` for per-resource
        progress once it drains the batch.
        """
        if not documents:
            return {}

        rag = self._get_rag_instance(collection_name)
        texts: List[str] = []
        file_paths: List[str] = []
        ids: List[str] = []
        doc_ids_by_resource: Dict[int, List[str]] = {}
        for doc in documents:
            if not doc.page_content:
                continue
            doc_id = _lightrag_doc_id(doc)
            texts.append(doc.page_content)
            file_paths.append(_source_label_from_metadata(doc.metadata or {}))
            ids.append(doc_id)
            resource_id = (doc.metadata or {}).get("resource_id")
            if resource_id is not None:
                doc_ids_by_resource.setdefault(resource_id, []).append(doc_id)

        if not texts:
            logger.debug("No non-empty texts to enqueue; skipping.")
            return {}

        logger.info(
            "Enqueuing %d documents into LightRAG workspace '%s' (%d resource(s))",
            len(texts), collection_name, len(doc_ids_by_resource),
        )
        self._run_on_collection_loop(
            collection_name,
            _aenqueue(rag, texts, file_paths=file_paths, ids=ids),
        )
        return doc_ids_by_resource

    def process_enqueued_documents(
        self,
        collection_name: str,
        doc_ids_by_resource: Dict[int, List[str]],
        progress_callback=None,
        should_cancel=None,
        retry_failed=False,
        feed=None,
        window: int = 3,
    ) -> Dict:
        """Process everything currently enqueued for *collection_name* in ONE run.

        See ``_aprocess_enqueued_with_progress`` for why this — instead of one
        ``enqueue_documents`` + full process cycle per resource — is what lets
        ``MAX_PARALLEL_INSERT``/``MAX_ASYNC_LLM`` actually reach their
        configured concurrency across resources, not just within one.

        ``progress_callback(resource_id, done, total)`` is called per resource
        as the batch drains.

        ``should_cancel()`` is polled every 0.5s alongside the progress poll;
        the first True flips LightRAG's own ``cancellation_requested`` flag
        (see ``_arequest_lightrag_cancellation``), which stops the pipeline
        taking new documents and fails the in-flight ones. Documents already
        processed stay indexed, and the run returns normally with whatever it
        completed — a cancel is not an error.

        ``retry_failed`` publishes a manual-retry request first, so pages left
        FAILED by an earlier run (cancelled, LLM timeout) are re-processed
        instead of being permanently stuck — see ``_arequest_failed_retry``.
        Only for an explicit resume: one request buys one retry per document.

        ``feed``/``window`` turn this into a sliding window: instead of
        enqueueing every resource up front, the caller supplies the next one on
        demand and ``window`` of them stay in flight. That keeps the
        concurrency pool full (no batch barrier) and is what lets a 'cancel'
        stop cleanly — see ``_feed``.

        Token/cost accounting is aggregated across the WHOLE batch (returned
        under the ``"_usage"`` key) — unlike ``index_documents``, this cannot
        attribute tokens to a single resource, because up to
        ``MAX_ASYNC_LLM`` resources' chunks are extracted concurrently by the
        same LightRAG pipeline run. Callers that log per-resource
        ``indexing_metric`` rows should log one row for the whole batch here
        instead of one per resource.

        Returns ``{resource_id: {"processed": N, "failed": N, "total": N}, ...,
        "_usage": {...}}``.
        """
        # With a feeder, doc_ids_by_resource is empty on entry by design — the
        # feeder fills it as it enqueues. Only bail out when there is neither
        # pre-enqueued work nor a feeder to supply any.
        if not doc_ids_by_resource and feed is None:
            return {"_usage": {}}

        rag = self._get_rag_instance(collection_name)

        from tools.vector_stores.lightrag.token_accumulator import IndexingTokenAccumulator
        from tools.vector_stores.lightrag.adapters import (
            set_active_accumulator,
            reset_active_accumulator,
        )
        from tools.vector_stores.lightrag.entity_name_normalization import (
            EntityNameVariantCollector,
            reset_active_variant_collector,
            set_active_variant_collector,
        )

        logger.info(
            "Processing documents in LightRAG workspace '%s' "
            "(%d resource(s) pre-enqueued, %d doc(s); feeder=%s window=%d)",
            collection_name, len(doc_ids_by_resource),
            sum(len(ids) for ids in doc_ids_by_resource.values()),
            feed is not None, window,
        )

        accumulator = IndexingTokenAccumulator()
        variant_collector = EntityNameVariantCollector()
        ctx_token = set_active_accumulator(accumulator)
        variant_token = set_active_variant_collector(variant_collector)
        t_start = time.perf_counter()
        try:
            result = self._run_on_collection_loop(
                collection_name,
                _aprocess_enqueued_with_progress(
                    rag, doc_ids_by_resource, progress_callback,
                    should_cancel=should_cancel, retry_failed=retry_failed,
                    feed=feed, window=window,
                ),
            )
        finally:
            reset_active_variant_collector(variant_token)
            reset_active_accumulator(ctx_token)
            # Drain last (see index_documents); a cancelled run persists the
            # mentions it already produced — they are incremental counts.
            _persist_variant_counts(collection_name, variant_collector)

        duration = time.perf_counter() - t_start
        usage = accumulator.totals()
        usage["duration_seconds"] = round(duration, 3)
        result["_usage"] = usage

        logger.info(
            "Processed enqueued batch in workspace '%s' in %.1fs "
            "(LLM %d tokens: %d input + %d output, %d calls; embeddings %d tokens, %d calls)",
            collection_name, duration, usage["total_tokens"], usage["prompt_tokens"],
            usage["completion_tokens"], usage["llm_calls"],
            usage["embedding_tokens"], usage["embedding_calls"],
        )
        return result

    def has_legacy_documents(self, collection_name: str, resource_id: int, file_name: str) -> bool:
        """True if the file's graph docs have a legacy shape that ``delete_resource_document`` would miss.

        Legacy per-page PDF docs ``res{N}-p{P}``, or legacy non-PDF docs ``doc-<hash>`` whose
        ``file_path`` is the file's label (same helper as the indexer, so they cannot drift; plain
        equality, so ``%``/``_`` in a name are safe). Positive evidence only: a file whose doc is
        already gone is not legacy (a retry after a crash still completes).
        """
        from sqlalchemy import text  # noqa: WPS433

        with self.db.engine.connect() as conn:
            return conn.execute(
                text(
                    "SELECT 1 FROM lightrag_doc_status WHERE workspace = :ws AND "
                    "(id LIKE :page_prefix OR (id LIKE 'doc-%' AND file_path = :label)) LIMIT 1"
                ),
                {
                    "ws": collection_name,
                    "page_prefix": f"res{int(resource_id)}-p%",
                    "label": _source_label_from_metadata({"name": file_name}),
                },
            ).first() is not None

    def delete_resource_document(self, collection_name: str, resource_id: int) -> str:
        """Delete LightRAG document ``res{resource_id}`` from *collection_name*'s workspace.

        ONLY the single-file delete calls this. The caller holds
        ``silo_indexing_lock``, which covers resource upload/index/resume/
        reindex and the single-file delete; media-chunk and multi-content
        indexing do NOT take it (known gap). Every other delete path goes
        through the no-op ``delete_documents`` and leaves the graph alone.
        Returns ``DeletionResult.status``
        (``success | not_found | not_allowed | fail``). Exceptions propagate
        (the caller treats them as failure), including ``TimeoutError`` once the delete
        body exceeds ``LIGHTRAG_DOC_DELETE_TIMEOUT_S``; a retry is idempotent.
        """
        doc_id = f"res{int(resource_id)}"
        rag = self._get_rag_instance(collection_name)
        t_start = time.perf_counter()

        # Timeout lives inside the coroutine so cancellation runs on the
        # collection loop and completes before this method returns.
        # ponytail: wait_for bounds the delete body only. If the library's
        # finally hands off to a pending-ingress drain (another in-process
        # writer on this workspace), that drain runs uncancelled and this call
        # waits for it; a hung socket in the cancellation cleanup can also
        # outlive the timeout. Upgrade path: lock-gate media/multi-content
        # writers. Do NOT add an outer .run(timeout=...): it would release
        # silo_indexing_lock while the loop is still writing.
        async def _delete():
            return await asyncio.wait_for(
                # Also drop its LLM-cache entries: they hold the deleted file's text.
                rag.adelete_by_doc_id(doc_id, delete_llm_cache=True),
                timeout=LIGHTRAG_DOC_DELETE_TIMEOUT_S,
            )

        result = self._run_on_collection_loop(collection_name, _delete())
        log = logger.warning if result.status in ("not_allowed", "fail") else logger.info
        log(
            "LightRAG delete of '%s' in workspace '%s': status=%s status_code=%s (%.1fs)",
            doc_id, collection_name, result.status, result.status_code, time.perf_counter() - t_start,
        )
        return result.status

    def delete_documents(
        self,
        collection_name: str,
        ids,
        embedding_service=None,
    ) -> None:
        # ponytail: no-op by design. Generic per-filter graph delete is
        # intentionally not supported: out-of-scope callers run without the
        # cross-worker silo lock. The single-file delete uses
        # delete_resource_document(); whole-silo purge uses delete_collection().
        logger.warning(
            "LightRAGStore.delete_documents is a no-op (graph data is not "
            "removed by filter/id deletes); data retained for workspace '%s'. "
            "Use the single-file delete or delete the whole silo to purge.",
            collection_name,
        )

    def delete_documents_excluding(
        self,
        collection_name: str,
        filter_metadata: Dict[str, Any],
        exclude: Dict[str, Any],
        embedding_service=None,
    ) -> None:
        # ponytail: no-op — LightRAG deletes by doc_id, not metadata filter, so
        # it can't run the index-then-swap stale-chunk purge. Reindex for
        # LightRAG is a known gap: stale chunks are not purged, and LightRAG's
        # name/id dedup rejects re-enqueuing res{N}. Follow-up.
        logger.warning(
            "LightRAGStore.delete_documents_excluding is a no-op (metadata-filter "
            "deletion unsupported); stale chunks not purged for workspace '%s'.",
            collection_name,
        )

    def delete_collection(
        self,
        collection_name: str,
        embedding_service=None,
    ) -> None:
        """Wipe every LightRAG row of *collection_name* and release its cached instance.

        Lenient: never raises; failures are logged at ERROR per step. Use
        wipe_workspace when the caller must know.
        """
        logger.info("Deleting LightRAG workspace '%s'", collection_name)
        self._wipe_steps(collection_name)
        # Now drop the cached instance and tear down its dedicated loop/thread
        # (unchanged behaviour: only the strict wipe below keeps the instance).
        self._rag_instances.pop(collection_name, None)
        # Keep _init_locks: popping it while a concurrent builder holds the lock lets a
        # fresh build race the wipe (deleted silo resurrected). The lock dict is bounded
        # by silo count, so not popping costs nothing.
        if self._fingerprint is not None:
            _SHARED_RUNTIME.fingerprints.pop(collection_name, None)
        collection_loop = self._collection_loops.pop(collection_name, None)
        if collection_loop is not None:
            collection_loop.close()

    def wipe_workspace(self, collection_name: str) -> None:
        """Strict wipe of every LightRAG row of *collection_name* (Neo4j, vectors,
        PostgreSQL). Workspace-scoped; only for callers holding ``silo_indexing_lock``.
        The cached instance is kept (the workspace is reused right after).

        Raises before touching anything if the rag cannot be built (e.g.
        ServiceRetiredError for a retired LLM role; a retired embedding service does
        not raise at build time); raises RuntimeError naming the failed steps if any
        step failed (the others still ran).
        """
        # rebuilding_vector_storage=True: if a previous wipe failed after the
        # vector step, the silo has a graph but no vectors and 1.5.8's
        # initialize-time coverage check would refuse to open it — the wipe
        # could then never be retried.
        self._get_rag_instance(collection_name, rebuilding_vector_storage=True)
        failed = self._wipe_steps(collection_name)
        if failed:
            raise RuntimeError(
                f"LightRAG wipe of '{collection_name}' failed at: {', '.join(failed)}"
            )

    def _wipe_steps(self, collection_name: str) -> List[str]:
        """Run every cleanup step; return failed step names.

        LightRAG has no "drop workspace" API, so each backend is reached directly.
        The vector step reuses the rag (and dedicated loop) cached for this collection.
        It runs first: a transient Qdrant error happens before anything destructive
        in the other stores.
        """
        t0 = time.monotonic()
        failed: List[str] = []
        for step, fn in (
            ("vector", self._cleanup_vector_storage),
            ("neo4j", self._cleanup_neo4j),
            ("postgres", self._cleanup_postgres),
        ):
            try:
                fn(collection_name)
            except Exception:
                logger.error(
                    "LightRAG wipe of workspace '%s': step %s failed",
                    collection_name, step, exc_info=True,
                )
                failed.append(step)
        logger.info(
            "LightRAG wipe of workspace '%s': failed steps: %s (%.1fs)",
            collection_name, ", ".join(failed) or "none", time.monotonic() - t0,
        )
        return failed

    # -- Backend-specific cleanup helpers (raise on failure) ---------------

    def _cleanup_neo4j(self, collection_name: str) -> None:
        """Delete all Neo4j nodes/edges labelled *collection_name*, in batches."""
        if not re.fullmatch(r"silo_\d+", collection_name):
            raise ValueError(f"Refusing Neo4j wipe of unexpected workspace {collection_name!r}")
        import config  # noqa: WPS433

        uri = getattr(config, "NEO4J_URI", None)
        password = getattr(config, "NEO4J_PASSWORD", None)
        username = getattr(config, "NEO4J_USERNAME", None) or "neo4j"
        if not uri or not password:
            raise RuntimeError("Neo4j is not configured")

        from neo4j import GraphDatabase, Query  # noqa: WPS433

        driver = GraphDatabase.driver(uri, auth=(username, password))
        try:
            # LightRAG stores the workspace as a node *label*, not a property.
            # CALL IN TRANSACTIONS needs an implicit (autocommit) transaction:
            # session.run, not execute_write.
            with driver.session() as session:
                # ponytail: `CALL { WITH n ... }` is deprecated since 5.23 (notice only);
                # switch to `CALL (n)` when the minimum supported Neo4j is >= 5.23.
                # Timeout: a partial batch delete is idempotent on retry.
                session.run(
                    Query(
                        f"MATCH (n:`{collection_name}`) CALL {{ WITH n DETACH DELETE n }} "
                        f"IN TRANSACTIONS OF {_NEO4J_DELETE_BATCH_ROWS} ROWS",
                        timeout=LIGHTRAG_DOC_DELETE_TIMEOUT_S,
                    )
                ).consume()
                # LightRAG also creates a fulltext and a range index per
                # workspace label; deleting the nodes leaves them behind.
                index_names = [
                    rec["name"]
                    for rec in session.run(
                        "SHOW INDEXES YIELD name, labelsOrTypes "
                        "WHERE labelsOrTypes = [$label] RETURN name",
                        label=collection_name,
                    )
                ]
                for name in index_names:
                    session.run(f"DROP INDEX `{name}` IF EXISTS").consume()
        finally:
            driver.close()
        logger.info("Cleaned up Neo4j data for workspace '%s'", collection_name)

    def _cleanup_vector_storage(self, collection_name: str) -> None:
        """Drop this workspace's vectors from LightRAG's vector storage (Qdrant or PGVector).

        Qdrant: LightRAG partitions ONE physical collection per data kind
        (entities/relationships/chunks) across every workspace via a
        ``workspace_id`` payload field on each point (see
        ``lightrag.kg.qdrant_impl``). PGVector: tables are model-suffixed
        (``lightrag_vdb_*_{suffix}``) and rows carry a ``workspace`` column,
        so deleting by the base table name misses them.

        Uses each vector storage's own ``drop()`` (the library's native,
        workspace-scoped wipe) instead of guessing table/collection names.
        Raises once all three were attempted if any failed.
        """
        rag = self._get_rag_instance(collection_name)
        vdbs = (
            ("entities", rag.entities_vdb),
            ("relationships", rag.relationships_vdb),
            ("chunks", rag.chunks_vdb),
        )

        async def _drop_all() -> List[str]:
            failed = []
            for name, vdb in vdbs:
                try:
                    # Timeout inside the coroutine: the caller holds silo_indexing_lock,
                    # which must not be released while the loop is still writing.
                    # ponytail: for Qdrant the real bound is httpx's per-call default
                    # (~5 s), not LIGHTRAG_DOC_DELETE_TIMEOUT_S; wait_for only bounds the
                    # lock wait. A client-side timeout on a huge workspace is retry-safe.
                    result = await asyncio.wait_for(
                        vdb.drop(), timeout=LIGHTRAG_DOC_DELETE_TIMEOUT_S
                    )
                    ok = result.get("status") == "success"
                    message = result.get("message")
                except Exception as exc:
                    ok = False
                    message = repr(exc)
                if not ok:
                    failed.append(name)
                    logger.error(
                        "%s vector drop of %s for workspace '%s' failed: %s",
                        self.lightrag_vector_db_type, name, collection_name, message,
                    )
            return failed

        failed = self._run_on_collection_loop(collection_name, _drop_all())
        if failed:
            raise RuntimeError(f"vector drop failed for: {', '.join(failed)}")
        logger.info(
            "Cleaned up %s vector storage for workspace '%s'",
            self.lightrag_vector_db_type, collection_name,
        )

    def _cleanup_postgres(self, collection_name: str) -> None:
        """Remove KV / doc-status rows scoped to *collection_name*; raises if a table failed.

        Vector rows are dropped beforehand by ``_cleanup_vector_storage``
        through the library's ``drop()``; the base-name ``lightrag_vdb_*``
        deletes below are harmless leftovers that normally hit "table absent".

        ``self.db`` is ``db.database.Database`` — a thin wrapper exposing only
        ``.engine``/``._async_engine`` (see its docstring: "no module-level
        Session"), never a SQLAlchemy Session/Connection. It has no
        ``execute``/``commit``, so every call here used to raise
        ``AttributeError`` on ``self.db.commit()`` — silently, from the outer
        except below (a WARNING log, easy to miss) — meaning this method has
        never actually deleted a single Postgres row: every LightRAG repo ever
        deleted left its KV/doc-status/entity/relation rows behind forever.
        Use ``self.db.engine`` directly instead.
        """
        # LightRAG's Postgres backend names its tables ``LIGHTRAG_*`` (see
        # NAMESPACE_TABLE_MAP), not ``kv_store_*``. It creates them with
        # unquoted DDL, so Postgres folds the identifiers to lower case —
        # we must delete using the lower-cased names (a quoted upper-case
        # name would not match). Tables that do not exist yet (42P01) are skipped.
        from sqlalchemy import text  # noqa: WPS433
        from lightrag.kg.postgres_impl import NAMESPACE_TABLE_MAP  # noqa: WPS433

        tables = {t.lower() for t in NAMESPACE_TABLE_MAP.values()}
        deleted = {}
        failed = []
        for table in tables:
            try:
                with self.db.engine.begin() as conn:
                    # Bound the time silo_indexing_lock is held (57014 = failed table).
                    conn.execute(text(
                        f"SET LOCAL statement_timeout = {int(LIGHTRAG_DOC_DELETE_TIMEOUT_S * 1000)}"
                    ))
                    result = conn.execute(
                        text(f'DELETE FROM {table} WHERE workspace = :ws'),
                        {"ws": collection_name},
                    )
                    if result.rowcount:
                        deleted[table] = result.rowcount
            except Exception as exc:
                orig = getattr(exc, "orig", None)
                sqlstate = getattr(orig, "pgcode", None) or getattr(orig, "sqlstate", None)
                if sqlstate == "42P01":
                    logger.debug(
                        "table %s absent, skipped for workspace %s", table, collection_name
                    )
                else:
                    failed.append(table)
                    logger.error(
                        "PostgreSQL cleanup of table %s for workspace '%s' failed: %s",
                        table, collection_name, exc,
                    )
        if failed:
            raise RuntimeError(f"PostgreSQL cleanup failed for tables: {', '.join(sorted(failed))}")
        logger.info(
            "Cleaned up PostgreSQL data for workspace '%s': %s",
            collection_name, deleted or "nothing to delete",
        )

    # Defensive ceiling on TOTAL rows scanned per call — not a ranking cut
    # (there is none here), just a circuit breaker against a pathologically
    # generic term matching most of the corpus. Far above chunk_top_k=30,
    # which is the limit this method exists to route around.
    _COVERAGE_QUERY_ROW_CAP = 2000

    # Separable Spanish prefixes DOMUSA's manuals hyphenate inconsistently
    # ("anti-hielo" in most install manuals, "antihielo" in DSAT000008) —
    # a plain substring match doesn't bridge that gap since the hyphen sits
    # inside the term itself. Kept short and explicit, not a synonym
    # dictionary: this only makes the hyphen *optional* right after a known
    # prefix, it never invents alternate spellings. See _coverage_term_pattern.
    _SEPARABLE_PREFIXES = ("anti", "auto", "contra", "no", "pre", "re", "semi", "sub")

    @classmethod
    def _coverage_term_pattern(cls, term: str) -> str:
        """Build a Postgres ERE pattern for one literal coverage-search term.

        - Anchored at a word start (``\\m``) but not at a word end, so a
          plural/suffix continuation still matches ("biomasa" -> "biomasas")
          — only accidental *mid-word* hits are excluded (bug found live:
          "RITE" matching inside French "SECURITE" via plain ILIKE).
        - The term is regex-escaped first, since it is free text from the
          caller/LLM, not a hand-written pattern.
        - If the term starts with one of _SEPARABLE_PREFIXES, the join
          becomes an optional hyphen, so "antihielo" also finds "anti-hielo"
          and vice versa — without touching `content` at all (no corpus-wide
          transform, no extra per-row cost beyond the regex match itself). An
          already-hyphenated term ("anti-hielo") is normalized the same way,
          so both spellings of the caller's own term produce one pattern.
        """
        for prefix in cls._SEPARABLE_PREFIXES:
            if term.lower().startswith(prefix) and len(term) > len(prefix):
                rest = term[len(prefix):].removeprefix("-")
                if rest:
                    return r"\m" + re.escape(term[: len(prefix)]) + "-?" + re.escape(rest)
        # Spaces and hyphens inside the term match any run of spaces, hyphens and
        # line breaks: PDFs wrap lines mid-term ("EN 303-" / "5"), and the chunk
        # keeps the newline. Joined with "+", not "*", so tokens stay separate.
        tokens = [t for t in re.split(r"[\s\-]+", term) if t]
        if not tokens:  # only separators: an empty pattern would match every chunk
            return r"\m" + re.escape(term)
        return r"\m" + r"[\s-]+".join(re.escape(t) for t in tokens)

    def find_chunks_mentioning(
        self, collection_name: str, term: Optional[Union[str, List[str]]],
        doc_filter: Optional[Union[str, int, List[Union[str, int]]]] = None,
    ) -> tuple[dict[str, list[tuple[str, str, Optional[int], str]]], bool]:
        """Every document whose chunks literally contain *term* — no chunk_top_k,
        no similarity ranking. See _group_chunk_rows for the per-document cap.

        doc_filter: one resource_id, or a list of them, to scope the search —
        used for "list all X in manual Y" questions (e.g. G07). A list matches
        an ambiguous name that resolved to several real documents (e.g. a
        product family) — every one of them is searched, not just the first.

        term: omit (None) to return EVERY chunk of *doc_filter* unfiltered —
        requires doc_filter, since without a term there is nothing else to
        scope the query. Used when there is no single literal thing to search
        for ("list every parameter in manual Z"). A list ORs several literal
        variants together (e.g. the caller's term plus graph-entity spelling
        variants) — same document, same page, could use any of them verbatim.

        Matching is accent-insensitive (Postgres `unaccent`) so "anodo" finds
        "ánodo", and anchored at a word start (see _coverage_term_pattern) so
        a short term can't hide inside an unrelated longer word — still
        literal text matching, not fuzzy/semantic.

        Returns (grouped, cap_hit) — cap_hit is True when the defensive row cap
        was reached, meaning results may have been silently truncated.
        """
        from sqlalchemy import text  # noqa: WPS433

        if term is None and doc_filter is None:
            raise ValueError("find_chunks_mentioning needs term, doc_filter, or both")

        doc_ids = [doc_filter] if doc_filter is not None and not isinstance(doc_filter, list) else doc_filter
        terms = [term] if term is not None and not isinstance(term, list) else term

        sql = "SELECT full_doc_id, file_path, content, id FROM lightrag_doc_chunks WHERE workspace = :ws"
        params: dict = {"ws": collection_name}
        if terms:
            term_clauses = []
            for i, one_term in enumerate(terms):
                key = f"term_pattern_{i}"
                term_clauses.append(f"unaccent(content) ~* unaccent(:{key})")
                params[key] = self._coverage_term_pattern(one_term)
            sql += " AND (" + " OR ".join(term_clauses) + ")"
        if doc_ids:
            doc_clauses = []
            for i, doc_id in enumerate(doc_ids):
                exact_key, pattern_key = f"doc_exact_{i}", f"doc_pattern_{i}"
                doc_clauses.append(f"(full_doc_id = :{exact_key} OR full_doc_id LIKE :{pattern_key})")
                params[exact_key] = f"res{doc_id}"
                params[pattern_key] = f"res{doc_id}-p%"
            sql += " AND (" + " OR ".join(doc_clauses) + ")"
        sql += f" ORDER BY full_doc_id, chunk_order_index LIMIT {self._COVERAGE_QUERY_ROW_CAP}"

        with self.db.engine.connect() as conn:
            rows = conn.execute(text(sql), params).fetchall()
        cap_hit = len(rows) >= self._COVERAGE_QUERY_ROW_CAP
        if cap_hit:
            logger.warning(
                "find_chunks_mentioning: row cap (%d) hit for term=%r in collection=%r — "
                "results may be truncated",
                self._COVERAGE_QUERY_ROW_CAP, term, collection_name,
            )
        # No term: the whole document. A term across the corpus: the first matches already
        # answer "does it appear here". A term inside one manual: the places matter.
        per_doc_cap = (
            self._COVERAGE_QUERY_ROW_CAP if term is None else (15 if doc_ids else 3)
        )
        return _group_chunk_rows([(r[0], r[1], r[2], r[3]) for r in rows], per_doc_cap=per_doc_cap), cap_hit

    def terms_present_literally(self, collection_name: str, terms: List[str]) -> List[str]:
        """Which of *terms* are an accent-insensitive literal substring of at
        least one indexed chunk — filters out graph-entity names that are
        LLM-paraphrased labels, not verbatim page text (confirmed live: an
        entity like "Unidad exterior Dual Climatización" existed in the graph
        for a document whose actual content never says "Dual Clima" at all).
        One small EXISTS-style query per term — the candidate list is always
        a handful of graph matches, not worth a fancier single-query version.
        """
        from sqlalchemy import text  # noqa: WPS433

        if not terms:
            return []

        sql = (
            "SELECT 1 FROM lightrag_doc_chunks WHERE workspace = :ws "
            "AND unaccent(content) ILIKE unaccent(:pattern) LIMIT 1"
        )
        present = []
        with self.db.engine.connect() as conn:
            for term in terms:
                row = conn.execute(text(sql), {"ws": collection_name, "pattern": f"%{term}%"}).fetchone()
                if row is not None:
                    present.append(term)
        return present

    # ------------------------------------------------------------------

    def search_similar_documents(
        self,
        collection_name: str,
        query: str,
        embedding_service=None,
        filter_metadata: Optional[Dict[str, Any]] = None,
        k: int = 5,
        search_type: str = "similarity",
        score_threshold: Optional[float] = None,
        fetch_k: Optional[int] = None,
        lambda_mult: Optional[float] = None,
    ) -> List[Document]:
        from lightrag.base import QueryParam  # noqa: WPS433

        if filter_metadata:
            logger.debug(
                "LightRAGStore does not support filter_metadata; ignoring."
            )
        if score_threshold is not None:
            logger.debug(
                "LightRAGStore does not support score_threshold; ignoring."
            )
        if fetch_k is not None:
            logger.debug(
                "LightRAGStore does not support fetch_k; ignoring."
            )
        if lambda_mult is not None:
            logger.debug(
                "LightRAGStore does not support lambda_mult; ignoring."
            )

        mode = _resolve_query_mode(search_type)

        if mode == "bypass":
            return []

        rag = self._get_rag_instance(collection_name)
        param = QueryParam(mode=mode, top_k=k)

        response = self._run_on_collection_loop(collection_name, rag.aquery(query, param=param))
        return _wrap_response(response, mode)

    def get_retriever(
        self,
        collection_name: str,
        embedding_service=None,
        search_params: Optional[Dict[str, Any]] = None,
        use_async: bool = False,
        search_type: str = "similarity",
        **kwargs,
    ):
        search_params = search_params or {}

        # Allow callers to override the LightRAG query mode directly.
        mode = search_params.pop("lightrag_query_mode", None) or _resolve_query_mode(
            search_type
        )
        top_k = search_params.get("k", 5)

        return LightRAGRetriever(
            store=self,
            collection_name=collection_name,
            query_mode=mode,
            top_k=top_k,
            chunk_top_k=search_params.get("lightrag_chunk_top_k"),
            max_total_tokens=search_params.get("lightrag_max_total_tokens"),
        )

    async def aretrieve_graph_context(
        self,
        collection_name: str,
        query: str,
        mode: str,
        top_k: int,
    ) -> dict:
        """Async: call aquery_llm with only_need_context=True and return normalized graph data.

        Dispatches aquery_llm onto this collection's dedicated loop (see
        _arun_on_collection_loop / _CollectionEventLoop) — the same loop Neo4j
        was initialised on — avoiding "Future attached to a different loop"
        errors. Unlike _get_relevant_documents, does NOT discard the result when the LLM
        context string is empty, so entities/chunks are returned even when LightRAG
        finds no strong keyword match.
        """
        from lightrag.base import QueryParam  # noqa: WPS433

        try:
            rag = await self._aget_rag_instance(collection_name)
            param = QueryParam(mode=mode, top_k=top_k, only_need_context=True)
            response = await self._arun_on_collection_loop(
                collection_name, rag.aquery_llm(query, param=param)
            )
        except Exception as exc:
            self._record_retrieval_failure(collection_name, exc)
            raise
        self._record_retrieval_success(collection_name)

        if isinstance(response, dict):
            raw_data = response
        else:
            raw_data = getattr(response, "raw_data", None) or {}

        # Presentation map: canonical node name → most-mentioned raw spelling
        # (DB read off the loop). Unknown names fall back to the canonical key.
        name_map = await _abest_variant_names(
            collection_name, _collect_graph_names(raw_data)
        )
        return _normalize_lightrag_graph(raw_data, name_map)

    def collection_exists(self, collection_name: str) -> bool:
        try:
            rag = self._get_rag_instance(collection_name)
            # If we can instantiate and initialise without error the workspace
            # is valid.  We cannot cheaply check for document count without a
            # backend-specific query — treat a successfully initialised
            # instance as "exists".
            return rag is not None
        except Exception as exc:
            logger.debug(
                "LightRAG collection_exists check failed for '%s': %s",
                collection_name,
                exc,
            )
            return False

    def count_documents(
        self,
        collection_name: str,
        filter_metadata: Optional[Dict[str, Any]] = None,
        min_content_length: Optional[int] = None,
        max_content_length: Optional[int] = None,
    ) -> int:
        if filter_metadata:
            logger.debug("LightRAGStore.count_documents ignores filter_metadata.")
        if min_content_length is not None or max_content_length is not None:
            logger.debug(
                "LightRAGStore.count_documents ignores content-length filters."
            )

        # Query LightRAG's doc-status table for this workspace. The Postgres
        # backend names it ``LIGHTRAG_DOC_STATUS`` via unquoted DDL, so the
        # real (lower-cased) table is ``lightrag_doc_status``.
        try:
            from sqlalchemy import text  # noqa: WPS433

            # self.db is db.database.Database — it exposes only .engine, not
            # .execute (see _cleanup_postgres's docstring on this same
            # mistake): this used to raise AttributeError on every call,
            # silently swallowed by the except below, so this always
            # returned 0 — masked further by count_docs_in_silo's own
            # fallback, which itself only credits per-resource metric rows
            # and misses batch-indexed ones (resource_id IS NULL).
            with self.db.engine.begin() as conn:
                result = conn.execute(
                    text(
                        'SELECT COUNT(*) FROM lightrag_doc_status WHERE workspace = :ws'
                    ),
                    {"ws": collection_name},
                )
                row = result.scalar()
            return int(row) if row else 0
        except Exception as exc:
            logger.debug(
                "LightRAG count_documents failed for '%s': %s",
                collection_name,
                exc,
            )
            return 0

    def update_documents_metadata(
        self,
        collection_name: str,
        filter_metadata: Dict[str, Any],
        metadata_updates: Dict[str, Any],
        replace: bool = False,
    ) -> int:
        logger.warning(
            "LightRAGStore does not support metadata updates. "
            "Re-index documents to apply changes."
        )
        return 0

    def get_distinct_metadata_values(
        self,
        collection_name: str,
        field: str,
        prefix: Optional[str] = None,
        limit: int = 100,
        filter_metadata: Optional[Dict[str, Any]] = None,
        contains: Optional[str] = None,
        after: Optional[str] = None,
        raise_errors: bool = False,
    ) -> List[str]:
        logger.debug(
            "LightRAGStore does not support get_distinct_metadata_values; "
            "returning empty list."
        )
        return []
