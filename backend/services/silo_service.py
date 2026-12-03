from typing import Optional, List, Dict, Any, Tuple, Union
from fastapi import HTTPException, status
import config
import functools
import math
import os
import re
from contextlib import ExitStack, contextmanager
import uuid
from models.media import Media
from models.silo import Silo
from models.resource import Resource, RESOURCE_STATUS_ERROR, RESOURCE_STATUS_INDEXED
from models.embedding_service import EmbeddingService
from models.ai_service import AIService
from models.output_parser import OutputParser
from db.database import SessionLocal
from db.database import db as db_obj
from sqlalchemy import func, select
from sqlalchemy.orm import Session, object_session
from utils.logger import get_logger
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tools.document_loaders import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_PDF_LOADER,
    IndexingConfig,
    InvalidIndexingConfigError,
    normalize_pdf_loader_options,
    pdf_loader_catalog,
    validate_chunking,
)
from tools.vector_store_factory import VectorStoreFactory
from tools.vector_stores.vector_store_interface import VectorStoreInterface
from models.indexing_metric import IndexingMetric
from models.silo import SiloType
from services.output_parser_service import OutputParserService
from langchain_core.vectorstores.base import VectorStoreRetriever
from utils.error_handlers import (
    handle_database_errors, NotFoundError, ValidationError,
    validate_required_fields
)
from utils.vector_db_immutability import assert_vector_db_type_immutable, assert_embedding_service_immutable
from schemas.silo_schemas import SiloListItemSchema, SiloDetailSchema, CreateUpdateSiloSchema
from schemas.indexing_schemas import IndexingOptionsSchema
from repositories.silo_repository import SiloRepository
from services.folder_service import FolderService
from services.service_health_service import ServiceHealthService
from services.service_lifecycle_service import ServiceLifecycleService
from utils.provider_errors import classify_provider_error
from utils.service_lifecycle import (
    SERVICE_KIND_AI,
    SERVICE_KIND_EMBEDDING,
    RetiredServiceAssignmentError,
    ServiceRetiredError,
    ensure_assignable,
    ensure_service_active,
    service_call_context,
)

REPO_BASE_FOLDER = os.path.abspath(os.getenv("REPO_BASE_FOLDER"))
COLLECTION_PREFIX = 'silo_'
DEFAULT_SEARCH_LIMIT = 100
MAX_SEARCH_LIMIT = 200
LIGHTRAG_VECTOR_DB_TYPES = ('PGVECTOR', 'QDRANT')
LIGHTRAG_SILO_BUSY_DETAIL = "This silo is busy (indexing or another delete is running). Please try again when it has finished."
LIGHTRAG_WIPE_FAILED_DETAIL = "Could not clear the knowledge graph. Please retry."
LIGHTRAG_UNSUPPORTED_DELETE_DETAIL = (
    "In a LightRAG silo this would not remove the content from the knowledge graph, so nothing was deleted. "
    "Delete the file from its repository, use 'Delete all files', or delete the silo."
)
LIGHTRAG_UNSUPPORTED_REINDEX_DETAIL = (
    "Reindexing a single file is not supported in a LightRAG silo: it would not replace the file's content in the "
    "knowledge graph. Delete the file and upload it again, or use 'Delete all files' and resume indexing."
)
LIGHTRAG_UNSUPPORTED_UPDATE_DETAIL = (
    "Updating document metadata in bulk is not supported in a LightRAG silo: it would not be reflected in the "
    "knowledge graph, so nothing was changed."
)

# LightRAG extraction output tokens per call (min, avg, max) for models measured on
# real indexing (indexing_metric, provider-reported). Others use the generic default.
# ponytail: hand-kept table; derive from indexing_metric history if it grows.
# gpt-6-luna, reasoning_effort=none, EXTRACTION calls only (merge is added below):
# min = 799/chunk (silo 60, 2 PDF, short answers); avg = 1,130 (silo 61, 33 PDF: 1,313 per
# chunk measured minus the merge share); max = 1,300 (dense pages, inferred).
_MEASURED_OUT_PER_CALL = {
    'gpt-6-luna': (800, 1130, 1300),
}

# Merge (description summary) calls per chunk grow with the corpus: cumulative ratio
# measured on silo 59 (136 PDF, 6,757 chunks, 10-11). It varies with how much documents
# repeat each other (33-PDF runs: 0.56-0.68 at 1,600 chunks vs 0.94 here), so this leans
# high. Flat past 6,500 chunks: not measured.
_MERGE_PER_CHUNK = ((0, 0.0), (500, 0.72), (1000, 0.93), (2000, 0.96), (3000, 1.01),
                    (5000, 1.08), (6500, 1.11))
# (input, output) tokens of one merge call, from silo 61 (gpt-6-luna, 1,089 merges).
_MERGE_CALL_TOKENS = (800, 270)
# Embedding: ~26 vectors per chunk (entities + relations + the chunk), each as long as the
# merged description it holds, which grows with the corpus: (chunks, tokens per vector)
# from silos 60 (27), 57/61 (79-94) and 59 (166).
_VECTORS_PER_CHUNK = 26
_TOKENS_PER_VECTOR = ((21, 27), (1600, 85), (6757, 166))


def _interp(points, x: float) -> float:
    """Piecewise-linear value of ``points`` ((x, y) pairs) at ``x``, flat outside the ends."""
    if x <= points[0][0]:
        return points[0][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return points[-1][1]


# Per-model (optimistic, pessimistic) tok/s of ONE hosted-API call (prompt +
# completion over latency). gpt-6-luna: 30 Domusa chunks, concurrency 6, 2026-11-09.
_MEASURED_CLOUD_TOK_PER_S = {
    'gpt-6-luna': (340.0, 215.0),
}

# Distinct metadata values are read straight from SQL — no embedding call and no
# similarity ranking — so this is an enumeration and can afford a much higher cap
# than a search. Callers use it to list what a silo holds for one target.
DEFAULT_METADATA_VALUES_LIMIT = 1000
MAX_METADATA_VALUES_LIMIT = 5000

# Per-chunk marker stamping each indexing run; lets reindex delete only stale chunks.
INDEX_BATCH_FIELD = 'index_batch'

class ResourceIndexingError(Exception):
    """Indexing a resource failed. The message is user-facing (stored on the resource)."""


def _ensure_embedding_active(embedding_service: Optional[EmbeddingService]) -> None:
    """Block embedding computation with a retired embedding service (AD-5).

    Only call this where text is embedded; delete/count/cleanup paths must keep working.
    """
    ensure_service_active(embedding_service, SERVICE_KIND_EMBEDDING)


class ResourceNotIndexableError(ResourceIndexingError, ValueError):
    """The resource has nothing that can be indexed (no text, no embedding service)."""


# Defaults for silos that do not override them (each silo stores its own, see IndexingConfig).
CHUNK_SIZE = DEFAULT_CHUNK_SIZE
CHUNK_OVERLAP = DEFAULT_CHUNK_OVERLAP

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# LightRAG 2026.05 role-specific model recommendations
#
# Per-role minimum specs based on the LightRAG release notes:
#   EXTRACT  — entity/relationship extraction. Mid-tier, non-reasoning.
#   QUERY    — final answer generation. Large, optionally reasoning.
#   KEYWORDS — query keyword extraction. Small, fast. Only context matters.
#   VLM      — vision-language for images/tables. MUST be multimodal.
# ---------------------------------------------------------------------------

_ROLE_MIN_SPECS = {
    'extract':  {'params_b': 30, 'context_kb': 32},
    'query':    {'params_b': 32, 'context_kb': 32},
    'keywords': {'params_b': None, 'context_kb': 8},
    'vlm':      {'params_b': None, 'context_kb': None},  # validated via vision flag
}

# Known model specs. Tuple is (context_kb, params_b, supports_vision).
# Numbers are conservative public estimates — when uncertain, the value
# is biased toward the lower bound so the warning errs on the safe side.
_MODEL_SPECS = {
    # OpenAI
    'gpt-4o':            (128, 200, True),
    'gpt-4o-mini':       (128, 15, True),
    'gpt-4-turbo':       (128, 175, True),
    'gpt-4':             (8,   175, False),
    'gpt-3.5-turbo':     (16,  175, False),
    # Anthropic
    'claude-opus-4-7':   (200, 175, True),
    'claude-sonnet-4-6': (200, 100, True),
    'claude-opus':       (200, 175, True),
    'claude-3.5-sonnet': (200, 100, True),
    'claude-3-haiku':    (200, 30,  True),
    # Mistral
    'mistral-large':     (128, 123, False),
    'mistral-medium':    (32,  60,  False),
    'mistral-small':     (32,  10,  False),
    'pixtral':           (128, 12,  True),
    # Google
    'gemini-2.0-flash':  (1000, 1000, True),
    'gemini-1.5-pro':    (1000, 1000, True),
    'gemini-1.5-flash':  (1000, 1000, True),
}

# ---------------------------------------------------------------------------
# Pricing catalog — USD per 1 million tokens (public list prices, May 2026).
# Tuples are (input_usd_per_1m, output_usd_per_1m).
# Use the same fuzzy prefix/substring matching as _MODEL_SPECS.
# ---------------------------------------------------------------------------

def _ensure_pricing_catalog(db) -> None:
    """Populate the pricing_catalog table from providers if empty."""
    from models.pricing_catalog import PricingCatalog
    if db.query(PricingCatalog).first() is not None:
        return
    from services.pricing_service import PricingService
    PricingService.update_pricing_catalog(db)


def _lookup_model_specs(model_name: str):
    """Return (context_kb, params_b, supports_vision) or None if unknown."""
    if not model_name:
        return None
    lower = model_name.lower()
    for known_id, specs in _MODEL_SPECS.items():
        if known_id in lower or lower in known_id:
            return specs
    return None


def model_supports_vision(model_name: str) -> bool:
    """True only when the model is known to handle image inputs."""
    specs = _lookup_model_specs(model_name)
    return bool(specs and specs[2])


# Self-hosted baseline (tokens/sec), calibrated against this deployment's own
# runs of a ~30B self-hosted model — see estimate_indexing_cost's docstring
# history. Everything below scales *from* this pair, so it stays the anchor
# even as the multipliers next to it change.
_LLM_THROUGHPUT_BASE = (180.0, 70.0)  # (optimistic, pessimistic) tok/s
_EMBEDDING_THROUGHPUT_BASE = (1200.0, 350.0)

# A self-hosted model name commonly encodes its size directly ("Qwen3-30B",
# "Llama-3-70B-Instruct") where the curated _MODEL_SPECS table above only
# knows commercial model IDs — this is the fallback for that case.
_PARAM_COUNT_RE = re.compile(r'(\d+(?:\.\d+)?)\s*B(?:illion)?', re.IGNORECASE)

# Below this, a self-hosted model is "small" for throughput purposes — needs
# less compute per generated token on the same hardware, so it decodes
# faster. Unrelated to _ROLE_MIN_SPECS above, which is about whether a model
# is *capable enough* for a role, not how fast it runs.
_SMALL_MODEL_PARAMS_B = 12


def _model_params_b(model_name: str) -> Optional[float]:
    """Parameter count in billions, from the curated table or the model's
    own name, or ``None`` when neither yields one."""
    specs = _lookup_model_specs(model_name)
    if specs and specs[1]:
        return specs[1]
    match = _PARAM_COUNT_RE.search(model_name or '')
    return float(match.group(1)) if match else None


def _llm_throughput_bounds(model_name: str, self_hosted: bool) -> Tuple[float, float]:
    """(optimistic, pessimistic) tokens/sec for ONE extraction call.

    Per-call, not aggregate — see _llm_aggregate_throughput, which is what the
    estimate actually uses. Kept because the cloud path still scales this by
    concurrency.

    - Cloud API: a managed fleet is not bottlenecked by one local GPU. 3x the
      self-hosted baseline.
    - Self-hosted, small model (< 12B params): decoding cost per token falls
      roughly with parameter count on the same hardware. 2x the baseline.
    """
    opt, pess = _LLM_THROUGHPUT_BASE
    if not self_hosted:
        return _MEASURED_CLOUD_TOK_PER_S.get(model_name, (opt * 3, pess * 3))
    params_b = _model_params_b(model_name)
    if params_b is not None and params_b < _SMALL_MODEL_PARAMS_B:
        return opt * 2, pess * 2
    return opt, pess


# Aggregate tok/s summed over ALL concurrent extraction calls against one
# self-hosted GPU. Measured on this deployment's own runs (prompt+completion
# from indexing_metric, divided by wall-clock duration, Qwen3-30B-A3B with
# MAX_ASYNC_LLM=48): 932 tok/s over 115 min on one silo, 1246 tok/s over 74 min
# on another.
_LLM_AGGREGATE_SELF_HOSTED = (1250.0, 900.0)  # (optimistic, pessimistic)

# A hosted API answers from a fleet, so concurrency really does multiply
# throughput there — but not without limit (rate limits, per-account
# shaping). Caps the multiplier so a large MAX_ASYNC_LLM cannot produce an
# absurdly fast estimate.
_CLOUD_CONCURRENCY_CAP = 12


def _llm_aggregate_throughput(
    model_name: str, self_hosted: bool, workers: int,
) -> Tuple[float, float]:
    """(optimistic, pessimistic) tok/s across the whole extraction phase.

    Self-hosted is deliberately NOT per-call-times-workers. One GPU has a
    fixed token throughput: raising MAX_ASYNC_LLM queues more work, it does
    not create more FLOPs. The previous model multiplied a per-call figure by
    ``min(MAX_ASYNC_LLM, MAX_PARALLEL_INSERT)`` — 48 here — and so assumed
    3,360-8,640 tok/s where this deployment actually sustains 932-1,246. It
    estimated 11-28 min for a corpus that took 115, and got *more* optimistic
    every time the concurrency knobs were raised, which is backwards: those
    knobs stopped buying throughput long before 48.

    Cloud keeps the concurrency scaling, bounded by _CLOUD_CONCURRENCY_CAP.
    """
    if not self_hosted:
        opt, pess = _llm_throughput_bounds(model_name, self_hosted=False)
        effective = max(1, min(workers, _CLOUD_CONCURRENCY_CAP))
        return opt * effective, pess * effective

    opt, pess = _LLM_AGGREGATE_SELF_HOSTED
    params_b = _model_params_b(model_name)
    if params_b is not None and params_b < _SMALL_MODEL_PARAMS_B:
        return opt * 2, pess * 2
    return opt, pess


def _embedding_throughput_bounds(self_hosted: bool) -> Tuple[float, float]:
    """(optimistic, pessimistic) tokens/sec for embedding calls.

    Same cloud-vs-self-hosted reasoning as _llm_throughput_bounds, without
    the model-size adjustment: embedding models are small enough across the
    board (self-hosted or not) that size is not the dominant factor the way
    it is for an LLM extraction call.
    """
    opt, pess = _EMBEDDING_THROUGHPUT_BASE
    return (opt, pess) if self_hosted else (opt * 3, pess * 3)


def _validate_model_for_role(role: str, model_name: str) -> Optional[str]:
    """Return a non-blocking warning for ``role``/``model_name`` or None.

    ``role`` must be one of ``extract|query|keywords|vlm``. VLM is validated
    elsewhere (it's a blocking error, not a warning) — see
    :func:`SiloService._validate_vlm_service`.
    """
    if not model_name or role not in _ROLE_MIN_SPECS:
        return None

    min_spec = _ROLE_MIN_SPECS[role]
    specs = _lookup_model_specs(model_name)

    if specs is None:
        # Unknown model — no warning (closed models lack public specs, can't assume size).
        return None

    context_kb, params_b, _ = specs
    issues = []
    if min_spec['context_kb'] is not None and context_kb < min_spec['context_kb']:
        issues.append(f"context {context_kb}K < {min_spec['context_kb']}K")
    if min_spec['params_b'] is not None and params_b < min_spec['params_b']:
        issues.append(f"params ~{params_b}B < {min_spec['params_b']}B")
    # Keywords: warn if model is unnecessarily large (>30B)
    if role == 'keywords' and params_b > 30:
        issues.append(f"params ~{params_b}B is overkill for keyword extraction")

    if not issues:
        return None
    return f"{role.upper()}: '{model_name}' {', '.join(issues)}"


def _validate_model_for_lightrag(model_name: str) -> Optional[str]:
    """Backward-compatible single-model validator (treats input as EXTRACT)."""
    return _validate_model_for_role('extract', model_name)

def _resolve_vector_db_type(silo: Optional[Silo] = None, override: Optional[str] = None) -> str:
    """Determine the vector DB type for a silo, falling back to PGVECTOR."""

    if override:
        return override.upper()

    if silo and getattr(silo, 'vector_db_type', None):
        return silo.vector_db_type.upper()

    return 'PGVECTOR'


def ensure_not_lightrag(silo: Optional[Silo], detail: str = LIGHTRAG_UNSUPPORTED_DELETE_DETAIL) -> None:
    """409 with *detail* on a LightRAG silo, before anything is touched: a partial delete or a
    single-file reindex there would leave the old content in the knowledge graph."""
    if silo is not None and _resolve_vector_db_type(silo) == 'LIGHTRAG':
        logger.warning("Refusing on LightRAG silo %s: %s", silo.silo_id, detail)
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=detail)


@contextmanager
def lightrag_silo_lock(silo_id: int, action: str):
    """Hold ``silo_indexing_lock`` for a LightRAG delete; 409 if a run or another delete holds it."""
    from services import silo_indexing_lock  # noqa: PLC0415

    conn = silo_indexing_lock.acquire(silo_id)
    if conn is None:
        logger.warning("Silo %s is busy indexing; refusing to %s", silo_id, action)
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=LIGHTRAG_SILO_BUSY_DETAIL)
    try:
        yield
    finally:
        silo_indexing_lock.release(conn, silo_id)


# How long a pre-flight test call may take before the service counts as unreachable.
LIGHTRAG_PREFLIGHT_TIMEOUT_SECONDS = 30


def silo_allows_embedding_swap(silo: Optional[Silo]) -> bool:
    """True when the silo's embedding service may be swapped after creation.

    Only LightRAG: the vector rebuild (its repair path) re-embeds everything from the
    knowledge graph. Every other vector_db_type keeps the strict immutability rule,
    because the embedding model fixes the dimensions of all indexed vectors.
    """
    return _resolve_vector_db_type(silo) == 'LIGHTRAG'


def ensure_lightrag_services_reachable(silo: Optional[Silo], embedding_only: bool = False) -> None:
    """Before a LightRAG ingest or delete, make one test call to the silo's extract LLM and one
    to its embedding service, so a revoked key, an exhausted quota or a vanished model is
    reported up front (503 naming the service) instead of freezing the run halfway.

    A failure whose fix is on the service (key, quota) is also stored on it (``last_error``),
    which the repository page shows. A retired service raises ``ServiceRetiredError`` (409).

    ``embedding_only`` (the vector rebuild) skips the extract LLM: the rebuild re-embeds
    chunks already extracted, so it never calls that LLM.
    """
    if silo is None or _resolve_vector_db_type(silo) != 'LIGHTRAG':
        return
    from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout  # noqa: PLC0415
    from models.ai_service import AIService  # noqa: PLC0415
    from tools.aiServiceTools import create_llm_from_service, get_embedding  # noqa: PLC0415

    checks = []
    if not embedding_only:
        checks.append((
            AIService, silo.extract_service or silo.indexing_service, "Extract AI service",
            lambda s: create_llm_from_service(s, temperature=0).invoke("Hello"),
            " Select another Extract AI service in the repository settings or fix this one.",
        ))
    checks.append((
        EmbeddingService, silo.embedding_service, "Embedding service",
        lambda s: get_embedding("ping", s), "",
    ))
    for model, service, role, call, hint in checks:
        if service is None:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                                detail=f"This repository has no {role}. Select one in the repository settings.")
        label = f"{role} '{service.name}'"
        # ponytail: a hung call keeps its worker thread until the client's own timeout; only the request is freed.
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            pool.submit(call, service).result(timeout=LIGHTRAG_PREFLIGHT_TIMEOUT_SECONDS)
        except ServiceRetiredError:
            raise
        except FuturesTimeout:
            logger.warning("LightRAG pre-flight: %s timed out for silo %s", label, silo.silo_id)
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=(
                f"{label} did not answer within {LIGHTRAG_PREFLIGHT_TIMEOUT_SECONDS} seconds. Nothing was changed.{hint}"
            ))
        except Exception as exc:
            logger.warning("LightRAG pre-flight: %s failed for silo %s", label, silo.silo_id, exc_info=True)
            error = classify_provider_error(exc, label, step=f"Test call to {label}")
            ServiceHealthService.record_failure(model, service, error)
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                                detail=f"{error.message} Nothing was changed.{hint}")
        else:
            ServiceHealthService.record_success(model, service)
        finally:
            pool.shutdown(wait=False)


def _end_read_transaction_before_lightrag(session: Optional[Session]) -> None:
    """End a session's read-only transaction before any LightRAG storage work.

    LightRAG's first-run storage init issues ``CREATE INDEX CONCURRENTLY``, which
    waits for every transaction that was already open — a request or indexing
    session holding its read snapshot across the build deadlocks the run (seen
    live: two idle-in-transaction handler sessions vs the DDL). Commit it here,
    once the silo's service relationships are loaded; ``expire_on_commit`` is
    disabled so the build's attribute reads on those loaded objects don't
    re-open a transaction mid-build. Sessions with pending writes are left
    untouched (never commit someone else's work).
    """
    if session is None or not session.in_transaction():
        return
    if session.new or session.dirty or session.deleted:
        return
    session.expire_on_commit = False
    session.commit()


def _get_vector_store(silo: Optional[Silo] = None, vector_db_type: Optional[str] = None) -> VectorStoreInterface:
    """Return the vector store implementation bound to the silo's backend."""

    resolved_type = _resolve_vector_db_type(silo, vector_db_type)
    if resolved_type == 'LIGHTRAG' and silo is not None:
        # EXTRACT is the role that drives indexing; prefer the new column
        # and fall back to the legacy ``indexing_service`` for old silos.
        extract_service = getattr(silo, 'extract_service', None) or silo.indexing_service
        store = VectorStoreFactory.get_vector_store(
            db_obj, resolved_type,
            ai_service=extract_service,
            embedding_service=silo.embedding_service,
            keywords_service=getattr(silo, 'keywords_service', None),
            vlm_service=getattr(silo, 'vlm_service', None),
            lightrag_vector_db_type=getattr(silo, 'lightrag_vector_db_type', None) or 'QDRANT',
            lightrag_chunk_token_size=getattr(silo, 'lightrag_chunk_token_size', None),
            lightrag_chunk_overlap_token_size=getattr(silo, 'lightrag_chunk_overlap_token_size', None),
            lightrag_chunk_strategy=getattr(silo, 'lightrag_chunk_strategy', None),
            lightrag_language=getattr(silo, 'lightrag_language', None),
            lightrag_entity_extract_max_gleaning=getattr(silo, 'lightrag_entity_extract_max_gleaning', None),
            lightrag_max_source_ids_per_entity=getattr(silo, 'lightrag_max_source_ids_per_entity', None),
            lightrag_max_source_ids_per_relation=getattr(silo, 'lightrag_max_source_ids_per_relation', None),
            lightrag_entity_types=getattr(silo, 'lightrag_entity_types', None),
        )
        # Every service relationship above was loaded inside the factory call's
        # arguments, so the owning session's read snapshot can end before the
        # store's first LightRAG build (see helper docstring for why).
        _end_read_transaction_before_lightrag(object_session(silo))
        return store
    return VectorStoreFactory.get_vector_store(db_obj, resolved_type)


# Patterns produced by PDF loaders when they encounter fonts with non-standard
# encodings (e.g. Type3 fonts where codepoint 64 maps to a drawn glyph):
#   PyPDFLoader  → outputs raw decimal codepoints:  "64/64/64/64/..."
#   PyMuPDFLoader → decodes codepoint 64 as ASCII @: "@@@@@@@@@..."
# Both represent the same underlying artifact and must be stripped.
_GARBAGE_PATTERNS = [
    re.compile(r'(\d+/){8,}'),  # raw decimal codepoint sequences
    re.compile(r'@{5,}'),       # decoded Type3 font artifacts
    # Table-of-contents dot leaders ("1. UBICACIÓN .......... 4"). Pure layout
    # filler, but long enough to dominate a page: they dragged every ÍNDICE
    # page below _is_meaningful_chunk's symbol threshold (ratio 0.23 vs 0.40
    # required), so the whole table of contents was discarded at index time —
    # 36 pages across the DOMUSA corpus, which is where questions like "en qué
    # página está la tabla de parámetros" have to be answered from.
    re.compile(r'[.·]{4,}'),
]

# Detects real words: 3+ consecutive Unicode letters (isalpha-equivalent via \w without digits/_)
# Used to distinguish OCR artifact lines from lines with actual text content.
_WORD_RE = re.compile(r'[^\W\d_]{3,}', re.UNICODE)

# Matches runs of single Unicode letters each separated by exactly one space:
# e.g. "V I T O R I A" or "p a s a d o". Used to detect and collapse
# spaced-out OCR output back into normal words.
_SPACED_WORD_RE = re.compile(r'[^\W\d_](?: [^\W\d_])+', re.UNICODE)

# A line made only of symbols/punctuation (no letter, no digit anywhere) is the
# real Type3-font artifact these filters exist for: "@@", "??", "•", "".
# Anything carrying a letter or a digit is treated as content — see
# _clean_chunk_text's Rule A for why that distinction is load-bearing.
_SYMBOL_ONLY_RE = re.compile(r'^[\W_]+$', re.UNICODE)

# Dash-decorated page markers PDF loaders emit per page: "- 15 -", "- 15", "15 -".
# A *bare* number ("15") is deliberately NOT matched: it is indistinguishable
# from a table value cell, and dropping a value costs an answer while keeping a
# stray page number costs a few tokens.
_PAGE_MARKER_RE = re.compile(r'^(?:-\s*\d{1,4}\s*-?|\d{1,4}\s*-)$')

# Short lines where symbols outnumber alphanumerics are OCR image noise:
# "r . * * * ! ? *", "^ i * * : * ;". Kept deliberately loose so value cells
# with punctuation ("0,032", "3/4", "ºC") stay well clear of it.
_OCR_NOISE_MAX_LEN = 20


@functools.lru_cache(maxsize=1)
def _token_encoder():
    """tiktoken encoder matching LightRAG's chunker (TiktokenTokenizer('gpt-4o-mini') → o200k_base)."""
    import tiktoken
    try:
        return tiktoken.encoding_for_model("gpt-4o-mini")
    except Exception:
        return tiktoken.get_encoding("o200k_base")


def _count_tokens(text: str) -> int:
    """Real token count via the same tiktoken encoding LightRAG uses."""
    if not text:
        return 0
    try:
        return len(_token_encoder().encode(text))
    except Exception:
        return len(text) // 4  # ponytail: fallback if tiktoken unavailable


# Providers whose inference runs on our own hardware: no per-token price exists,
# so they contribute 0 to a cost estimate (see estimate_indexing_cost).
_SELF_HOSTED_PROVIDERS = frozenset({'Custom', 'Ollama'})


def _chunks_from_tokens(doc_tokens: int, chunk_token_size: int, overlap_token_size: int) -> int:
    """Token-window chunk count for a document of *doc_tokens* tokens."""
    if doc_tokens <= 0:
        return 0
    if overlap_token_size >= chunk_token_size or overlap_token_size == 0:
        return max(1, math.ceil(doc_tokens / chunk_token_size))
    stride = chunk_token_size - overlap_token_size
    if doc_tokens <= chunk_token_size:
        return 1
    return 1 + math.ceil((doc_tokens - chunk_token_size) / stride)


def _is_markdown_table_row(line: str) -> bool:
    """True for a Markdown table row such as ``|2024|35|12.5|`` (PDF and .md tables)."""
    return len(line) > 2 and line.startswith('|') and line.endswith('|')


def _collapse_spaced_letters(line: str) -> str:
    """Collapse spaced-out single-letter OCR output into normal words.

    When > 60 % of the whitespace-delimited tokens on a line are single
    Unicode letters, the line is treated as spaced-out text (e.g. from
    low-resolution OCR) and consecutive single-letter runs are joined::

        "V I T O R I A .  E l  p a s a d o" → "VITORIA . El pasado"

    Lines that do not meet the threshold are returned unchanged.
    """
    tokens = line.split()
    if len(tokens) < 3:
        return line
    single_alpha = sum(1 for t in tokens if len(t) == 1 and t.isalpha())
    if single_alpha / len(tokens) < 0.6:
        return line
    collapsed = _SPACED_WORD_RE.sub(lambda m: m.group(0).replace(' ', ''), line)
    # Normalize multiple spaces left after joining (e.g. between sections)
    collapsed = re.sub(r' {2,}', ' ', collapsed)
    return collapsed.strip()


def _clean_chunk_text(text: str) -> str:
    """Remove known PDF extraction artifacts from *text*.

    Two complementary strategies are applied:

    1. **Span-level:** Replace long runs of repeated glyph sequences in a single
       span (e.g. ``@@@@@`` or ``64/64/64/...``) with a space.
    2. **Line-level:** Drop entire lines that carry no letter and no digit at
       all (pure symbol runs), plus standalone page markers. This catches the
       multi-line Type3 font artifacts these filters exist for — ``@@h?``,
       ``@@g``, ``??``, ``?``, ``@@`` — which are Unicode codepoints decoded
       from glyphs with no real text mapping (e.g. cp64→@, cp104→h, cp63→?).

    A line holding *any* digit or letter is kept, however short. PyMuPDF emits
    tables one cell per line, so a technical-characteristics row arrives as
    ``"Emisiones de óxidos de nitrógeno" / "NOx" / "mg/kWh" / "76" / "73"``.
    The previous rules ("drop lines ≤8 chars with <3 letters" and "drop lines
    <50 chars with no 3-letter word") deleted every one of those value cells
    and short codes — 41% of all digits in the DOMUSA corpus, ~90-100% on the
    pages that are pure spec tables — leaving the labels behind with no values.
    That silently caused the "value present in the PDF but missing from the
    index" failures the RAG benchmark kept attributing to chunking/retrieval.
    Losing an occasional ``"@@g"`` costs nothing; losing ``"76"`` costs the
    answer, so the test is now "is there anything alphanumeric here at all".
    """
    # 1. Span-level: strip long repetitive sequences
    for pattern in _GARBAGE_PATTERNS:
        text = pattern.sub(' ', text)

    # 2. Per-line: collapse spaced-out single-letter OCR text BEFORE filtering
    #    so that "V I T O R I A" → "VITORIA" survives Rule B below.
    lines = text.split('\n')
    lines = [_collapse_spaced_letters(line) for line in lines]

    # 3. Line-level: drop lines that are clearly artifact/garbage
    #    Rule A — nothing alphanumeric at all (@@, ??, •, "(+) (-)"), or a
    #             dash-decorated page marker ("- 15 -").
    #    Rule B — short lines where symbols outnumber alphanumerics: OCR image
    #             noise ("r . * * * ! ? *", "^ i * * : * ;"). Value cells are
    #             far from this ("0,032" is 4 alphanumerics to 1 symbol).
    clean_lines = []
    for line in lines:
        s = line.strip()
        if not s:
            clean_lines.append(line)
            continue
        if _is_markdown_table_row(s):    # numeric table rows are content, not noise
            clean_lines.append(line)
            continue
        if _SYMBOL_ONLY_RE.match(s) or _PAGE_MARKER_RE.match(s):  # Rule A
            continue
        if len(s) <= _OCR_NOISE_MAX_LEN:                          # Rule B
            alnum = sum(c.isalnum() for c in s)
            symbols = sum(not (c.isalnum() or c.isspace()) for c in s)
            if symbols > alnum:
                continue
        clean_lines.append(line)
    text = '\n'.join(clean_lines)

    # Collapse whitespace runs introduced by replacements
    text = re.sub(r'[ \t]{2,}', ' ', text)
    return text.strip()


def _is_meaningful_chunk(text: str) -> bool:
    """Return True if *text* (already cleaned) contains real textual content.

    Rejects chunks that are too short or still dominated by symbol noise after
    ``_clean_chunk_text`` has been applied.

    Digits count as content, not as noise. A spec table or a sensor conversion
    table is legitimately digit-dense (``CDOC004191`` p.45 — the R-T sensor
    table — is ~65% digits), so measuring "letters + spaces" alone would
    discard exactly the pages whose values we most need. Only *symbols*
    (punctuation, undecoded glyphs) count against a chunk here.
    """
    stripped = text.strip()
    if len(stripped) < 20:
        return False
    # Fewer than 40 % of characters are letters, digits or spaces → garbage.
    content = sum(1 for c in stripped if c.isalnum() or c.isspace())
    if content / len(stripped) < 0.40:
        return False
    # A chunk of nothing but digits and punctuation carries no retrievable
    # meaning on its own (a stray page of figures with no labels at all).
    if not _WORD_RE.search(stripped):
        return False
    return True


def _scale_k_per_100_chunks(k_per_100: int, silo: Any) -> int:
    """Scale ``k_per_100`` (documents per 100 indexed chunks) by the silo's chunk count.

    Opens its own short-lived session — ``resolve_search_params`` runs via
    ``asyncio.to_thread``, so a blocking count query here is safe. No upper clamp:
    a large knowledge base is meant to retrieve proportionally more.
    """
    session = SessionLocal()
    try:
        chunk_count = SiloService.count_docs_in_silo(silo.silo_id, session)
    except Exception as exc:
        logger.warning("resolve_search_params: could not count chunks for silo %s: %s", silo.silo_id, exc)
        return k_per_100
    finally:
        session.close()

    if chunk_count <= 0:
        return k_per_100
    return max(1, math.ceil(k_per_100 * chunk_count / 100))


def resolve_search_params(
    agent: Any, caller_search_params: Optional[dict], *, silo: Any = None
) -> tuple[dict, dict]:
    """Materialize RAG precedence: caller > agent > system.

    Returns ``(search_params, pinned_filter)`` where:
    - ``search_params``: tuning-only dict (no 'filter' key) — k, search_type,
      score_threshold, fetch_k, lambda_mult.
    - ``pinned_filter``: backend-ready ``{field: {op: value}}`` dict — the AND
      combination of caller flat filter and ``agent.rag_fixed_filters``. The
      agent's fixed filters WIN on (field, op) conflict: they are an
      admin-configured scoping floor a caller must not be able to loosen
      (security). Tuning params (k/search_type/...) keep caller > agent.

    Never raises: filter-building errors are caught and logged as WARNING.

    Args:
        agent: Agent ORM instance (or SimpleNamespace in tests).  Must expose
            ``rag_k``, ``rag_search_type``, ``rag_score_threshold``,
            ``rag_fixed_filters``, ``rag_max_retrieval_calls`` and
            optionally ``.silo`` (for metadata_definition + vector_db_type).
        caller_search_params: Optional search-param dict supplied by the call
            site (e.g. the public API chat endpoint).
    """
    caller: dict = caller_search_params or {}
    # ``silo`` overrides ``agent.silo`` (flexible chat: per-turn silo, never set on the ORM agent).
    silo = silo if silo is not None else getattr(agent, "silo", None)

    # ---- Tuning params (caller > agent > server_default) ----
    resolved: dict = {}

    # k: caller explicit value wins; otherwise use agent column (server_default 30),
    # scaled against the silo's chunk count when rag_k_mode='per_100_chunks'.
    if "k" in caller:
        resolved["k"] = caller["k"]
    else:
        agent_k = getattr(agent, "rag_k", None) or config.AGENT_DEFAULT_RAG_K
        k_mode = getattr(agent, "rag_k_mode", None) or "fixed"
        resolved["k"] = (
            _scale_k_per_100_chunks(agent_k, silo) if k_mode == "per_100_chunks" and silo is not None else agent_k
        )

    # lightrag_chunk_top_k: LightRAG-only text-chunk count, distinct from k
    # (entities/relations, LightRAG's top_k, for that store). Caller wins;
    # otherwise the agent's own override; if neither is set, omitted entirely
    # so LightRAG falls back to its own env-configured CHUNK_TOP_K.
    if "lightrag_chunk_top_k" in caller:
        if caller["lightrag_chunk_top_k"] is not None:
            resolved["lightrag_chunk_top_k"] = caller["lightrag_chunk_top_k"]
    else:
        agent_chunk_top_k = getattr(agent, "rag_chunk_top_k", None)
        if agent_chunk_top_k is not None:
            resolved["lightrag_chunk_top_k"] = agent_chunk_top_k

    # search_type: caller wins; fall back to agent column (server_default 'similarity')
    resolved["search_type"] = (
        caller.get("search_type") or getattr(agent, "rag_search_type", None) or "similarity"
    )

    # score_threshold: caller wins (explicit None clears). Only concrete values are stored,
    # so absent key == no threshold; never forward None to as_retriever.
    if "score_threshold" in caller:
        if caller["score_threshold"] is not None:
            resolved["score_threshold"] = caller["score_threshold"]
    else:
        agent_threshold = getattr(agent, "rag_score_threshold", None)
        if agent_threshold is not None:
            resolved["score_threshold"] = agent_threshold

    # fetch_k / lambda_mult: caller pass-through only
    if "fetch_k" in caller:
        resolved["fetch_k"] = caller["fetch_k"]
    if "lambda_mult" in caller:
        resolved["lambda_mult"] = caller["lambda_mult"]

    # Threshold search without a threshold silently degrades to plain similarity — normalize
    # and warn instead of a silent no-op (legacy agents, or a caller that cleared the value).
    if resolved["search_type"] == "similarity_score_threshold" and "score_threshold" not in resolved:
        logger.warning(
            "resolve_search_params: 'similarity_score_threshold' requested without a "
            "score_threshold; falling back to plain similarity search"
        )
        resolved["search_type"] = "similarity"

    # ---- Pinned filters ----
    if silo is None:
        return resolved, {}

    metadata_definition = getattr(silo, "metadata_definition", None)

    def _build_backend_filter(clauses_input: list) -> dict:
        """Build backend filter from a list of MetadataFilterClause-like dicts/instances."""
        from tools.vector_stores.metadata_filters import (  # local import avoids cycles
            MetadataFilterClause,
            convert_clause_types,
            to_backend_filter,
        )
        clauses = []
        for item in clauses_input:
            try:
                if isinstance(item, MetadataFilterClause):
                    clauses.append(item)
                else:
                    clauses.append(MetadataFilterClause(**item))
            except Exception as exc:
                logger.warning(
                    "resolve_search_params: could not build filter clause from %r: %s",
                    {k: v for k, v in item.items() if k != "value"} if isinstance(item, dict) else "?",
                    exc,
                )
        if not clauses:
            return {}
        typed = convert_clause_types(clauses, metadata_definition)
        return to_backend_filter(typed)

    # Caller flat filter: {field: value} → convert to $eq clauses
    caller_backend: dict = {}
    raw_caller_filter = caller.get("filter") or {}
    if raw_caller_filter:
        try:
            from tools.vector_stores.metadata_filters import flat_filter_clause  # local import avoids cycles

            caller_clauses = [
                clause
                for clause in (flat_filter_clause(f, v) for f, v in raw_caller_filter.items())
                if clause is not None
            ]
            caller_backend = _build_backend_filter(caller_clauses)
        except Exception as exc:
            logger.warning("resolve_search_params: failed to build caller filter: %s", exc)

    # Agent rag_fixed_filters: list of {field, op, value}
    agent_backend: dict = {}
    raw_agent_filters: Optional[list] = getattr(agent, "rag_fixed_filters", None)
    if raw_agent_filters:
        try:
            agent_backend = _build_backend_filter(raw_agent_filters)
        except Exception as exc:
            logger.warning("resolve_search_params: failed to build agent fixed filters: %s", exc)

    # AND merge. Agent fixed filters passed FIRST so they win on (field, op)
    # conflict — an admin scoping floor the caller cannot loosen (security).
    # merge_filters_and is first-wins per (field, op). Caller filters on other
    # fields still apply (AND).
    if caller_backend or agent_backend:
        from tools.vector_stores.metadata_filters import merge_filters_and  # local import
        pinned_filter = merge_filters_and(agent_backend, caller_backend)
    else:
        pinned_filter = {}

    return resolved, pinned_filter


class SiloService:

    '''SILO CRUD Operations'''
    @staticmethod
    def get_silo(silo_id: int, db: Session) -> Optional[Silo]:
        """
        Retrieve a silo by its ID
        """
        return SiloRepository.get_by_id(silo_id, db)

    @staticmethod
    def _validate_vlm_service(service_id: int, db: Session) -> None:
        """Raise ``ValidationError`` if the AIService isn't a multimodal model.

        Determined heuristically from the model name (see ``_MODEL_SPECS``);
        unknown model names are treated as non-multimodal so the operator
        gets a clear failure rather than a silent runtime error later.
        """
        from repositories.ai_service_repository import AIServiceRepository

        ai_service = AIServiceRepository.get_by_id(db, service_id)
        if ai_service is None:
            raise ValidationError(f"VLM AI service {service_id} not found")

        model_name = (
            getattr(ai_service, 'description', None)
            or getattr(ai_service, 'model_name', None)
            or getattr(ai_service, 'name', None)
            or ''
        )
        if not model_supports_vision(model_name):
            raise ValidationError(
                f"VLM role requires a multimodal model — '{model_name}' is not known to support vision. "
                "Select a vision-capable model (e.g. gpt-4o, claude-3.5-sonnet, gemini-1.5-pro) "
                "or leave the VLM service empty if your documents have no images."
            )
    
    @staticmethod
    def get_silo_retriever(silo_id: int, search_params=None, **kwargs) -> Optional[VectorStoreRetriever]:
        """
        Get retriever for a silo with its corresponding embedding service
        
        Args:
            silo_id: ID of the silo
            search_params: Optional search parameters for filtering
            
        Returns:
            VectorStoreRetriever if silo exists and has embedding service, None otherwise
            
        Raises:
            NotFoundError: If silo doesn't exist
            ValidationError: If silo has no embedding service
        """
        if not isinstance(silo_id, int) or silo_id <= 0:
            raise ValidationError(f"Invalid silo_id: {silo_id}")
        
        # For retriever operations, we need a fresh session since this might be called from other contexts
        session = SessionLocal()
        try:
            silo = SiloService.get_silo(silo_id, session)
            if not silo:
                raise NotFoundError(f"Silo with ID {silo_id} not found", "silo")

            if not silo.embedding_service:
                raise ValidationError(f"Silo {silo_id} has no embedding service configured")

            _ensure_embedding_active(silo.embedding_service)

            logger.debug(f"Getting retriever for silo {silo_id} with embedding service: {silo.embedding_service.name}")
            
            collection_name = COLLECTION_PREFIX + str(silo_id)

            # Known retriever parameters that should not be wrapped in 'filter'
            known_params = {
                'k', 'filter', 'score_threshold', 'fetch_k', 'lambda_mult', 'search_type',
                'lightrag_query_mode', 'lightrag_chunk_top_k',
            }

            # --- Layer 1: system defaults ---
            merged_search_kwargs: dict = {'k': config.AGENT_DEFAULT_RAG_K}

            # --- Layer 2: per-call search_params (highest priority) ---
            if search_params:
                # Separate known params from filter fields
                filter_fields = {}
                direct_params = {}
                
                for key, value in search_params.items():
                    if key in known_params:
                        direct_params[key] = value
                    else:
                        # Any unknown key is treated as a filter field
                        filter_fields[key] = value
                
                # Update merged_search_kwargs with direct params
                merged_search_kwargs.update(direct_params)
                
                # If there are filter fields, wrap them in 'filter' key
                if filter_fields:
                    if 'filter' in merged_search_kwargs:
                        # Merge with existing filter
                        merged_search_kwargs['filter'].update(filter_fields)
                    else:
                        # Create new filter with these fields
                        merged_search_kwargs['filter'] = filter_fields
                
                logger.debug(f"Merged search_kwargs: {merged_search_kwargs}")
            
            # Extract search_type before passing search_kwargs — it must be a top-level
            # kwarg to `as_retriever`, not nested inside search_kwargs.
            retriever_search_type = merged_search_kwargs.pop("search_type", "similarity")

            # Use async engine with psycopg (not asyncpg) for async operations
            # psycopg supports async natively and handles multiple SQL statements properly
            return _get_vector_store(silo).get_retriever(
                collection_name,
                silo.embedding_service,
                merged_search_kwargs,
                use_async=True,  # Use async psycopg engine for LangGraph compatibility
                search_type=retriever_search_type,
            )
        except ServiceRetiredError:
            # Already logged once (WARNING) by ensure_service_active.
            raise
        except Exception as e:
            logger.error(f"Failed to create retriever for silo {silo_id}: {str(e)}", exc_info=True)
            raise
        finally:
            session.close()
    
    @staticmethod
    def is_temp_silo(silo_id: int, db: Session) -> bool:
        """Whether ``silo_id`` is the hidden temp silo of a playground / Chat conversation (never user-addressable)."""
        return SiloRepository.is_temp_silo(silo_id, db)

    @staticmethod
    def get_silos_by_app_id(app_id: int, db: Session) -> List[Silo]:
        """
        Retrieve the user-visible silos by app_id (the hidden temp silos of conversations are excluded)
        """
        return SiloRepository.get_by_app_id(app_id, db)

    @staticmethod
    def resolve_document_by_name(app_id: int, name: str, silo_id: int, db: Session) -> List[int]:
        """Every resource_id that could plausibly be "the document called *name*".

        Two independent sources, unioned:

        1. Structured metadata (extra_metadata.DescArticulo / .document) — exact
           product name or document code, e.g. "TERMAT 25" or "CDOC004043".
        2. The knowledge graph's own extracted entities — LightRAG already found
           every name a document calls itself BY IN ITS OWN TEXT, which often
           does not match the structured metadata literally. Confirmed live: a
           service manual whose DescArticulo is "DUAL CLIMA 12R NE DOMUSA
           iCONNECT" introduces itself in its own text as "Dual Clima R" — the
           metadata match alone returns nothing for that name, but the entity
           "Dual Clima R" exists in the graph with source_id pointing straight
           back to that document's chunks.

        Returns every match from either source, not just the first — a generic
        name ("Dual Clima") legitimately matches several real documents (a
        product family), and silently picking one hides that.

        Deterministic, not a reranker: names/codes are exact strings to match
        against, unlike the opaque file path (CDOC004043.pdf) that carries no
        semantic signal a reranker could use.
        """
        from models.repository import Repository  # noqa: PLC0415 — avoids import cycle

        rows = (
            db.query(Resource.resource_id)
            .join(Repository, Resource.repository_id == Repository.repository_id)
            .filter(Repository.app_id == app_id)
            .filter(Repository.silo_id == silo_id)
            .filter(
                Resource.extra_metadata["DescArticulo"].as_string().ilike(f"%{name}%")
                | Resource.extra_metadata["document"].as_string().ilike(f"%{name}%")
            )
            .order_by(Resource.resource_id)
            .all()
        )
        resource_ids = {r[0] for r in rows}
        resource_ids |= set(SiloService._resolve_via_graph_entities(silo_id, name))
        return sorted(resource_ids)

    @staticmethod
    def _resolve_via_graph_entities(silo_id: int, name: str) -> List[int]:
        """resource_id(s) of documents whose knowledge graph contains an entity
        matching *name* — see resolve_document_by_name's docstring for why this
        catches names the structured metadata misses.

        Best-effort: Neo4j being unreachable or misconfigured degrades to "no
        graph matches" rather than failing the caller, matching this service's
        existing pattern for optional graph access (SiloGraphService).
        """
        from services.silo_graph_service import SiloGraphService
        from tools.vector_stores.lightrag_store import CHUNK_ID_RESOURCE_PAGE_RE

        try:
            driver = SiloGraphService._neo4j_driver()
        except RuntimeError:
            return []

        workspace = SiloGraphService._workspace_name(silo_id)
        resource_ids: set = set()
        try:
            with driver.session() as session:
                result = session.run(
                    f"MATCH (n:`{workspace}`) WHERE toLower(n.entity_id) CONTAINS toLower($name) "
                    "RETURN n.source_id AS source_id",
                    name=name,
                )
                for record in result:
                    source_id = record["source_id"] or ""
                    for chunk_id in source_id.split("<SEP>"):
                        match = CHUNK_ID_RESOURCE_PAGE_RE.match(chunk_id.strip())
                        if match:
                            resource_ids.add(int(match.group(1)))
        except Exception:  # noqa: BLE001 — graph lookup is a best-effort supplement
            logger.warning("Graph entity lookup failed for name=%r in silo=%s", name, silo_id, exc_info=True)
            return []
        finally:
            driver.close()
        return list(resource_ids)

    @staticmethod
    def resolve_term_variants(silo_id: int, term: str) -> List[str]:
        """Real on-page spellings of *term*, from the knowledge graph's entity
        names — e.g. searching "cenicero" also tries "Cenicero Compresor
        Automatico" and "Estado del cenicero", the entity names LightRAG
        actually extracted, without needing a synonym dictionary.

        Same CONTAINS/best-effort matching as _resolve_via_graph_entities,
        just returning the matched entity_id strings instead of resolving
        them further to resource_ids.
        """
        from services.silo_graph_service import SiloGraphService

        try:
            driver = SiloGraphService._neo4j_driver()
        except RuntimeError:
            return []

        workspace = SiloGraphService._workspace_name(silo_id)
        variants: set = set()
        try:
            with driver.session() as session:
                result = session.run(
                    f"MATCH (n:`{workspace}`) WHERE toLower(n.entity_id) CONTAINS toLower($term) "
                    "RETURN n.entity_id AS entity_id",
                    term=term,
                )
                # CONTAINS also matches inside a word ("rite" in "Secu-rite"); the
                # literal search anchors at a word start, so the variants must too.
                at_word_start = re.compile(r"(?<!\w)" + re.escape(term), re.IGNORECASE)
                for record in result:
                    entity_id = record["entity_id"]
                    if entity_id and at_word_start.search(entity_id):
                        variants.add(entity_id)
        except Exception:  # noqa: BLE001 — graph lookup is a best-effort supplement
            logger.warning("Graph term-variant lookup failed for term=%r in silo=%s", term, silo_id, exc_info=True)
            return []
        finally:
            driver.close()

        if not variants:
            return []

        # Entity names are LLM-paraphrased labels at extraction time, not
        # guaranteed verbatim page text (confirmed live: an entity like
        # "Unidad exterior Dual Climatización" existed for a document whose
        # actual content never says "Dual Clima" anywhere) — using an
        # unverified variant as a search term would silently pull in
        # documents that don't really contain it.
        session = SessionLocal()
        try:
            silo = SiloService.get_silo(silo_id, session)
            if not silo:
                return []
            collection_name = COLLECTION_PREFIX + str(silo_id)
            return _get_vector_store(silo).terms_present_literally(collection_name, list(variants))
        finally:
            session.close()

    @staticmethod
    def get_resource_labels(silo_id: int, fields: Tuple[str, ...]) -> Dict[int, str]:
        """resource_id -> "value1, value2" from the *fields* of each resource's
        import metadata (Resource.extra_metadata), for the silo's repositories.

        Chunks only carry a document code, so the LLM guessed each manual's
        product from a few hundred characters and got it wrong. Resources with
        none of the fields are left out.
        """
        from models.repository import Repository

        session = SessionLocal()
        try:
            rows = (
                session.query(Resource.resource_id, Resource.extra_metadata)
                .join(Repository, Resource.repository_id == Repository.repository_id)
                .filter(Repository.silo_id == silo_id)
                .all()
            )
        finally:
            session.close()
        labels = {}
        for resource_id, meta in rows:
            values = [str(meta[f]) for f in fields if (meta or {}).get(f)]
            if values:
                labels[resource_id] = ", ".join(values)
        return labels

    @staticmethod
    def find_chunks_mentioning(
        silo_id: int, term: Optional[Union[str, List[str]]], doc_filter: Optional[Union[str, int, List]] = None,
    ) -> Tuple[dict, bool]:
        """Delegate to LightRAGStore.find_chunks_mentioning, opening its own session.

        Mirrors get_silo_retriever's structure: capture nothing but plain
        values from the ORM Silo, so the caller (list_documents_mentioning)
        never touches the ORM object or does DB work on the event loop.
        """
        session = SessionLocal()
        try:
            silo = SiloService.get_silo(silo_id, session)
            if not silo:
                raise NotFoundError(f"Silo with ID {silo_id} not found", "silo")

            collection_name = COLLECTION_PREFIX + str(silo_id)
            return _get_vector_store(silo).find_chunks_mentioning(collection_name, term, doc_filter)
        finally:
            session.close()

    @staticmethod
    def is_lightrag_config_locked(silo_id: Optional[int], db: Session) -> bool:
        """True once the silo's LightRAG extraction config must stop changing.

        The immutable LightRAG fields (language, chunking, entity types) shape
        how entities were extracted, so changing them mid-corpus would mix
        incompatible extractions in one graph. That only becomes true once
        something has actually been indexed — before the first successful run
        the silo is still a blank slate, which is what lets "infer the entity
        types from the documents" work at all.
        """
        if not silo_id:
            return False
        return db.query(IndexingMetric.metric_id).filter(
            IndexingMetric.silo_id == silo_id,
            IndexingMetric.status == 'success',
        ).first() is not None

    @staticmethod
    @handle_database_errors("create_or_update_silo")
    def create_or_update_silo(
        silo_data: dict, silo_type: Optional[SiloType] = None, db: Session = None, enforce_quota: bool = True
    ) -> Silo:
        """
        Create a new silo or update an existing one
        
        Args:
            silo_data: Dictionary containing silo data
            silo_type: Optional silo type to set
            db: Database session to use
            enforce_quota: False only for the hidden temp silos of conversations (never counted against the tier)
            
        Returns:
            Created or updated Silo instance
            
        Raises:
            ValidationError: If required fields are missing or invalid
            DatabaseError: If database operation fails
        """
        logger.info(f"Received silo data: {silo_data}")
        
        # Convert ImmutableMultiDict to regular dict if needed
        if hasattr(silo_data, 'to_dict'):
            silo_data = silo_data.to_dict()
        else:
            silo_data = dict(silo_data)
        
        requested_vector_db_type = silo_data.get('vector_db_type')
        if requested_vector_db_type is not None:
            if not isinstance(requested_vector_db_type, str):
                raise ValidationError("vector_db_type must be a string")
            requested_vector_db_type = requested_vector_db_type.strip().upper()
            if not requested_vector_db_type:
                requested_vector_db_type = None
            elif requested_vector_db_type not in VectorStoreFactory.IMPLEMENTED_TYPES:
                supported = ', '.join(VectorStoreFactory.IMPLEMENTED_TYPES)
                raise ValidationError(
                    f"Unsupported vector_db_type '{requested_vector_db_type}'. Supported types: {supported}"
                )

        requested_lightrag_vector_db_type = silo_data.get('lightrag_vector_db_type')
        if requested_lightrag_vector_db_type is not None:
            if not isinstance(requested_lightrag_vector_db_type, str):
                raise ValidationError("lightrag_vector_db_type must be a string")
            requested_lightrag_vector_db_type = requested_lightrag_vector_db_type.strip().upper()
            if not requested_lightrag_vector_db_type:
                requested_lightrag_vector_db_type = None
            elif requested_lightrag_vector_db_type not in LIGHTRAG_VECTOR_DB_TYPES:
                supported = ', '.join(LIGHTRAG_VECTOR_DB_TYPES)
                raise ValidationError(
                    "Unsupported lightrag_vector_db_type "
                    f"'{requested_lightrag_vector_db_type}'. Supported types: {supported}"
                )

        # Validate required fields
        required_fields = ['name', 'app_id']
        validate_required_fields(silo_data, required_fields)
        
        # Validate field types
        field_types = {'app_id': int}
        if 'silo_id' in silo_data and silo_data['silo_id']:
            field_types['silo_id'] = int
        if 'embedding_service_id' in silo_data and silo_data['embedding_service_id']:
            field_types['embedding_service_id'] = int
        
        # Convert string values to int where needed
        for field in [
            'silo_id', 'app_id', 'embedding_service_id', 'indexing_service_id',
            'extract_service_id', 'keywords_service_id', 'vlm_service_id',
        ]:
            if field in silo_data and silo_data[field] and isinstance(silo_data[field], str):
                try:
                    silo_data[field] = int(silo_data[field])
                except ValueError:
                    raise ValidationError(f"Invalid integer value for {field}: {silo_data[field]}")
        
        silo_id = silo_data.get('silo_id')
        
        # Use provided session or create a new one
        session = db if db is not None else SessionLocal()
        should_close = db is None
        
        try:
            # Get existing silo or create new one
            if silo_id:
                silo = SiloService.get_silo(silo_id, session)
                if not silo:
                    raise NotFoundError(f"Silo with ID {silo_id} not found", "silo")
                logger.info(f"Updating existing silo {silo_id}")
                assert_vector_db_type_immutable(
                    silo.vector_db_type, requested_vector_db_type, "silo"
                )
                # A LightRAG silo may swap its embedding service: the vector rebuild
                # (its repair path) re-embeds everything from the graph. Every other
                # vector_db_type keeps the pre-existing immutability rule.
                if not silo_allows_embedding_swap(silo):
                    assert_embedding_service_immutable(
                        silo.embedding_service_id, silo_data.get('embedding_service_id'), "silo"
                    )
            else:
                # Enforce per-app silo limit before creation (SaaS mode only)
                app_id = silo_data.get('app_id')
                if app_id and enforce_quota:
                    from services.tier_enforcement_service import TierEnforcementService
                    TierEnforcementService.check_resource_limit(session, int(app_id), 'silos')

                silo = Silo()
                # Set default type to CUSTOM, but allow override from form data
                silo.silo_type = SiloType.CUSTOM.value
                logger.info("Creating new silo")

            silo.vector_db_type = _resolve_vector_db_type(silo, requested_vector_db_type)

            if silo.vector_db_type == 'LIGHTRAG':
                current_lightrag_vector_db_type = getattr(silo, 'lightrag_vector_db_type', None)
                # Switching store orphans the embeddings: the graph would point at
                # chunks whose vectors live in the other backend, so the corpus
                # looks indexed and retrieves nothing. Refused loudly, unlike the
                # extraction fields, which only degrade and are dropped silently.
                if (
                    requested_lightrag_vector_db_type
                    and current_lightrag_vector_db_type
                    and requested_lightrag_vector_db_type != current_lightrag_vector_db_type
                    and SiloService.is_lightrag_config_locked(silo_id, db)
                ):
                    raise ValidationError(
                        "lightrag_vector_db_type cannot change after indexing: the "
                        f"embeddings of this silo are in {current_lightrag_vector_db_type}. "
                        "Create a new repository to index into a different vector store."
                    )
                silo.lightrag_vector_db_type = (
                    requested_lightrag_vector_db_type
                    or current_lightrag_vector_db_type
                    or 'QDRANT'
                )
            else:
                silo.lightrag_vector_db_type = None

            # LightRAG validation: require at least one extraction LLM (query
            # is the primary; extract is auto-filled from query in the UI but
            # both can be provided) and an embedding service.
            if silo.vector_db_type == 'LIGHTRAG' and not silo_id:
                has_extract_llm = (
                    silo_data.get('extract_service_id')
                    or silo_data.get('indexing_service_id')  # legacy
                )
                if not has_extract_llm:
                    raise ValidationError(
                        "LightRAG silos require at least an Extract AI service"
                    )
                if not silo_data.get('embedding_service_id'):
                    raise ValidationError("LightRAG silos require an embedding_service_id")

                # Block: VLM service, if provided, MUST be multimodal.
                vlm_service_id = silo_data.get('vlm_service_id')
                if vlm_service_id:
                    SiloService._validate_vlm_service(int(vlm_service_id), session)

            # vlm is set on creation only — immutable after, since changing it
            # mid-way would mix entities/pages extracted with different vision
            # models in the same graph.
            check_ai_service = functools.partial(SiloService._checked_ai_service_id, session, silo_data['app_id'])
            if not silo_id and silo_data.get('vlm_service_id'):
                silo.vlm_service_id = check_ai_service(silo_data['vlm_service_id'], "VLM AI service", None)

            # extract_service_id (and its legacy alias indexing_service_id) is
            # editable at any time, unlike vlm_service_id: it only shapes
            # extraction for documents indexed from this point forward, so
            # changing it doesn't invalidate anything already indexed. Both
            # columns are kept in sync — indexing_service_id is a plain alias.
            extract_value = silo_data.get('extract_service_id') or silo_data.get('indexing_service_id')
            if extract_value:
                extract_value = check_ai_service(
                    extract_value, "Extract AI service", silo.extract_service_id or silo.indexing_service_id
                )
                silo.extract_service_id = extract_value
                silo.indexing_service_id = extract_value

            if silo_data.get('keywords_service_id'):
                silo.keywords_service_id = check_ai_service(
                    silo_data['keywords_service_id'], "Keywords AI service", silo.keywords_service_id
                )

            if silo_data.get('source_label_fields') is not None:  # "" clears it
                silo.source_label_fields = silo_data['source_label_fields'].strip() or None

            # Compatibility shim: an existing silo whose two columns somehow
            # disagree (e.g. legacy rows written before extract_service_id
            # existed) still gets reconciled, even when neither was resubmitted
            # above.
            if silo.extract_service_id and not silo.indexing_service_id:
                silo.indexing_service_id = silo.extract_service_id
            elif silo.indexing_service_id and not silo.extract_service_id:
                silo.extract_service_id = silo.indexing_service_id

            # LightRAG extraction config stays editable until the first
            # successful index — see is_lightrag_config_locked. That window is
            # what lets the user upload the documents and then infer the entity
            # types from them before anything is extracted.
            if not SiloService.is_lightrag_config_locked(silo_id, db):
                for field in ('lightrag_chunk_strategy', 'lightrag_chunk_token_size',
                              'lightrag_chunk_overlap_token_size', 'lightrag_language',
                              'lightrag_entity_extract_max_gleaning',
                              'lightrag_max_source_ids_per_entity',
                              'lightrag_max_source_ids_per_relation',
                              'lightrag_entity_types',
                              'lightrag_entity_types_mode'):
                    if field in silo_data and silo_data[field] is not None:
                        setattr(silo, field, silo_data[field])

            # Set silo type from form data if provided
            if silo_data.get('type') and silo_data['type'].strip():
                silo.silo_type = silo_data['type'].strip()
            # Set silo type if provided via parameter (for backward compatibility)
            elif silo_type:
                silo.silo_type = silo_type.value
                if silo_type == SiloType.REPO:
                    silo.metadata_definition_id = 0

            # Assign the embedding service on creation, when an existing silo still has none
            # (None → value is allowed), or on a LightRAG silo when the caller swaps it — that
            # change is only safe because the vector rebuild re-embeds everything from the
            # graph, so the silo is flagged for regeneration until the rebuild succeeds.
            requested_embedding_id = silo_data.get('embedding_service_id')
            if requested_embedding_id and (
                silo.embedding_service_id is None
                or requested_embedding_id != silo.embedding_service_id
            ):
                new_embedding = SiloRepository.get_embedding_service_by_id(requested_embedding_id, session)
                SiloService.ensure_embedding_service_owned(new_embedding, int(silo_data['app_id']))
                try:
                    ensure_assignable(
                        new_embedding, None, 'embedding_service_id', SERVICE_KIND_EMBEDDING
                    )
                except RetiredServiceAssignmentError as exc:
                    raise ValidationError(str(exc)) from exc
                if silo.embedding_service_id is not None:
                    # Only reachable for LightRAG (immutability is enforced above otherwise).
                    if silo.rebuild_state == 'running':
                        raise ValidationError(
                            "Cannot change the embedding service while a vector rebuild is running."
                        )
                    silo.last_error = (
                        "Embedding service changed: regenerate the vectors to use the new one."
                    )
                    from datetime import datetime  # noqa: WPS433
                    silo.last_error_at = datetime.now()
                silo.embedding_service_id = requested_embedding_id
            
            # Handle metadata definition (output parser) - explicitly handle None to clear it
            parser_key = (
                'output_parser_id' if 'output_parser_id' in silo_data
                else 'metadata_definition_id' if 'metadata_definition_id' in silo_data
                else None
            )
            if parser_key is not None:
                new_parser_id = silo_data[parser_key]
                if new_parser_id and new_parser_id != silo.metadata_definition_id:
                    parser = SiloRepository.get_output_parser_by_id(int(new_parser_id), session)
                    SiloService.ensure_output_parser_owned(parser, int(silo_data['app_id']))
                logger.info(f"Setting metadata_definition_id to: {new_parser_id}")
                silo.metadata_definition_id = new_parser_id

            # Media (video/audio) services: only touched when the caller sends them, so
            # callers that don't manage media never wipe an existing configuration.
            if 'transcription_service_id' in silo_data or 'video_ai_service_id' in silo_data:
                SiloService.apply_media_services(
                    silo,
                    silo_data.get('transcription_service_id', silo.transcription_service_id),
                    silo_data.get('video_ai_service_id', silo.video_ai_service_id),
                    int(silo_data['app_id']),
                    session,
                )

            SiloService.apply_indexing_settings(silo, silo_data)

            # Update silo attributes
            SiloService._update_silo(silo, silo_data)
            
            # Save to database
            session.add(silo)
            session.commit()
            
            logger.info(f"Successfully {'updated' if silo_id else 'created'} silo {silo.silo_id}")
            return silo
        finally:
            if should_close:
                session.close()
    
    @staticmethod
    def apply_indexing_settings(silo: Silo, data: dict) -> None:
        """Apply the indexing fields present in ``data`` (see ``IndexingSettingsInput``).

        Nothing is touched when none is sent, so callers that do not manage indexing
        (and stored values that are no longer valid) never break an unrelated update.
        A ``None`` value keeps the stored value. Only affects what is indexed from now on.
        """
        if not any(key in data for key in ('chunk_size', 'chunk_overlap', 'pdf_loader', 'pdf_loader_options')):
            return
        current_size = silo.chunk_size if silo.chunk_size is not None else DEFAULT_CHUNK_SIZE
        current_overlap = silo.chunk_overlap if silo.chunk_overlap is not None else DEFAULT_CHUNK_OVERLAP
        current_loader = silo.pdf_loader or DEFAULT_PDF_LOADER
        try:
            chunk_size = int(data['chunk_size']) if data.get('chunk_size') is not None else current_size
            chunk_overlap = (
                int(data['chunk_overlap']) if data.get('chunk_overlap') is not None else current_overlap
            )
        except (TypeError, ValueError) as exc:
            raise ValidationError("chunk_size and chunk_overlap must be integers") from exc
        pdf_loader = data.get('pdf_loader') or current_loader
        if data.get('pdf_loader_options') is not None:
            options = data['pdf_loader_options']
        elif pdf_loader != current_loader:
            options = None  # a different loader starts from its own defaults
        else:
            options = silo.pdf_loader_options
        try:
            validate_chunking(chunk_size, chunk_overlap)
            options = normalize_pdf_loader_options(pdf_loader, options)
        except InvalidIndexingConfigError as exc:
            raise ValidationError(str(exc)) from exc
        silo.chunk_size = chunk_size
        silo.chunk_overlap = chunk_overlap
        silo.pdf_loader = pdf_loader
        silo.pdf_loader_options = options

    @staticmethod
    def indexing_detail_fields(silo: Optional[Silo]) -> dict:
        """Indexing fields for a detail response: the silo's settings plus the form catalog."""
        config = IndexingConfig.for_silo(silo)
        return {
            'chunk_size': config.chunk_size,
            'chunk_overlap': config.chunk_overlap,
            'pdf_loader': config.pdf_loader,
            'pdf_loader_options': dict(config.pdf_loader_options),
            'indexing_options': IndexingOptionsSchema.build(),
        }

    @staticmethod
    def ensure_embedding_service_owned(service: Optional[EmbeddingService], app_id: int) -> None:
        """Reject an embedding service that is missing or owned by another app (system services are allowed).

        The message is the same for both cases so it cannot be used to probe other tenants' ids.
        """
        if service is None or (service.app_id is not None and service.app_id != app_id):
            raise ValidationError("embedding_service_id does not exist or does not belong to this app")

    @staticmethod
    def ensure_output_parser_owned(parser: Optional[OutputParser], app_id: int) -> None:
        """Reject an output parser that is missing or owned by another app.

        The message is the same for both cases so it cannot be used to probe other tenants' ids.
        """
        if parser is None or parser.app_id != app_id:
            raise ValidationError("output_parser_id does not exist or does not belong to this app")

    @staticmethod
    def service_warnings(silo: Optional[Silo]) -> List[str]:
        """Recorded failures (rejected key, exhausted quota) of the services this silo indexes with."""
        if not silo:
            return []
        services = (
            silo.embedding_service, silo.transcription_service, silo.video_ai_service,
            silo.extract_service or silo.indexing_service,
        )
        warnings = []
        for service in services:
            if service is not None and service.last_error and service.last_error not in warnings:
                warnings.append(service.last_error)
        return warnings

    @staticmethod
    def media_ai_service_options(
        app_id: int, db: Session, warning_days: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """AI services (app + system) selectable as transcription / video services.

        Each option carries its end-of-service data so the form can flag deprecated / retired ones.
        """
        from repositories.ai_service_repository import AIServiceRepository
        if warning_days is None:
            warning_days = ServiceLifecycleService.warning_days(db)
        services = AIServiceRepository.get_by_app_id(db, app_id) + AIServiceRepository.get_system_services(db)
        return [
            {
                "service_id": s.service_id,
                "name": s.name,
                "provider": getattr(s, "provider", None),
                "supports_video": bool(s.supports_video),
                **ServiceLifecycleService.option_fields(s, warning_days),
            }
            for s in services
        ]

    @staticmethod
    def apply_media_services(
        silo: Silo,
        transcription_service_id: Optional[int],
        video_ai_service_id: Optional[int],
        app_id: int,
        db: Session,
    ) -> None:
        """Set the silo's media services after checking they are usable by this app.

        Both are AIServices of the app (or system services). The video service must
        support video input. None clears a service.
        """
        _check = functools.partial(SiloService._checked_ai_service_id, db, app_id)
        # Both checks run before either field is assigned, so a rejection changes nothing.
        new_transcription = _check(transcription_service_id, "Transcription service", silo.transcription_service_id)
        new_video = _check(
            video_ai_service_id, "Video AI service", silo.video_ai_service_id, needs_video=True
        )
        silo.transcription_service_id = new_transcription
        silo.video_ai_service_id = new_video

    @staticmethod
    def _checked_ai_service_id(
        db: Session, app_id: int, service_id: Optional[int], label: str, current_id: Optional[int],
        needs_video: bool = False,
    ) -> Optional[int]:
        """``service_id`` if it is an AIService of this app (or a system one) that may be assigned.

        Same message for a missing and another app's service, so ids of other tenants can't be probed.
        A retired service is refused unless it is already the current one.
        """
        from models.ai_service import AIService

        if not service_id:
            return None
        service = db.query(AIService).filter(AIService.service_id == int(service_id)).first()
        if service is None or (service.app_id is not None and service.app_id != int(app_id)):
            raise ValidationError(f"{label} {service_id} not found")
        if needs_video and not service.supports_video:
            raise ValidationError(f"{label} {service_id} does not support video")
        try:
            ensure_assignable(service, current_id, label, SERVICE_KIND_AI)
        except RetiredServiceAssignmentError as exc:
            raise ValidationError(str(exc)) from exc
        return service.service_id

    @staticmethod
    def _update_silo(silo: Silo, data: dict):
        """
        Update silo attributes from input data
        
        Args:
            silo: Silo instance to update
            data: Dictionary containing update data
            
        Raises:
            ValidationError: If data validation fails
        """
        # Validate silo name
        name = data['name'].strip() if data['name'] else None
        if not name:
            raise ValidationError("Silo name cannot be empty")
        
        silo.name = name
        silo.description = (data.get('description') or '').strip() or None
        silo.status = data.get('status')
        silo.app_id = data['app_id']
        silo.fixed_metadata = bool(data.get('fixed_metadata', False))
        # Don't override metadata_definition_id here as it's handled above
        # silo.metadata_definition_id = data.get('metadata_definition_id') or None
            
    @staticmethod
    def delete_silo(silo_id: int, db: Session):
        """
        Delete a silo by its ID
        """
        silo = SiloRepository.get_by_id(silo_id, db)
        if silo:
            # Store metadata_definition_id before deleting (avoid DetachedInstanceError)
            metadata_definition_id = silo.metadata_definition_id
            silo_app_id = silo.app_id
            
            SiloService.delete_collection(silo.silo_id, db)
            
            silo.embedding_service_id = None
            db.add(silo)
            db.commit()
            
            # Now delete the silo using repository (its Media rows go with it: ON DELETE CASCADE)
            SiloRepository.delete(silo_id, db)
            SiloService.remove_silo_media_files(silo_id)

            # Finally delete the output parser if it exists
            # (only if it belongs to the silo's app: never delete another tenant's parser)
            if metadata_definition_id:
                output_parser_service = OutputParserService()
                parser = output_parser_service.get_parser_by_id(db, metadata_definition_id)
                if parser is not None and parser.app_id == silo_app_id:
                    output_parser_service.delete_parser(db, metadata_definition_id)
                elif parser is not None:
                    logger.warning(
                        f"Not deleting output parser {metadata_definition_id}: not owned by app {silo_app_id}"
                    )



    '''SILO and DATA Operations'''

    @staticmethod
    def check_silo_collection_exists(silo_id: int, db: Session) -> bool:
        collection_name = COLLECTION_PREFIX + str(silo_id)
        try:
            silo = SiloRepository.get_by_id(silo_id, db)
            if not silo:
                logger.warning("Silo %s not found while checking collection existence", silo_id)
                return False
            return _get_vector_store(silo).collection_exists(collection_name)
        except Exception as exc:
            logger.error(f"Error checking collection for silo {silo_id}: {exc}")
            return False
    
    @staticmethod
    def count_docs_in_silo(silo_id: int, db: Session) -> int:
        collection_name = COLLECTION_PREFIX + str(silo_id)
        try:
            silo = SiloRepository.get_by_id(silo_id, db)
            if not silo:
                logger.warning("Silo %s not found while counting documents", silo_id)
                return 0

            count = _get_vector_store(silo).count_documents(collection_name)
            if count > 0:
                return count

            if _resolve_vector_db_type(silo) == 'LIGHTRAG':
                # LightRAG environments may not expose PGDocStatusStorage
                # tables consistently. When that happens, fall back to the
                # number of successfully indexed source resources recorded in
                # indexing metrics so the silo UI reflects uploaded files.
                metric_count = (
                    db.query(func.count(func.distinct(IndexingMetric.resource_id)))
                    .filter(
                        IndexingMetric.silo_id == silo_id,
                        IndexingMetric.status == 'success',
                        IndexingMetric.resource_id.isnot(None),
                    )
                    .scalar()
                )
                if metric_count:
                    return int(metric_count)

            return 0
        except Exception as exc:
            logger.error(f"Error counting docs in silo {silo_id}: {exc}")
            return 0

    @staticmethod
    def count_docs_with_filter(
        silo_id: int,
        filter_metadata: Optional[dict] = None,
        db: Session = None,
        min_content_length: Optional[int] = None,
        max_content_length: Optional[int] = None,
    ) -> int:
        """
        Count documents in a silo collection, optionally filtered by metadata
        and/or content length. Returns 0 gracefully if the silo or collection
        does not exist.
        """
        silo = SiloRepository.get_by_id(silo_id, db)
        if not silo or not SiloService.check_silo_collection_exists(silo_id, db):
            return 0

        collection_name = COLLECTION_PREFIX + str(silo_id)
        try:
            return _get_vector_store(silo).count_documents(
                collection_name,
                filter_metadata=filter_metadata,
                min_content_length=min_content_length,
                max_content_length=max_content_length,
            )
        except Exception as exc:
            logger.error("count_docs_with_filter error for silo %s: %s", silo_id, exc)
            return 0

    @staticmethod
    def _get_silo_for_indexing(silo_id: int, db: Session):
        """Helper method to get silo and validate it exists"""
        silo = SiloService.get_silo(silo_id, db)
        if not silo:
            logger.error(f"Silo con id {silo_id} no existe")
            raise ValueError(f"Silo with id {silo_id} does not exist")
        return silo

    @staticmethod
    def _create_documents_for_indexing(
        silo_id: int, contents: List[dict], indexing: Optional[IndexingConfig] = None
    ) -> List[Document]:
        """Split each content item into chunks and attach metadata.

        File-upload callers pre-split via ``extract_documents_from_file`` before
        calling ``index_multiple_content`` with the same silo settings, so chunks
        already ≤ chunk_size produce exactly one chunk per input item (idempotent).
        """
        indexing = indexing or IndexingConfig()
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=indexing.chunk_size, chunk_overlap=indexing.chunk_overlap
        )
        documents: List[Document] = []
        for item in contents:
            # silo_id last — a caller-supplied key must not override the parameter.
            base_metadata = {**(item.get('metadata', {})), "silo_id": silo_id}
            chunks = splitter.split_text(item['content'])
            for chunk in chunks:
                documents.append(Document(page_content=chunk, metadata=dict(base_metadata)))
        return documents

    @staticmethod
    def index_single_content(silo_id: int, content: str, metadata: dict, db: Session):
        """Index single content in a silo"""
        SiloService.index_multiple_content(silo_id, [{'content': content, 'metadata': metadata}], db)

    @staticmethod
    def index_multiple_content(silo_id: int, documents: List[dict], db: Session):
        """Index multiple documents in a silo with the corresponding embedding service"""
        logger.info(f"Indexando documentos en silo {silo_id}")
        
        collection_name = COLLECTION_PREFIX + str(silo_id)
        
        # Get silo within this session to avoid detached instance
        silo = SiloRepository.get_by_id(silo_id, db)
        if not silo:
            logger.error(f"Silo con id {silo_id} no existe")
            raise ValueError(f"Silo with id {silo_id} does not exist")
        
        # Get embedding service within the same session
        embedding_service = None
        if silo.embedding_service_id:
            embedding_service = SiloRepository.get_embedding_service_by_id(silo.embedding_service_id, db)
        
        _ensure_embedding_active(embedding_service)
        logger.debug(f"Usando embedding service: {embedding_service.name if embedding_service else 'None'}")
        
        docs = SiloService._create_documents_for_indexing(
            silo_id, documents, IndexingConfig.for_silo(silo)
        )
        _get_vector_store(silo).index_documents(
            collection_name,
            docs,
            embedding_service=embedding_service
        )
        logger.info(f"Documentos indexados correctamente en silo {silo_id}")
        try:
            from services.metadata_values_cache_service import MetadataValuesCacheService  # noqa: PLC0415
            MetadataValuesCacheService.invalidate(silo_id)
        except Exception as _cache_exc:
            logger.warning("metadata_values_cache: invalidation failed after index_multiple_content for silo=%d: %s", silo_id, _cache_exc)

    @staticmethod
    def indexing_config(silo_id: int, db: Session) -> IndexingConfig:
        """The indexing settings of a silo (defaults if it does not exist)."""
        return IndexingConfig.for_silo(SiloRepository.get_by_id(silo_id, db))

    @staticmethod
    def extract_documents_from_file(
        file_path: str,
        file_extension: str,
        base_metadata: dict = None,
        indexing: Optional[IndexingConfig] = None,
        split: bool = True,
    ):
        """
        Extracts (and optionally splits) documents from a file, attaching base metadata.
        Args:
            file_path: Path to the file to extract from
            file_extension: File extension (e.g., '.pdf', '.docx', '.txt')
            base_metadata: Metadata dict to attach to each document
            indexing: The target silo's settings (``IndexingConfig.for_silo``); defaults if omitted.
                Must match the silo the chunks go to, or ``index_multiple_content`` re-splits them.
            split: When True (default, for PGVector/Qdrant), split into ~1000-char
                chunks. When False (LightRAG), return exactly one Document per file
                so LightRAG applies its own token-based chunking
                (``lightrag_chunk_token_size``). PDFs get ``<<<page:N>>>`` marker
                lines embedded in their content. Resource-linked documents
                (anything with a ``resource_id`` in base_metadata) get
                ``id=res{N}`` stamped on that single Document.
        Returns:
            List[Document]: List of Document objects
        """
        from langchain_core.documents import Document
        from langchain_community.document_loaders import Docx2txtLoader, PyMuPDFLoader, TextLoader

        if base_metadata is None:
            base_metadata = {}
        indexing = indexing or IndexingConfig()

        whole_file_id = (
            f"res{base_metadata['resource_id']}"
            if not split and base_metadata.get("resource_id") is not None
            else None
        )

        if file_extension == '.pdf' and not split:
            # LightRAG (split=False) reads whole pages and chunks by tokens itself, so the
            # silo's chunk_size/pdf_loader settings do not apply: pages are folded into one
            # page-marked Document further down.
            docs = PyMuPDFLoader(file_path).load()
        elif file_extension == '.pdf':
            docs = indexing.load_pdf_chunks(file_path)
        else:
            if file_extension == '.docx':
                loader = Docx2txtLoader(file_path)
            elif file_extension in ('.txt', '.md'):
                loader = TextLoader(file_path, encoding='utf-8')
            else:
                logger.error(f"Unsupported file type: {file_extension}")
                raise ValueError(f"Unsupported file type: {file_extension}")
            pages = loader.load()
            if split:
                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=indexing.chunk_size, chunk_overlap=indexing.chunk_overlap
                )
                docs = text_splitter.split_documents(pages)
            else:
                # LightRAG path: DOCX/TXT/MD stay one Document per file.
                docs = pages

        # Clean known PDF extraction artifacts (e.g. @@@@, 64/64/64/...) from
        # each chunk's content, then discard chunks that are empty or still
        # dominated by non-textual characters after cleaning.
        for doc in docs:
            doc.page_content = _clean_chunk_text(doc.page_content)

        original_count = len(docs)
        docs = [doc for doc in docs if _is_meaningful_chunk(doc.page_content)]
        filtered = original_count - len(docs)
        if filtered:
            logger.debug(f"Filtered {filtered} garbage chunk(s) from {file_path}")

        if not split and file_extension == '.pdf':
            # Whole-file PDF path: fold the surviving pages into ONE Document
            # with <<<page:N>>> markers so LightRAG chunks the file once while
            # still being able to attribute each chunk back to its start page
            # (see page_marked_text / strip_page_markers). Page numbers are
            # read from PyMuPDFLoader's own per-Document metadata (0-based, so
            # +1) BEFORE base_metadata is merged in — a caller-supplied "page"
            # key (e.g. CSV extra_metadata) must never shadow the real one.
            # Filtered-out pages just leave gaps in the marker sequence.
            if not docs:
                return []
            from tools.vector_stores.lightrag_store import page_marked_text  # noqa: PLC0415
            # A whole-file Resource Document carries no "page" key of its own
            # (see _source_label_from_metadata's docstring) — the real
            # per-chunk page lives in the chunk id instead. A caller-supplied
            # "page" in base_metadata must be dropped here too, not just kept
            # out of the markers: left in, it would bake a stale "(p. N)"
            # suffix into the citation label that _page_label then never
            # corrects (it only appends a page when one isn't already there).
            whole_file_metadata = {k: v for k, v in base_metadata.items() if k != "page"}
            return [
                Document(
                    page_content=page_marked_text((d.metadata["page"] + 1, d.page_content) for d in docs),
                    metadata=whole_file_metadata,
                    id=whole_file_id,
                )
            ]

        for doc in docs:
            doc.metadata.update(base_metadata)
            # Only add page number if it exists (split=True PDFs carry per-chunk
            # page metadata; DOCX/TXT/MD never do). split=False PDFs return
            # earlier above with page markers instead of this loop.
            if "page" in doc.metadata:
                doc.metadata["page"] = doc.metadata["page"] + 1
        if whole_file_id and len(docs) == 1:
            # Exactly one Document resulted (split=False DOCX/TXT/MD always
            # produce one) — stamp the resource's whole-file id on it. Never
            # stamp more than one Document with the same id: that would
            # silently collapse distinct Documents into one LightRAG document.
            docs[0].id = whole_file_id
            # This id is "res{N}"-shaped (unlike the old doc-<hash> id), so a
            # line that merely looks like a <<<page:N>>> marker in the raw
            # content (plain or HTML-entity-encoded) would otherwise be
            # mistaken for a real page boundary by the page-aware readers —
            # neutralise it the same way page_marked_text does for PDFs.
            from tools.vector_stores.lightrag_store import neutralize_page_text  # noqa: PLC0415
            docs[0].page_content = neutralize_page_text(docs[0].page_content)
        return docs

    @staticmethod
    def update_resource_metadata(resource: Resource, db_session: Session = None):
        """
        Update only the metadata of a resource in the vector database without re-indexing content.
        This is more efficient for operations like moving files between folders.

        Args:
            resource: Resource instance with updated folder information
            db_session: Optional database session to use (if None, creates new session)
        """
        session = db_session if db_session else SessionLocal()
        try:
            resource_with_relations = session.query(Resource).filter(
                Resource.resource_id == resource.resource_id
            ).first()

            if not resource_with_relations:
                logger.error(f"Resource {resource.resource_id} not found for metadata update")
                return

            silo = resource_with_relations.repository.silo
            collection_name = COLLECTION_PREFIX + str(silo.silo_id)

            file_extension = os.path.splitext(resource_with_relations.uri)[1].lower()
            base_metadata = {
                "repository_id": resource_with_relations.repository_id,
                "resource_id": resource_with_relations.resource_id,
                "silo_id": silo.silo_id,
                "name": resource_with_relations.uri,
                "file_type": file_extension,
            }

            if resource_with_relations.folder_id:
                folder_path = FolderService.get_folder_path(resource_with_relations.folder_id, session)
                base_metadata["folder_id"] = resource_with_relations.folder_id
                base_metadata["folder_path"] = folder_path
                base_metadata["ref"] = os.path.join(
                    str(resource_with_relations.repository_id), folder_path, resource_with_relations.uri
                )
            else:
                base_metadata["folder_id"] = None
                base_metadata["folder_path"] = ""
                base_metadata["ref"] = os.path.join(
                    str(resource_with_relations.repository_id), resource_with_relations.uri
                )

            updated = _get_vector_store(silo).update_documents_metadata(
                collection_name,
                filter_metadata={"resource_id": {"$eq": resource.resource_id}},
                metadata_updates=base_metadata,
                replace=True,
            )

            logger.info(
                "Updated metadata for resource %s in collection %s (%s rows)",
                resource.resource_id, collection_name, updated,
            )

        except Exception as e:
            logger.error(f"Error updating resource metadata: {str(e)}")
            raise
        finally:
            if not db_session:
                session.close()

    @staticmethod
    def update_media_metadata(media: Media, db_session: Session = None):
        """
        Update only the metadata of media chunks in the vector database without re-indexing content.
        Updates folder information for all chunks belonging to this media.

        Args:
            media: Media instance with updated folder information
            db_session: Optional database session
        """
        session = db_session if db_session else SessionLocal()
        try:
            media_with_relations = session.query(Media).filter(
                Media.media_id == media.media_id
            ).first()

            if not media_with_relations:
                logger.error(f"Media {media.media_id} not found for metadata update")
                return

            silo = media_with_relations.repository.silo
            collection_name = COLLECTION_PREFIX + str(silo.silo_id)

            metadata_updates = {
                "source_type": media_with_relations.source_type,
                "source_url": media_with_relations.source_url,
                "language": media_with_relations.language,
                "name": media_with_relations.name,
            }

            if media_with_relations.folder_id:
                folder_path = FolderService.get_folder_path(media_with_relations.folder_id, session)
                metadata_updates["folder_id"] = media_with_relations.folder_id
                metadata_updates["folder_path"] = folder_path
            else:
                metadata_updates["folder_id"] = None
                metadata_updates["folder_path"] = ""

            updated = _get_vector_store(silo).update_documents_metadata(
                collection_name,
                filter_metadata={
                    "media_id": {"$eq": media.media_id},
                    "content_type": {"$eq": "media_chunk"},
                },
                metadata_updates=metadata_updates,
                replace=False,
            )

            logger.info(
                "Updated metadata for media %s in collection %s (%s chunks)",
                media.media_id, collection_name, updated,
            )

        except Exception as e:
            logger.error(f"Error updating media metadata: {str(e)}")
            raise
        finally:
            if not db_session:
                session.close()

    @staticmethod
    def count_resource_chunks(resource: Resource) -> int:
        """Return the number of document chunks that would be extracted from a resource.

        Uses the same extraction path as index_resource but discards the result.
        Returns 0 on any error so the caller can continue safely.
        """
        session = SessionLocal()
        resource_with_relations = None
        call_stack = ExitStack()
        try:
            resource_with_relations = session.query(Resource).filter(Resource.resource_id == resource.resource_id).first()
            if not resource_with_relations:
                return 0

            if resource_with_relations.folder_id:
                from services.folder_service import FolderService
                folder_path = FolderService.get_folder_path(resource_with_relations.folder_id, session)
                path = os.path.join(REPO_BASE_FOLDER, str(resource_with_relations.repository_id), folder_path, resource_with_relations.uri)
            else:
                path = os.path.join(REPO_BASE_FOLDER, str(resource_with_relations.repository_id), resource_with_relations.uri)

            file_extension = os.path.splitext(resource_with_relations.uri)[1].lower()
            silo = resource_with_relations.repository.silo
            is_lightrag = getattr(silo, 'vector_db_type', None) == 'LIGHTRAG'

            docs = SiloService.extract_documents_from_file(
                path, file_extension, {}, IndexingConfig.for_silo(silo), split=not is_lightrag,
            )
            if not docs:
                return 0
            # One unit = one chunk that will be fed to the vector store: for
            # LightRAG that's an estimated token-window chunk count (it chunks
            # internally, so we feed it one whole-file Document, PDFs
            # page-marked, via split=False); for the other backends it's a
            # pre-split chunk (len(docs)).
            if is_lightrag:
                from tools.vector_stores.lightrag_store import strip_page_markers  # noqa: PLC0415
                size = silo.lightrag_chunk_token_size or 1200
                overlap = (
                    silo.lightrag_chunk_overlap_token_size
                    if silo.lightrag_chunk_overlap_token_size is not None
                    else 100
                )
                # ponytail: estimate only — ignores strategy P's own 2000-token
                # default, V's semantic splitting, and any CHUNK_* env var
                # overrides; the real count is corrected once LightRAG actually
                # chunks the file (step_006's per-chunk progress callback).
                return sum(
                    _chunks_from_tokens(_count_tokens(strip_page_markers(d.page_content)[0]), size, overlap)
                    for d in docs
                )
            return len(docs)
        except Exception:
            return 0
        finally:
            session.close()

    @staticmethod
    def index_resource(resource: Resource, index_batch: Optional[str] = None, progress_callback=None) -> str:
        """Index a resource into its silo's vector store.

        Every chunk is stamped with ``index_batch`` (generated if not supplied) so a
        later reindex can delete only the stale chunks. Returns the batch used.
        """
        index_batch = index_batch or uuid.uuid4().hex
        session = SessionLocal()
        resource_with_relations = None
        call_stack = ExitStack()
        try:
            resource_with_relations = session.query(Resource).filter(Resource.resource_id == resource.resource_id).first()
            if not resource_with_relations:
                logger.error(f"Resource {resource.resource_id} not found for indexing")
                return index_batch

            # Set from the loaded resource (no lazy loading of the caller's instance).
            call_stack.enter_context(service_call_context(
                channel="repository_indexing",
                app_id=getattr(resource_with_relations.repository, "app_id", None),
                resource_type="resource",
                resource_id=resource_with_relations.resource_id,
            ))

            # Fail before extracting documents when the embedding service is retired.
            try:
                _ensure_embedding_active(resource_with_relations.repository.silo.embedding_service)
            except ServiceRetiredError as exc:
                SiloService._set_index_status(resource_with_relations, session, exc.message)
                raise ResourceIndexingError(exc.message) from exc

            collection_name = COLLECTION_PREFIX + str(resource_with_relations.repository.silo_id)

            if resource_with_relations.folder_id:
                from services.folder_service import FolderService
                folder_path = FolderService.get_folder_path(resource_with_relations.folder_id, session)
                path = os.path.join(REPO_BASE_FOLDER, str(resource_with_relations.repository_id), folder_path, resource_with_relations.uri)
            else:
                path = os.path.join(REPO_BASE_FOLDER, str(resource_with_relations.repository_id), resource_with_relations.uri)

            file_extension = os.path.splitext(resource_with_relations.uri)[1].lower()

            base_metadata = {
                "repository_id": resource_with_relations.repository_id,
                "resource_id": resource_with_relations.resource_id,
                "silo_id": resource_with_relations.repository.silo_id,
                "name": resource_with_relations.uri,
                "file_type": file_extension,
                INDEX_BATCH_FIELD: index_batch,
            }

            if resource_with_relations.folder_id:
                from services.folder_service import FolderService
                folder_path = FolderService.get_folder_path(resource_with_relations.folder_id, session)
                base_metadata["folder_id"] = resource_with_relations.folder_id
                base_metadata["folder_path"] = folder_path
                base_metadata["ref"] = os.path.join(str(resource_with_relations.repository_id), folder_path, resource_with_relations.uri)
            else:
                base_metadata["folder_id"] = None
                base_metadata["folder_path"] = ""
                base_metadata["ref"] = os.path.join(str(resource_with_relations.repository_id), resource_with_relations.uri)

            if resource_with_relations.extra_metadata:
                base_metadata = {**resource_with_relations.extra_metadata, **base_metadata}

            # LightRAG chunks internally by token size, so feed it whole
            # pages/files; other backends still need pre-split chunks.
            _is_lightrag = getattr(resource_with_relations.repository.silo, 'vector_db_type', None) == 'LIGHTRAG'
            docs = SiloService.extract_documents_from_file(
                path, file_extension, base_metadata,
                IndexingConfig.for_silo(resource_with_relations.repository.silo),
                split=not _is_lightrag,
            )

            if not docs:
                logger.warning(f"No content extracted from resource {resource_with_relations.resource_id} ({resource_with_relations.uri}). The file may be empty or contain only images/scans without text.")
                message = "No text could be extracted from this file. It may be empty or a scanned document without a text layer."
                SiloService._set_index_status(resource_with_relations, session, message)
                raise ResourceNotIndexableError(message)

            silo_id = resource_with_relations.repository.silo_id
            embedding_service = resource_with_relations.repository.silo.embedding_service

            if not embedding_service:
                logger.warning(f"Silo {silo_id} has no embedding service, skipping indexing for resource {resource_with_relations.resource_id}")
                message = "The repository's silo has no embedding service configured."
                SiloService._set_index_status(resource_with_relations, session, message)
                raise ResourceNotIndexableError(message)

            silo = resource_with_relations.repository.silo
            app_id = silo.app_id
            silo_id = silo.silo_id
            resource_id = resource_with_relations.resource_id
            content_ref = resource_with_relations.uri
            ai_service = silo.embedding_service  # embedding_service for model name lookup

            # Resolve LLM service for model name (LightRAG only)
            vector_store = _get_vector_store(silo)

            # ----- Metric scaffolding -----
            from repositories.indexing_metric_repository import IndexingMetricRepository
            from services.pricing_service import PricingService

            _metric_kwargs: dict = {}
            _index_failed = False

            try:
                # Index all chunks in one call (batch is more efficient for most backends)
                usage = vector_store.index_documents(
                    collection_name,
                    docs,
                    embedding_service,
                    progress_callback=progress_callback,
                )
            except Exception as exc:
                _index_failed = True
                _metric_kwargs["status"] = "failed"
                error = classify_provider_error(exc, f"Embedding service '{embedding_service.name}'", step="Indexing")
                ServiceHealthService.record_failure(EmbeddingService, embedding_service, error)
                SiloService._set_index_status(resource_with_relations, session, error.message)
                logger.error(f"Error indexing resource {resource_id}: {exc}")
                # Wrap so the outer handler stores the specific message instead of
                # reclassifying with the generic "Indexing" label over it.
                raise ResourceIndexingError(error.message) from exc
            else:
                # Before the status commit expires the loaded instances.
                ServiceHealthService.record_success(EmbeddingService, embedding_service)
                SiloService._set_index_status(resource_with_relations, session, None)
                _metric_kwargs["status"] = "success"
                if usage and isinstance(usage, dict):
                    _metric_kwargs.update({
                        "prompt_tokens": usage.get("prompt_tokens", 0),
                        "completion_tokens": usage.get("completion_tokens", 0),
                        "total_tokens": usage.get("total_tokens", 0),
                        "tokens_source": usage.get("tokens_source", "estimated"),
                        "llm_calls": usage.get("llm_calls", 0),
                        "duration_seconds": usage.get("duration_seconds"),
                        "embedding_tokens": usage.get("embedding_tokens") or None,
                    })
                    # Attempt to resolve cost via PricingService
                    try:
                        # Resolve the primary LLM model name from the LightRAG
                        # role services (extract > indexing fallback).
                        lightrag_ai_service = (
                            getattr(silo, "extract_service", None)
                            or getattr(silo, "indexing_service", None)
                        )
                        model_name = getattr(lightrag_ai_service, "description", None)
                        emb_model_name = getattr(embedding_service, "description", None)
                        _metric_kwargs["model_name"] = model_name
                        _metric_kwargs["embedding_model_name"] = emb_model_name

                        total_cost = 0.0
                        has_cost = False

                        if model_name:
                            pricing = PricingService.get_llm_pricing(session, model_name)
                            if pricing and _metric_kwargs.get("total_tokens"):
                                input_per_1m, output_per_1m = pricing
                                total_cost += (
                                    _metric_kwargs["prompt_tokens"] / 1_000_000 * input_per_1m
                                    + _metric_kwargs["completion_tokens"] / 1_000_000 * output_per_1m
                                )
                                has_cost = True

                        emb_tokens = _metric_kwargs.get("embedding_tokens") or 0
                        if emb_model_name and emb_tokens:
                            emb_pricing = PricingService.get_embedding_pricing(session, emb_model_name)
                            if emb_pricing:
                                total_cost += emb_tokens / 1_000_000 * emb_pricing
                                has_cost = True

                        if has_cost:
                            _metric_kwargs["cost"] = round(total_cost, 8)
                            _metric_kwargs["currency"] = "USD"
                    except Exception as pricing_exc:
                        logger.debug(f"Could not resolve pricing for metric: {pricing_exc}")

            finally:
                # Persist metric regardless of success/failure
                try:
                    metric_record = IndexingMetricRepository.create(
                        session,
                        app_id=app_id,
                        silo_id=silo_id,
                        resource_id=resource_id,
                        content_ref=content_ref,
                        **_metric_kwargs,
                    )
                    session.flush()
                    logger.debug(
                        "Persisted IndexingMetric %s for resource %s (status=%s, tokens=%s)",
                        metric_record.metric_id,
                        resource_id,
                        _metric_kwargs.get("status"),
                        _metric_kwargs.get("total_tokens", 0),
                    )
                except Exception as metric_exc:
                    logger.warning(f"Failed to persist indexing metric for resource {resource_id}: {metric_exc}")

            if not _index_failed:
                logger.info(
                    "Indexed resource %s in silo %s (%s chunks)",
                    resource_id,
                    silo_id,
                    len(docs),
                )
                try:
                    from services.metadata_values_cache_service import MetadataValuesCacheService
                    MetadataValuesCacheService.invalidate(silo_id)
                except Exception as _cache_exc:
                    logger.warning("metadata_values_cache: invalidation failed after index_resource for silo=%d: %s", silo_id, _cache_exc)
        except ResourceIndexingError as e:
            # Outcome already stored on the resource.
            if isinstance(e.__cause__, ServiceRetiredError):
                raise  # already logged once (WARNING) by ensure_service_active
            logger.exception(f"Error indexing resource {resource.resource_id}: {e}")
            raise
        except Exception as e:
            logger.exception(f"Error indexing resource {resource.resource_id}: {e}")
            message = classify_provider_error(e, "Indexing", step="Indexing").message
            if resource_with_relations is not None:
                SiloService._set_index_status(resource_with_relations, session, message)
            raise ResourceIndexingError(message) from e
        finally:
            call_stack.close()
            session.close()

        return index_batch

    @staticmethod
    def extract_resource_documents(resource: Resource, index_batch: Optional[str] = None) -> tuple:
        """Extract a resource's pages into Documents, WITHOUT touching LightRAG.

        Pure CPU + DB work (PDF text extraction, metadata assembly), split out
        of ``enqueue_resource`` so a feeder can run it in a worker thread while
        the LightRAG pipeline keeps running: the enqueue itself must happen on
        the pipeline's own event loop (calling the sync path from a thread would
        build a second loop and resurrect the "Future attached to a different
        loop" failure), but this half is safe anywhere.

        Returns ``(index_batch, docs)``; ``docs`` is empty when there is nothing
        to index (no text layer, no embedding service configured).
        """
        index_batch = index_batch or uuid.uuid4().hex
        session = SessionLocal()
        try:
            resource_with_relations = session.query(Resource).filter(Resource.resource_id == resource.resource_id).first()
            if not resource_with_relations:
                logger.error(f"Resource {resource.resource_id} not found for enqueueing")
                return index_batch, {}

            collection_name = COLLECTION_PREFIX + str(resource_with_relations.repository.silo_id)

            if resource_with_relations.folder_id:
                from services.folder_service import FolderService
                folder_path = FolderService.get_folder_path(resource_with_relations.folder_id, session)
                path = os.path.join(REPO_BASE_FOLDER, str(resource_with_relations.repository_id), folder_path, resource_with_relations.uri)
            else:
                path = os.path.join(REPO_BASE_FOLDER, str(resource_with_relations.repository_id), resource_with_relations.uri)

            file_extension = os.path.splitext(resource_with_relations.uri)[1].lower()

            base_metadata = {
                "repository_id": resource_with_relations.repository_id,
                "resource_id": resource_with_relations.resource_id,
                "silo_id": resource_with_relations.repository.silo_id,
                "name": resource_with_relations.uri,
                "file_type": file_extension,
                INDEX_BATCH_FIELD: index_batch,
            }

            if resource_with_relations.folder_id:
                from services.folder_service import FolderService
                folder_path = FolderService.get_folder_path(resource_with_relations.folder_id, session)
                base_metadata["folder_id"] = resource_with_relations.folder_id
                base_metadata["folder_path"] = folder_path
                base_metadata["ref"] = os.path.join(str(resource_with_relations.repository_id), folder_path, resource_with_relations.uri)
            else:
                base_metadata["folder_id"] = None
                base_metadata["folder_path"] = ""
                base_metadata["ref"] = os.path.join(str(resource_with_relations.repository_id), resource_with_relations.uri)

            if resource_with_relations.extra_metadata:
                base_metadata = {**resource_with_relations.extra_metadata, **base_metadata}

            docs = SiloService.extract_documents_from_file(
                path, file_extension, base_metadata, split=False,
            )
            if not docs:
                logger.warning(f"No content extracted from resource {resource_with_relations.resource_id} ({resource_with_relations.uri}). The file may be empty or contain only images/scans without text.")
                return index_batch, {}

            silo = resource_with_relations.repository.silo
            embedding_service = silo.embedding_service
            if not embedding_service:
                logger.warning(f"Silo {silo.silo_id} has no embedding service, skipping enqueue for resource {resource_with_relations.resource_id}")
                return index_batch, {}

            return index_batch, docs
        except Exception as e:
            logger.error(f"Error extracting resource {resource.resource_id}: {str(e)}")
            raise
        finally:
            session.close()

    @staticmethod
    def split_documents_for_lightrag(documents) -> tuple:
        """``(texts, file_paths, ids)`` for *documents* — see the store's helper."""
        from tools.vector_stores.lightrag_store import documents_to_lightrag_payload
        return documents_to_lightrag_payload(documents)

    @staticmethod
    def enqueue_resource(resource: Resource, index_batch: Optional[str] = None) -> tuple:
        """Extract *and* enqueue a resource into its silo's LightRAG workspace.

        The synchronous convenience wrapper: extraction plus enqueue, no LLM
        calls. Use it from ordinary sync code; a feeder running beside a live
        pipeline must instead call ``extract_resource_documents`` in a thread
        and enqueue on the pipeline's loop (see ``LightRAGStore`` feed docs).

        Only meaningful for LightRAG silos; callers must check
        ``vector_db_type == 'LIGHTRAG'`` before using this path.

        Returns ``(index_batch, doc_ids_by_resource)`` — the latter empty when
        nothing was extracted.
        """
        index_batch, docs = SiloService.extract_resource_documents(resource, index_batch)
        if not docs:
            return index_batch, {}
        session = SessionLocal()
        try:
            resource_with_relations = session.query(Resource).filter(
                Resource.resource_id == resource.resource_id
            ).first()
            silo = resource_with_relations.repository.silo
            collection_name = COLLECTION_PREFIX + str(silo.silo_id)
            vector_store = _get_vector_store(silo)
            return index_batch, vector_store.enqueue_documents(
                collection_name, docs, silo.embedding_service,
            )
        finally:
            session.close()

    @staticmethod
    def process_enqueued_batch(
        silo_id: int, doc_ids_by_resource: dict, progress_callback=None, should_cancel=None,
        retry_failed: bool = False, feed=None, window: int = 3,
    ) -> dict:
        """Process everything enqueued via ``enqueue_resource`` for *silo_id* in ONE run.

        See ``LightRAGStore.process_enqueued_documents`` for why batching like
        this (instead of one enqueue+process cycle per resource) is what lets
        ``MAX_PARALLEL_INSERT``/``MAX_ASYNC_LLM`` reach their configured
        concurrency across resources.

        Logs a SINGLE ``indexing_metric`` row for the whole batch
        (``resource_id=None``) instead of one per resource — token/cost usage
        cannot be attributed to a single resource when their chunks were
        extracted concurrently by the same LightRAG pipeline run.

        ``should_cancel()`` is polled while the batch runs; returning True stops
        it early, keeping whatever finished (see
        ``LightRAGStore.process_enqueued_documents``). The metric row is still
        written, so a cancelled run's token spend is not lost.

        ``retry_failed`` asks LightRAG to retry pages left FAILED by a previous
        run — required for a resume to actually recover a cancelled batch.

        Returns ``{resource_id: {"processed": N, "failed": N, "total": N}, ...}``
        (the ``"_usage"`` key from the store is consumed here, not returned).
        """
        session = SessionLocal()
        try:
            silo = SiloRepository.get_by_id(silo_id, session)
            if not silo:
                logger.error(f"Silo {silo_id} not found for batch processing")
                return {}

            collection_name = COLLECTION_PREFIX + str(silo_id)
            vector_store = _get_vector_store(silo)

            from repositories.indexing_metric_repository import IndexingMetricRepository
            from services.pricing_service import PricingService

            result = vector_store.process_enqueued_documents(
                collection_name, doc_ids_by_resource,
                progress_callback=progress_callback,
                should_cancel=should_cancel,
                retry_failed=retry_failed,
                feed=feed,
                window=window,
            )
            usage = result.pop("_usage", {}) or {}

            _metric_kwargs: dict = {"status": "success"}
            if usage:
                _metric_kwargs.update({
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                    "total_tokens": usage.get("total_tokens", 0),
                    "tokens_source": usage.get("tokens_source", "estimated"),
                    "llm_calls": usage.get("llm_calls", 0),
                    "duration_seconds": usage.get("duration_seconds"),
                    "embedding_tokens": usage.get("embedding_tokens") or None,
                })
                try:
                    embedding_service = silo.embedding_service
                    lightrag_ai_service = (
                        getattr(silo, "extract_service", None)
                        or getattr(silo, "indexing_service", None)
                    )
                    model_name = getattr(lightrag_ai_service, "description", None)
                    emb_model_name = getattr(embedding_service, "description", None)
                    _metric_kwargs["model_name"] = model_name
                    _metric_kwargs["embedding_model_name"] = emb_model_name

                    total_cost = 0.0
                    has_cost = False
                    if model_name:
                        pricing = PricingService.get_llm_pricing(session, model_name)
                        if pricing and _metric_kwargs.get("total_tokens"):
                            input_per_1m, output_per_1m = pricing
                            total_cost += (
                                _metric_kwargs["prompt_tokens"] / 1_000_000 * input_per_1m
                                + _metric_kwargs["completion_tokens"] / 1_000_000 * output_per_1m
                            )
                            has_cost = True

                    emb_tokens = _metric_kwargs.get("embedding_tokens") or 0
                    if emb_model_name and emb_tokens:
                        emb_pricing = PricingService.get_embedding_pricing(session, emb_model_name)
                        if emb_pricing:
                            total_cost += emb_tokens / 1_000_000 * emb_pricing
                            has_cost = True

                    if has_cost:
                        _metric_kwargs["cost"] = round(total_cost, 8)
                        _metric_kwargs["currency"] = "USD"
                except Exception as pricing_exc:
                    logger.debug(f"Could not resolve pricing for batch metric: {pricing_exc}")

            try:
                metric_record = IndexingMetricRepository.create(
                    session,
                    app_id=silo.app_id,
                    silo_id=silo_id,
                    resource_id=None,
                    # result, not doc_ids_by_resource: the feeder supplies the
                    # documents as slots free up, so the dict passed in is empty
                    # and this read "batch of 0 resource(s)".
                    content_ref=f"batch of {len(result)} resource(s)",
                    **_metric_kwargs,
                )
                session.flush()
                logger.debug(
                    "Persisted batch IndexingMetric %s for silo %s (tokens=%s)",
                    metric_record.metric_id, silo_id, _metric_kwargs.get("total_tokens", 0),
                )
            except Exception as metric_exc:
                logger.warning(f"Failed to persist batch indexing metric for silo {silo_id}: {metric_exc}")

            try:
                from services.metadata_values_cache_service import MetadataValuesCacheService
                MetadataValuesCacheService.invalidate(silo_id)
            except Exception as _cache_exc:
                logger.warning("metadata_values_cache: invalidation failed after process_enqueued_batch for silo=%d: %s", silo_id, _cache_exc)

            return result
        finally:
            session.close()

    @staticmethod
    def _set_index_status(resource: Resource, session: Session, error: Optional[str]) -> None:
        """Record the outcome of indexing ``resource``: ``error`` is None on success.

        Never raises: failing to store the outcome must not hide the indexing result itself.
        """
        try:
            resource.status = RESOURCE_STATUS_ERROR if error else RESOURCE_STATUS_INDEXED
            resource.error_message = error
            session.commit()
        except Exception as exc:
            session.rollback()
            logger.warning(f"Could not store indexing status of resource {resource.resource_id}: {exc}")

    @staticmethod
    def _delete_resource_chunks(resource_id: int, collection_name: str, silo) -> None:
        """Delete all vector chunks for a resource. Propagates vector-store exceptions.

        Single authoritative point for the ``resource_id`` filter; both
        ``delete_resource`` (tolerant) and ``reindex_resource`` (fail-fast) delegate here.
        """
        embedding_service = silo.embedding_service
        _get_vector_store(silo).delete_documents(
            collection_name,
            ids={"resource_id": {"$eq": resource_id}},
            embedding_service=embedding_service,
        )

    @staticmethod
    def reindex_resource(resource: Resource) -> None:
        """Re-index a resource using index-then-swap (no empty-collection window).

        The fresh batch is written first; only after it succeeds are the resource's
        other chunks deleted. If indexing fails, the previous chunks are untouched
        (worst case: transient duplicates that the next successful reindex resolves —
        never zero chunks).

        Raises:
            ValueError: If the silo has no embedding service configured.
            Exception: If the vector-store delete/index fails.
        """
        session = SessionLocal()
        try:
            resource_with_relations = session.scalars(
                select(Resource).where(Resource.resource_id == resource.resource_id)
            ).first()

            if not resource_with_relations:
                logger.warning(
                    "reindex_resource: resource %s not found in database; aborting",
                    resource.resource_id,
                )
                return

            silo = resource_with_relations.repository.silo
            silo_id = resource_with_relations.repository.silo_id

            if not silo or not silo.embedding_service:
                raise ValueError(f"Silo {silo_id} has no embedding service configured")

            # Capture everything needed for the swap before the session closes.
            collection_name = COLLECTION_PREFIX + str(silo_id)
            embedding_service = silo.embedding_service
            vector_store = _get_vector_store(silo)
        finally:
            session.close()

        # 1) Write the fresh batch first — previous chunks remain searchable meanwhile.
        new_batch = SiloService.index_resource(resource)

        # 2) Swap: drop this resource's chunks that are not the fresh batch.
        logger.info(
            "reindex_resource: swapping stale chunks for resource %s in collection %s (batch %s)",
            resource.resource_id, collection_name, new_batch,
        )
        vector_store.delete_documents_excluding(
            collection_name,
            filter_metadata={"resource_id": {"$eq": resource.resource_id}},
            exclude={INDEX_BATCH_FIELD: new_batch},
            embedding_service=embedding_service,
        )

    @staticmethod
    def index_media_chunk(chunk: dict, media: Media, db: Session = None):
        """
        Index a single media chunk in the vector database using chunk data dict and the Media instance.

        `chunk` should be a dict with keys: `text`, `start_time`, `end_time`, `chunk_index` and optionally `chunk_id`.
        The chunk information will be stored inside the embedding metadata (no DB row required).
        """
        if not media:
            logger.error("Media not provided for chunk indexing")
            return

        silo = media.silo
        collection_name = COLLECTION_PREFIX + str(media.silo_id)
        folder_path = FolderService.get_folder_path(media.folder_id, db) if media.folder_id else ""
        file_ext = os.path.splitext(media.file_path)[1] if media.file_path else ""

        # Caller metadata (public API) first, so the system keys below always win.
        metadata = dict(media.custom_metadata or {})

        # Build metadata from chunk dict and media
        chunk_type = chunk.get('chunk_type', 'audio')  # 'audio' or 'visual'
        metadata.update({
            "repository_id": media.repository_id,
            "media_id": media.media_id,
            "silo_id": media.silo_id,
            "content_type": "media_chunk",
            "chunk_type": chunk_type,
            
            # Chunk-specific data
            "chunk_index": chunk.get('chunk_index'),
            "start_time": chunk.get('start_time'),
            "end_time": chunk.get('end_time'),
            "duration": chunk.get('end_time', 0) - chunk.get('start_time', 0),
            
            # Media file information
            "name": media.name,
            "source_type": media.source_type,
            "source_url": media.source_url,
            "language": media.language,
            "file_type": file_ext.lower() or None,
            # Silo media files are deleted once indexed: keep the original name, not a dead path.
            "source": media.file_path if media.repository_id else f"{media.name}{file_ext}",
            "processing_mode": media.processing_mode or "basic",
            
            # Folder information
            "folder_id": media.folder_id,
            "folder_path": folder_path,

            # Reference path (similar to resource 'ref'); silo-only media has no repository folder.
            "ref": (
                os.path.join(str(media.repository_id), folder_path, f"{media.media_id}{file_ext}")
                if media.repository_id else f"silo_media/{media.silo_id}/{media.media_id}{file_ext}"
            ).replace("\\", "/"),

            # Media metadata
            "media_duration": media.duration
        })

        # Create Document and index
        page_content = chunk.get('text', '')
        
        doc = Document(
            page_content=page_content,
            metadata=metadata
        )

        embedding_service = silo.embedding_service if silo else None
        if not embedding_service:
            logger.warning(f"Silo {media.silo_id} has no embedding service, skipping indexing for media {media.media_id}")
            return

        _ensure_embedding_active(embedding_service)

        try:
            _get_vector_store(silo).index_documents(
                collection_name,
                [doc],
                embedding_service
            )
            logger.info(f"Indexed media chunk (media {media.media_id}) in silo {media.silo_id}")
            try:
                from services.metadata_values_cache_service import MetadataValuesCacheService
                MetadataValuesCacheService.invalidate(media.silo_id)
            except Exception as _cache_exc:
                logger.warning("metadata_values_cache: invalidation failed after index_media_chunk for silo=%d: %s", media.silo_id, _cache_exc)
        except ServiceRetiredError:
            raise
        except Exception as e:
            logger.error(f"Error indexing media chunk for media {media.media_id}: {str(e)}")
            raise

    @staticmethod
    def delete_media(media: Media):
        """Delete all chunks for a media"""
        logger.info(f"Eliminando recurso {media.media_id} del silo {media.silo_id}")
        collection_name = COLLECTION_PREFIX + str(media.silo_id)
        
        # For resource operations, we need a fresh session since this might be called from other contexts
        session = SessionLocal()
        try:
            # Load silo within the session to avoid detached instance issues
            silo = SiloRepository.get_by_id(media.silo_id, session)
            if not silo:
                logger.error(f"Silo no encontrado para la media {media.media_id}")
                return

            # Check if silo has embedding service
            if not silo.embedding_service:
                logger.warning(f"Silo {silo.silo_id} has no embedding service, skipping vector deletion for media {media.media_id}")
                return

            _get_vector_store(silo).delete_documents(
                collection_name,
                ids={"media_id": {"$eq": media.media_id}},
                embedding_service=silo.embedding_service
            )
        except Exception as e:
            logger.error(f"Error deleting media {media.media_id} from vector store: {str(e)}")
            # Don't raise the exception - allow the media to be deleted from database and disk
        finally:
            session.close()

    @staticmethod
    def delete_lightrag_resource_document(resource: Resource) -> str:
        """Strict graph delete for the LightRAG single-file delete only.

        The caller must hold ``silo_indexing_lock``. Unlike the tolerant ``delete_resource`` this
        never swallows errors.

        Args:
            resource: Resource whose document is removed from the silo's knowledge graph.

        Returns:
            The library ``DeletionResult.status`` (success | not_found | not_allowed | fail).

        Raises:
            ValueError: If the silo has no embedding service.
        """
        silo = resource.repository.silo
        if not silo.embedding_service:
            raise ValueError(f"Silo {silo.silo_id} has no embedding service")
        # Also ends the owning session's read transaction before any LightRAG work.
        store = _get_vector_store(silo)
        outcome = store.delete_resource_document(COLLECTION_PREFIX + str(silo.silo_id), resource.resource_id)
        if outcome in ("success", "not_found"):
            try:
                from services.metadata_values_cache_service import MetadataValuesCacheService
                MetadataValuesCacheService.invalidate(silo.silo_id)
            except Exception as _cache_exc:
                logger.warning(
                    "metadata_values_cache: invalidation failed after delete_lightrag_resource_document "
                    "for silo=%d: %s", silo.silo_id, _cache_exc,
                )
        return outcome

    @staticmethod
    def has_legacy_lightrag_documents(resource: Resource) -> bool:
        """True if the resource was indexed with a legacy shape that a single-file delete would miss.

        The caller must hold ``silo_indexing_lock`` (the file delete's own lock).
        """
        silo = resource.repository.silo
        store = _get_vector_store(silo)
        return store.has_legacy_documents(COLLECTION_PREFIX + str(silo.silo_id), resource.resource_id, resource.uri)

    @staticmethod
    def wipe_lightrag_workspace(silo: Silo) -> None:
        """Strict wipe of the silo's LightRAG workspace, then reset its derived state.

        The caller must hold ``silo_indexing_lock``. Never reports "nothing to delete": a rag that
        cannot be built is a failure. Resource rows and files are not touched. The reset (entity-name
        variants and caches) runs only after a successful wipe and never fails the operation. Only this
        worker's caches are reset; other workers' caches expire within their TTL (60 s variant names,
        600 s metadata values).

        Args:
            silo: LightRAG silo to wipe.

        Raises:
            ServiceRetiredError: A retired LLM role (expected; logged by the caller's mapping).
            Exception: Any other build or wipe failure (including RuntimeError for a refused wipe) is
                logged here at ERROR and re-raised.
        """
        silo_id = silo.silo_id
        try:
            # Also ends the owning session's read transaction before any LightRAG work.
            store = _get_vector_store(silo)
            store.wipe_workspace(COLLECTION_PREFIX + str(silo_id))
        except ServiceRetiredError:
            raise
        except Exception:
            logger.error("lightrag wipe failed for silo=%d", silo_id, exc_info=True)
            raise

        from repositories.entity_name_variant_repository import EntityNameVariantRepository  # noqa: PLC0415
        from services.metadata_values_cache_service import MetadataValuesCacheService  # noqa: PLC0415
        from tools.vector_stores.lightrag_store import invalidate_variant_name_cache  # noqa: PLC0415

        db = None
        try:
            db = SessionLocal()
            deleted = EntityNameVariantRepository.delete_by_silo(silo_id, db)
            logger.info("lightrag wipe: silo=%d variants_deleted=%d", silo_id, deleted)
        except Exception:
            # delete_by_silo rolls back its own failures.
            logger.error("lightrag wipe: entity-name variant cleanup failed for silo=%d", silo_id, exc_info=True)
        finally:
            if db is not None:
                db.close()
        for name, reset in (
            ("variant-name cache", invalidate_variant_name_cache),
            ("metadata-values cache", MetadataValuesCacheService.invalidate),
        ):
            try:
                reset(silo_id)
            except Exception:
                logger.error("lightrag wipe: %s invalidation failed for silo=%d", name, silo_id, exc_info=True)

    @staticmethod
    def delete_resource(resource: Resource):
        """
        Delete a resource using its silo's embedding service
        """
        logger.info(f"Eliminando recurso {resource.resource_id} del silo {resource.repository.silo_id}")
        collection_name = COLLECTION_PREFIX + str(resource.repository.silo_id)
        
        # For resource operations, we need a fresh session since this might be called from other contexts
        session = SessionLocal()
        try:
            # Load silo within the session to avoid detached instance issues
            silo = SiloRepository.get_by_id(resource.repository.silo_id, session)
            if not silo:
                logger.error(f"Silo no encontrado para el recurso {resource.resource_id}")
                return

            # Check if silo has embedding service
            if not silo.embedding_service:
                logger.warning(f"Silo {silo.silo_id} has no embedding service, skipping vector deletion for resource {resource.resource_id}")
                return

            SiloService._delete_resource_chunks(resource.resource_id, collection_name, silo)
            # Only reached when _delete_resource_chunks succeeded — safe to invalidate.
            try:
                from services.metadata_values_cache_service import MetadataValuesCacheService
                MetadataValuesCacheService.invalidate(silo.silo_id)
            except Exception as _cache_exc:
                logger.warning("metadata_values_cache: invalidation failed after delete_resource for silo=%d: %s", silo.silo_id, _cache_exc)
        except Exception as e:
            logger.error(f"Error deleting resource {resource.resource_id} from vector store: {str(e)}")
            # Don't raise the exception - allow the resource to be deleted from database and disk
        finally:
            session.close()

    @staticmethod
    def delete_url(silo_id: int, url: str, db: Session):
        """
        Delete a resource using its silo's embedding service
        """
        logger.info(f"Eliminando URL {url} del silo {silo_id}")
        collection_name = COLLECTION_PREFIX + str(silo_id)
        
        # Get silo within this session to avoid detached instance
        silo = SiloRepository.get_by_id(silo_id, db)
        if not silo:
            logger.error(f"Silo no encontrado para la url {url}")
            return

        # Get embedding service within the same session
        embedding_service = None
        if silo.embedding_service_id:
            embedding_service = SiloRepository.get_embedding_service_by_id(silo.embedding_service_id, db)
        
        _get_vector_store(silo).delete_documents(
            collection_name,
            ids={"url": {"$eq": url}},
            embedding_service=embedding_service
        )
        try:
            from services.metadata_values_cache_service import MetadataValuesCacheService
            MetadataValuesCacheService.invalidate(silo_id)
        except Exception as _cache_exc:
            logger.warning("metadata_values_cache: invalidation failed after delete_url for silo=%d: %s", silo_id, _cache_exc)

    @staticmethod
    def delete_content(silo_id: int, content_id: str, db: Session):
        """
        Delete content from a silo using its embedding service
        """
        logger.info(f"Eliminando contenido {content_id} del silo {silo_id}")
        
        if not SiloService.check_silo_collection_exists(silo_id, db):
            logger.warning(f"La colección para el silo {silo_id} no existe")
            return

        silo = SiloService.get_silo(silo_id, db)
        if not silo:
            logger.error(f"Silo {silo_id} no encontrado")
            return

        collection_name = COLLECTION_PREFIX + str(silo_id)
        _get_vector_store(silo).delete_documents(
            collection_name,
            filter_metadata={"id": {"$eq": content_id}},
            embedding_service=silo.embedding_service
        )
        logger.info(f"Contenido {content_id} eliminado correctamente del silo {silo_id}")
        try:
            from services.metadata_values_cache_service import MetadataValuesCacheService
            MetadataValuesCacheService.invalidate(silo_id)
        except Exception as _cache_exc:
            logger.warning("metadata_values_cache: invalidation failed after delete_content for silo=%d: %s", silo_id, _cache_exc)

    @staticmethod
    def delete_collection(silo_id: int, db: Session):
        """Delete a collection using its silo's embedding service"""
        if not SiloService.check_silo_collection_exists(silo_id, db):
            return

        # Get silo within the session to ensure relationships are loaded
        silo = SiloRepository.get_by_id(silo_id, db)
        if not silo:
            return

        collection_name = COLLECTION_PREFIX + str(silo_id)
        _get_vector_store(silo).delete_collection(collection_name, silo.embedding_service)
        try:
            from services.metadata_values_cache_service import MetadataValuesCacheService
            MetadataValuesCacheService.invalidate(silo_id)
        except Exception as _cache_exc:
            logger.warning("metadata_values_cache: invalidation failed after delete_collection for silo=%d: %s", silo_id, _cache_exc)

    @staticmethod
    def delete_docs_in_collection(silo_id: int, ids: List[str], db: Session):
        """
        Delete documents from a silo using its embedding service
        """
        ensure_not_lightrag(SiloRepository.get_by_id(silo_id, db))
        logger.info(f"Eliminando documentos {ids} del silo {silo_id}")

        if not SiloService.check_silo_collection_exists(silo_id, db):
            logger.warning(f"La colección para el silo {silo_id} no existe")
            return

        # Get silo within the session to ensure relationships are loaded
        silo = SiloRepository.get_by_id(silo_id, db)
        if not silo:
            logger.error(f"Silo {silo_id} no encontrado")
            return

        collection_name = COLLECTION_PREFIX + str(silo_id)
        _get_vector_store(silo).delete_documents(
            collection_name,
            ids=ids,
            embedding_service=silo.embedding_service
        )
        logger.info(f"Documentos eliminados correctamente del silo {silo_id}")
        try:
            from services.metadata_values_cache_service import MetadataValuesCacheService
            MetadataValuesCacheService.invalidate(silo_id)
        except Exception as _cache_exc:
            logger.warning("metadata_values_cache: invalidation failed after delete_docs_in_collection for silo=%d: %s", silo_id, _cache_exc)

    @staticmethod
    def delete_all_docs_in_collection(silo_id: int, db: Session):
        """
        Delete all documents from a silo collection.

        Raises:
            HTTPException: 409 if a LightRAG silo is being indexed, 500 if its wipe failed.
            ServiceRetiredError: if a LightRAG silo's service is retired (mapped to 409 SERVICE_RETIRED).
        """
        logger.info(f"Deleting all documents from silo {silo_id}")

        silo = SiloRepository.get_by_id(silo_id, db)
        if silo is not None and _resolve_vector_db_type(silo) == 'LIGHTRAG':
            with lightrag_silo_lock(silo_id, "delete all documents"):
                try:
                    # Resource rows/files are kept on purpose (migration procedure, docs/dependencies/lightrag.md 13.8).
                    SiloService.wipe_lightrag_workspace(silo)
                    # The graph is empty now: their files are no longer indexed, so the UI offers "Resume indexing".
                    from models.repository import Repository  # noqa: PLC0415 — avoids import cycle
                    repo_ids = db.query(Repository.repository_id).filter(Repository.silo_id == silo_id)
                    db.query(Resource).filter(Resource.repository_id.in_(repo_ids)).update(
                        {"status": "pending", "error_message": None, "progress_done": 0, "progress_total": None},
                        synchronize_session=False,
                    )
                    db.commit()
                except ServiceRetiredError:
                    raise
                except Exception as exc:
                    # wipe_lightrag_workspace already logged the failure once.
                    raise HTTPException(
                        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=LIGHTRAG_WIPE_FAILED_DETAIL
                    ) from exc
            return

        if not SiloService.check_silo_collection_exists(silo_id, db):
            logger.warning(f"Collection for silo {silo_id} does not exist, nothing to delete")
            return

        if not silo:
            logger.error(f"Silo {silo_id} not found")
            return

        collection_name = COLLECTION_PREFIX + str(silo_id)
        _get_vector_store(silo).delete_collection(collection_name, silo.embedding_service)
        logger.info(f"All documents deleted from silo {silo_id}")
        try:
            from services.metadata_values_cache_service import MetadataValuesCacheService
            MetadataValuesCacheService.invalidate(silo_id)
        except Exception as _cache_exc:
            logger.warning("metadata_values_cache: invalidation failed after delete_all_docs_in_collection for silo=%d: %s", silo_id, _cache_exc)

    @staticmethod
    def delete_docs_by_metadata(silo_id: int, filter_metadata: Dict[str, Any], db: Session) -> int:
        """
        Delete documents from a silo using metadata filters.
        
        Args:
            silo_id: ID of the silo
            filter_metadata: Metadata filter dict (MongoDB-style, e.g., {"field": {"$eq": "value"}})
            db: Database session
            
        Returns:
            Number of documents deleted
        """
        ensure_not_lightrag(SiloRepository.get_by_id(silo_id, db))
        logger.info(f"Deleting documents from silo {silo_id} with filter: {filter_metadata}")

        if not SiloService.check_silo_collection_exists(silo_id, db):
            logger.warning(f"Collection for silo {silo_id} does not exist")
            return 0

        # Get silo within the session to ensure relationships are loaded
        silo = SiloRepository.get_by_id(silo_id, db)
        if not silo:
            logger.error(f"Silo {silo_id} not found")
            return 0

        if not silo.embedding_service:
            logger.warning(f"Silo {silo_id} has no embedding service configured")
            return 0

        collection_name = COLLECTION_PREFIX + str(silo_id)
        store = _get_vector_store(silo)

        # Count matches first via the vector store abstraction (faster than search).
        doc_count = store.count_documents(collection_name, filter_metadata=filter_metadata)

        if doc_count == 0:
            logger.info(f"No documents found matching the filter in silo {silo_id}")
            return 0

        # Delete the matched documents using metadata filter
        store.delete_documents(
            collection_name,
            ids=filter_metadata,  # Pass metadata filter as dict
            embedding_service=silo.embedding_service
        )
        logger.info(f"Successfully deleted {doc_count} document(s) from silo {silo_id}")
        try:
            from services.metadata_values_cache_service import MetadataValuesCacheService
            MetadataValuesCacheService.invalidate(silo_id)
        except Exception as _cache_exc:
            logger.warning("metadata_values_cache: invalidation failed after delete_docs_by_metadata for silo=%d: %s", silo_id, _cache_exc)
        return doc_count

    @staticmethod
    def update_docs_metadata(
        silo_id: int,
        filter_metadata: Dict[str, Any],
        metadata_updates: Dict[str, Any],
        db: Session,
        replace: bool = False,
    ) -> int:
        """
        Update the metadata of the documents matching a filter, in place.

        Re-labelling documents without re-embedding them: the vectors and the
        content are untouched, only ``cmetadata`` changes. Callers use it when a
        label they indexed under is renamed upstream and the existing chunks must
        follow, instead of paying a full re-index.

        Args:
            silo_id: ID of the silo
            filter_metadata: Metadata filter dict (MongoDB-style, e.g., {"field": {"$eq": "value"}})
            metadata_updates: Keys to write on the matched documents
            db: Database session
            replace: If True the metadata is replaced wholesale; by default the
                updates are merged over the existing keys (idempotent)

        Returns:
            Number of documents updated
        """
        ensure_not_lightrag(SiloRepository.get_by_id(silo_id, db), LIGHTRAG_UNSUPPORTED_UPDATE_DETAIL)
        logger.info(
            f"Updating metadata in silo {silo_id} with filter: {filter_metadata} "
            f"(replace={replace})"
        )

        if not SiloService.check_silo_collection_exists(silo_id, db):
            logger.warning(f"Collection for silo {silo_id} does not exist")
            return 0

        silo = SiloRepository.get_by_id(silo_id, db)
        if not silo:
            logger.error(f"Silo {silo_id} not found")
            return 0

        collection_name = COLLECTION_PREFIX + str(silo_id)
        updated = _get_vector_store(silo).update_documents_metadata(
            collection_name,
            filter_metadata=filter_metadata,
            metadata_updates=metadata_updates,
            replace=replace,
        )
        logger.info(f"Successfully updated {updated} document(s) in silo {silo_id}")

        # The metadata values feeding the UI filters are cached per silo; a
        # rename changes them, so a stale cache would keep offering the old
        # value in the dropdowns.
        try:
            from services.metadata_values_cache_service import MetadataValuesCacheService
            MetadataValuesCacheService.invalidate(silo_id)
        except Exception as _cache_exc:
            logger.warning(
                "metadata_values_cache: invalidation failed after update_docs_metadata for silo=%d: %s",
                silo_id, _cache_exc,
            )
        return updated

    @staticmethod
    def find_docs_in_collection(
        silo_id: int,
        query: str,
        filter_metadata: Optional[dict] = None,
        limit: Optional[int] = None,
        search_type: str = "similarity",
        score_threshold: Optional[float] = None,
        fetch_k: Optional[int] = None,
        lambda_mult: Optional[float] = None,
        min_content_length: Optional[int] = None,
        max_content_length: Optional[int] = None,
        db: Session = None,
    ) -> List[Document]:
        # Get silo within the session to ensure relationships are loaded
        silo = SiloRepository.get_by_id(silo_id, db)
        if not silo or not SiloService.check_silo_collection_exists(silo_id, db):
            return []
        
        collection_name = COLLECTION_PREFIX + str(silo_id)
        
        # Get embedding service within the same session
        embedding_service = None
        if silo.embedding_service_id:
            embedding_service = SiloRepository.get_embedding_service_by_id(silo.embedding_service_id, db)
        _ensure_embedding_active(embedding_service)

        results_limit = limit if limit and limit > 0 else DEFAULT_SEARCH_LIMIT
        if results_limit > MAX_SEARCH_LIMIT:
            results_limit = MAX_SEARCH_LIMIT

        docs = _get_vector_store(silo).search_similar_documents(
            collection_name,
            query,
            embedding_service=embedding_service,
            filter_metadata=filter_metadata or {},
            k=results_limit,
            search_type=search_type,
            score_threshold=score_threshold,
            fetch_k=fetch_k,
            lambda_mult=lambda_mult,
        )
        if min_content_length is not None or max_content_length is not None:
            docs = [
                d for d in docs
                if (min_content_length is None or len(d.page_content) >= min_content_length)
                and (max_content_length is None or len(d.page_content) <= max_content_length)
            ]
        return docs

    @staticmethod
    def search_in_silo(
        silo_id: int,
        query: str,
        filter_metadata: Optional[dict] = None,
        limit: Optional[int] = None,
        search_type: str = "similarity",
        score_threshold: Optional[float] = None,
        fetch_k: Optional[int] = None,
        lambda_mult: Optional[float] = None,
        min_content_length: Optional[int] = None,
        max_content_length: Optional[int] = None,
        db: Session = None,
    ) -> List[Document]:
        """
        Search for documents in a silo using semantic search
        
        Args:
            silo_id: ID of the silo to search in
            query: Search query text
            filter_metadata: Optional metadata filters
            limit: Maximum number of results to return
            db: Database session
            
        Returns:
            List of Document objects with page_content and metadata
        """
        # Use find_docs_in_collection as the base implementation
        return SiloService.find_docs_in_collection(
            silo_id,
            query,
            filter_metadata,
            limit=limit,
            search_type=search_type,
            score_threshold=score_threshold,
            fetch_k=fetch_k,
            lambda_mult=lambda_mult,
            min_content_length=min_content_length,
            max_content_length=max_content_length,
            db=db,
        )

    @staticmethod
    def _get_filter_value_by_type(field_value: str, field_type: str) -> dict:
        """Helper method to convert field value to the appropriate type for filtering"""
        if field_type == 'int':
            return {"$eq": int(field_value)}
        elif field_type == 'float':
            return {"$eq": float(field_value)}
        elif field_type == 'bool':
            return {"$eq": field_value}
        elif field_type in ['str', 'date']:
            return {"$eq": field_value}
        return {"$eq": field_value}  # default case

    @staticmethod
    def get_metadata_filter_from_form(silo: Silo, form_data: dict) -> dict:
        filter_dict = {}
        if not silo.metadata_definition:
            return filter_dict

        field_definitions = {f['name']: f for f in silo.metadata_definition.fields}
        filter_prefix = 'filter_'
        
        for field_name, field_value in form_data.items():
            if not field_value or field_value == '':
                continue
                
            if not field_name.startswith(filter_prefix):
                continue
                
            name = field_name[len(filter_prefix):]
            if name not in field_definitions:
                continue
                
            field_definition = field_definitions[name]
            filter_dict[name] = SiloService._get_filter_value_by_type(
                field_value, 
                field_definition['type']
            )
        
        return filter_dict 

    # ==================== ROUTER SERVICE METHODS ====================
    
    @staticmethod
    def get_silos_list(app_id: int, db: Session) -> List[SiloListItemSchema]:
        """
        Get list of silos for a specific app with document counts
        """
        # Get silos using the existing service
        silos = SiloService.get_silos_by_app_id(app_id, db)

        # Dependency warnings: one lookup context for the whole list, never per silo.
        lifecycle_ctx = ServiceLifecycleService.build_context(db, app_id)

        # Health: one query per service role for the whole list, never per silo.
        embedding_ids = {s.embedding_service_id for s in silos if s.embedding_service_id}
        ai_ids = {
            sid
            for s in silos
            for sid in (s.extract_service_id, s.keywords_service_id)
            if sid
        }
        embedding_map = {
            s.service_id: s
            for s in db.query(EmbeddingService).filter(EmbeddingService.service_id.in_(embedding_ids))
        } if embedding_ids else {}
        ai_map = {
            s.service_id: s
            for s in db.query(AIService).filter(AIService.service_id.in_(ai_ids))
        } if ai_ids else {}

        result = []
        for silo in silos:
            # Get document count
            docs_count = SiloService.count_docs_in_silo(silo.silo_id, db)

            result.append(SiloListItemSchema(
                silo_id=silo.silo_id,
                name=silo.name,
                description=silo.description,
                type=silo.silo_type if silo.silo_type else None,
                created_at=silo.create_date,
                docs_count=docs_count,
                vector_db_type=silo.vector_db_type,
                lifecycle_warnings=ServiceLifecycleService.warnings_for_silo(silo.silo_id, lifecycle_ctx),
                health=ServiceHealthService.build_health(
                    ("embedding_service", embedding_map.get(silo.embedding_service_id)),
                    ("extract_service", ai_map.get(silo.extract_service_id)),
                    ("keywords_service", ai_map.get(silo.keywords_service_id)),
                    silo_error=silo.last_error,
                    silo_error_at=silo.last_error_at,
                ),
            ))
        
        return result
    
    @staticmethod
    def get_silo_detail(app_id: int, silo_id: int, db: Session) -> SiloDetailSchema:
        """
        Get detailed silo information including form data for editing
        """
        logger.info(f"Getting silo detail for app_id: {app_id}, silo_id: {silo_id}")
        
        if silo_id == 0:
            # New silo
            logger.info("Returning new silo template")
            vector_db_options = VectorStoreFactory.get_available_type_options()
            default_vector_db_type = _resolve_vector_db_type()
            warning_days = ServiceLifecycleService.warning_days(db)
            return SiloDetailSchema(
                silo_id=0,
                name="",
                description=None,
                type=None,
                created_at=None,
                docs_count=0,
                vector_db_type=default_vector_db_type,
                lightrag_vector_db_type='QDRANT',
                # Form data
                output_parsers=[],
                embedding_services=[],
                vector_db_options=vector_db_options,
                ai_services=SiloService.media_ai_service_options(app_id, db, warning_days),
                **SiloService.indexing_detail_fields(None),
            )
        
        # Existing silo
        logger.info(f"Getting existing silo {silo_id}")
        silo = SiloService.get_silo(silo_id, db)
        if not silo:
            logger.error(f"Silo {silo_id} not found")
            return None
        
        logger.info(f"Found silo: {silo.name}, app_id: {silo.app_id}")
        
        # Get document count
        try:
            logger.info(f"Counting docs in silo {silo_id}")
            docs_count = SiloService.count_docs_in_silo(silo_id, db)
            logger.info(f"Docs count: {docs_count}")
        except Exception as e:
            logger.error(f"Error counting docs in silo {silo_id}: {str(e)}")
            docs_count = 0
        
        # One warning-days read and one lookup context for the whole detail.
        lifecycle_ctx = ServiceLifecycleService.build_context(db, app_id)
        warning_days = lifecycle_ctx.warning_days

        # Get form data using repository consolidation
        try:
            logger.info(f"Getting form data for app_id: {app_id}")
            form_data = SiloRepository.get_form_data_for_silo(app_id, 0, db)  # We already have the silo
            output_parsers = [{"parser_id": p.parser_id, "name": p.name} for p in form_data['output_parsers']]
            from schemas.embedding_service_schemas import EmbeddingServiceOptionSchema
            def _embedding_option(s, is_system: bool) -> EmbeddingServiceOptionSchema:
                return EmbeddingServiceOptionSchema(
                    service_id=s.service_id,
                    name=s.name,
                    provider=s.provider.value if hasattr(s.provider, 'value') else s.provider,
                    is_system=is_system,
                    **ServiceLifecycleService.option_fields(s, warning_days),
                )

            embedding_services = (
                [_embedding_option(s, False) for s in form_data['embedding_services']]
                + [_embedding_option(s, True) for s in form_data.get('system_embedding_services', [])]
            )
            ai_services = [
                {"service_id": s.service_id, "name": s.name, "provider": s.provider, "last_error": s.last_error}
                for s in form_data.get('ai_services', [])
            ]
            logger.info(f"Found {len(output_parsers)} parsers, {len(embedding_services)} embedding services, {len(ai_services)} AI services")
        except Exception as e:
            logger.error(f"Error getting form data: {str(e)}")
            output_parsers = []
            embedding_services = []
            ai_services = []
        
        # Get metadata definition fields if silo has one
        metadata_fields = None
        try:
            if silo.metadata_definition_id:
                logger.info(f"Getting metadata parser {silo.metadata_definition_id}")
                metadata_parser = SiloRepository.get_output_parser_by_id(silo.metadata_definition_id, db)
                if metadata_parser and metadata_parser.app_id == silo.app_id and metadata_parser.fields:
                    metadata_fields = [
                        {
                            "name": field.get("name", ""),
                            "type": field.get("type", "str"),
                            "description": field.get("description", "")
                        }
                        for field in metadata_parser.fields
                    ]
        except Exception as e:
            logger.error(f"Error getting metadata fields: {str(e)}")
            metadata_fields = None
        
        try:
            logger.info(f"Creating SiloDetailSchema for silo {silo_id}")
            vector_db_type = _resolve_vector_db_type(silo)
            vector_db_options = VectorStoreFactory.get_available_type_options()
            # Live LightRAG vector-consistency probe (fail-open): cheap counts, no rag instance.
            vector_state = None
            vector_counts = None
            if (getattr(silo, "vector_db_type", None) or "").upper() == "LIGHTRAG":
                try:
                    from services.lightrag_rebuild_service import LightRagRebuildService  # noqa: WPS433

                    consistency = LightRagRebuildService.check_vector_consistency(silo, db)
                    if consistency:
                        vector_state = consistency["state"]
                        vector_counts = {"expected": consistency["expected"], "actual": consistency["actual"]}
                except Exception as exc:
                    logger.warning("Vector-consistency probe failed for silo %s: %s", silo_id, exc)

            return SiloDetailSchema(
                silo_id=silo.silo_id,
                name=silo.name,
                description=silo.description,
                type=silo.silo_type if silo.silo_type else None,
                created_at=silo.create_date,
                docs_count=docs_count,
                vector_db_type=vector_db_type,
                # Current values for editing
                metadata_definition_id=silo.metadata_definition_id,
                embedding_service_id=silo.embedding_service_id,
                indexing_service_id=silo.indexing_service_id,
                extract_service_id=getattr(silo, 'extract_service_id', None) or silo.indexing_service_id,
                keywords_service_id=getattr(silo, 'keywords_service_id', None),
                vlm_service_id=getattr(silo, 'vlm_service_id', None),
                lightrag_vector_db_type=getattr(silo, 'lightrag_vector_db_type', None) or 'QDRANT',
                lightrag_chunk_strategy=silo.lightrag_chunk_strategy,
                lightrag_chunk_token_size=silo.lightrag_chunk_token_size,
                lightrag_chunk_overlap_token_size=silo.lightrag_chunk_overlap_token_size,
                lightrag_language=getattr(silo, 'lightrag_language', None),
                lightrag_entity_extract_max_gleaning=getattr(silo, 'lightrag_entity_extract_max_gleaning', None),
                lightrag_max_source_ids_per_entity=getattr(silo, 'lightrag_max_source_ids_per_entity', None),
                lightrag_max_source_ids_per_relation=getattr(silo, 'lightrag_max_source_ids_per_relation', None),
                lightrag_entity_types=getattr(silo, 'lightrag_entity_types', None),
                lightrag_entity_types_mode=getattr(silo, 'lightrag_entity_types_mode', None),
                lightrag_config_locked=SiloService.is_lightrag_config_locked(silo_id, db),
                source_label_fields=getattr(silo, 'source_label_fields', None),
                transcription_service_id=silo.transcription_service_id,
                video_ai_service_id=silo.video_ai_service_id,
                **SiloService.indexing_detail_fields(silo),
                # Form data
                output_parsers=output_parsers,
                embedding_services=embedding_services,
                vector_db_options=vector_db_options,
                ai_services=SiloService.media_ai_service_options(app_id, db, warning_days),
                # Metadata definition fields for playground
                metadata_fields=metadata_fields,
                lifecycle_warnings=ServiceLifecycleService.warnings_for_silo(silo.silo_id, lifecycle_ctx),
                health=ServiceHealthService.build_health(
                    ("embedding_service", silo.embedding_service),
                    ("extract_service", getattr(silo, "extract_service", None)),
                    ("keywords_service", getattr(silo, "keywords_service", None)),
                    silo_error=silo.last_error,
                    silo_error_at=silo.last_error_at,
                ),
                vector_state=vector_state,
                vector_counts=vector_counts,
            )
        except Exception as e:
            logger.error(f"Error creating SiloDetailSchema: {str(e)}")
            raise
    
    @staticmethod
    def create_or_update_silo_router(
        app_id: int, 
        silo_id: int, 
        silo_data: CreateUpdateSiloSchema, 
        db: Session
    ) -> Silo:
        """
        Create or update silo using router data
        """
        # Prepare form data for the service
        # vector_db_type uses getattr so this method works with both CreateSiloSchema
        # (which has the field) and UpdateSiloSchema (which intentionally omits it).
        form_data = {
            'silo_id': silo_id,
            'name': silo_data.name,
            'description': silo_data.description,
            'app_id': app_id,
            'type': silo_data.type,
            'output_parser_id': silo_data.output_parser_id,
            'embedding_service_id': getattr(silo_data, 'embedding_service_id', None),
            'vector_db_type': getattr(silo_data, 'vector_db_type', None),
            'lightrag_vector_db_type': getattr(silo_data, 'lightrag_vector_db_type', None),
            'indexing_service_id': getattr(silo_data, 'indexing_service_id', None),
            'extract_service_id': getattr(silo_data, 'extract_service_id', None),
            'keywords_service_id': getattr(silo_data, 'keywords_service_id', None),
            'vlm_service_id': getattr(silo_data, 'vlm_service_id', None),
            'lightrag_chunk_strategy': getattr(silo_data, 'lightrag_chunk_strategy', None),
            'lightrag_chunk_token_size': getattr(silo_data, 'lightrag_chunk_token_size', None),
            'lightrag_chunk_overlap_token_size': getattr(silo_data, 'lightrag_chunk_overlap_token_size', None),
            'lightrag_language': getattr(silo_data, 'lightrag_language', None),
            'lightrag_entity_extract_max_gleaning': getattr(silo_data, 'lightrag_entity_extract_max_gleaning', None),
            'lightrag_max_source_ids_per_entity': getattr(silo_data, 'lightrag_max_source_ids_per_entity', None),
            'lightrag_max_source_ids_per_relation': getattr(silo_data, 'lightrag_max_source_ids_per_relation', None),
            'lightrag_entity_types': getattr(silo_data, 'lightrag_entity_types', None),
            'lightrag_entity_types_mode': getattr(silo_data, 'lightrag_entity_types_mode', None),
            'source_label_fields': getattr(silo_data, 'source_label_fields', None),
        }
        fields_set = getattr(silo_data, 'model_fields_set', set())
        for field in ('transcription_service_id', 'video_ai_service_id'):
            if field in fields_set:
                form_data[field] = getattr(silo_data, field)
        form_data.update(silo_data.indexing_settings())
        
        # Create or update using the existing service
        silo = SiloService.create_or_update_silo(form_data, db=db)
        return silo
    
    @staticmethod
    def delete_silo_router(silo_id: int, db: Session) -> bool:
        """
        Delete a silo and all its documents
        """
        deleted = SiloRepository.delete(silo_id, db)
        if deleted:
            SiloService.remove_silo_media_files(silo_id)
        return deleted

    @staticmethod
    def remove_silo_media_files(silo_id: int) -> None:
        """Delete the files of media indexed straight into the silo (public API uploads)."""
        import shutil
        base = os.getenv('REPO_BASE_FOLDER')
        if not base:
            return
        media_root = os.path.realpath(os.path.join(base, "silo_media"))
        folder = os.path.realpath(os.path.join(media_root, str(int(silo_id))))
        # Never delete outside the silo media root (silo_id comes from the request path).
        if os.path.dirname(folder) != media_root:
            logger.warning(f"Refusing to delete media folder outside {media_root}: {folder}")
            return
        try:
            if os.path.isdir(folder):
                shutil.rmtree(folder)
        except Exception as e:
            logger.warning(f"Could not delete media files of silo {silo_id}: {e}")
    
    @staticmethod
    async def _search_via_lightrag_retriever(
        silo,
        query: str,
        lightrag_query_mode: str,
        limit: Optional[int],
        filter_metadata: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Async search using LightRAG retriever (no LLM generation).

        Uses aretrieve_graph_context so Neo4j runs in the correct event loop.
        Returns chunks from lightrag_raw_data and graph data separately.
        """
        collection_name = COLLECTION_PREFIX + str(silo.silo_id)
        results_limit = limit if limit and limit > 0 else DEFAULT_SEARCH_LIMIT
        if results_limit > MAX_SEARCH_LIMIT:
            results_limit = MAX_SEARCH_LIMIT

        store = _get_vector_store(silo)
        raw_data = await store.aretrieve_graph_context(
            collection_name, query, lightrag_query_mode, results_limit
        )

        lightrag_graph = raw_data if raw_data else None
        chunk_results = []
        chunks = (raw_data.get("data") or {}).get("chunks") or []
        for chunk in chunks:
            chunk_results.append({
                "page_content": chunk.get("content") or "",
                "metadata": {k: v for k, v in chunk.items() if k != "content"},
                "score": None,
            })

        return {
            "query": query,
            "results": chunk_results,
            "total_results": len(chunk_results),
            "filter_metadata": filter_metadata,
            "lightrag_graph": lightrag_graph,
        }

    @staticmethod
    def search_silo_documents_router(
        silo_id: int,
        query: str,
        filter_metadata: Optional[Dict[str, Any]] = None,
        limit: Optional[int] = None,
        search_type: str = "similarity",
        score_threshold: Optional[float] = None,
        fetch_k: Optional[int] = None,
        lambda_mult: Optional[float] = None,
        min_content_length: Optional[int] = None,
        max_content_length: Optional[int] = None,
        lightrag_query_mode: Optional[str] = None,
        db: Session = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Search for documents in a silo using semantic search with optional metadata filtering.

        LightRAG query modes are routed by the routers themselves (they await
        ``_search_via_lightrag_retriever``); the ``lightrag_query_mode`` argument is
        accepted for signature compatibility and intentionally ignored here.
        """
        silo = SiloService.get_silo(silo_id, db)
        if not silo:
            return None

        results = SiloService.find_docs_in_collection(
            silo_id,
            query,
            filter_metadata=filter_metadata,
            limit=limit,
            search_type=search_type,
            score_threshold=score_threshold,
            fetch_k=fetch_k,
            lambda_mult=lambda_mult,
            min_content_length=min_content_length,
            max_content_length=max_content_length,
            db=db,
        )

        response_results = []
        for doc in results:
            score = doc.metadata.pop('_score', None) if '_score' in doc.metadata else None
            response_results.append({
                "page_content": doc.page_content,
                "metadata": doc.metadata,
                "score": score
            })

        return {
            "query": query,
            "results": response_results,
            "total_results": len(response_results),
            "filter_metadata": filter_metadata
        }

    @staticmethod
    def get_neighboring_chunks(
        silo_id: int,
        source_type: str,
        source_id: str,
        db: Session = None,
    ) -> List[Dict[str, Any]]:
        """
        Return all chunks from the same source document, ordered by position.

        source_type: "media" or "resource"
        source_id:   media_id or resource_id (an integer, possibly as a string)

        Raises ValueError for unsupported source_type or a non-integer source_id.

        Known limitation: this calls ``find_docs_in_collection("")``, which embeds a blank query,
        so it is blocked (``ServiceRetiredError``) for silos whose embedding service is retired.
        """
        if source_type not in ("media", "resource"):
            raise ValueError(f"Unsupported source_type '{source_type}'. Must be 'media' or 'resource'.")
        # Chunks store media_id/resource_id as integers; the backends compare typed
        # JSON values, so a string id ("61") would never match.
        try:
            numeric_id = int(source_id)
        except (TypeError, ValueError):
            raise ValueError(f"source_id must be an integer, got '{source_id}'.") from None

        if source_type == "media":
            filter_metadata = {
                "media_id": {"$eq": numeric_id},
                "content_type": {"$eq": "media_chunk"},
            }
        else:
            filter_metadata = {"resource_id": {"$eq": numeric_id}}

        docs = SiloService.find_docs_in_collection(
            silo_id,
            "",
            filter_metadata=filter_metadata,
            limit=MAX_SEARCH_LIMIT,
            db=db,
        )

        # Sort by position in the source document
        if source_type == "media":
            docs.sort(key=lambda d: d.metadata.get("chunk_index", 0))
        else:
            docs.sort(key=lambda d: d.metadata.get("page", d.metadata.get("chunk_index", 0)))

        return [
            {"page_content": doc.page_content, "metadata": doc.metadata, "score": None}
            for doc in docs
        ]

    @staticmethod
    def get_metadata_field_values(
        silo_id: int,
        field: str,
        prefix: Optional[str] = None,
        limit: int = 100,
        db: Session = None,
        filter_metadata: Optional[Dict[str, Any]] = None,
        contains: Optional[str] = None,
        after: Optional[str] = None,
        raise_errors: bool = False,
    ) -> List[str]:
        """
        Return distinct values for a metadata field in the silo's vector collection.
        Sorted alphabetically, filtered by optional case-insensitive prefix or
        substring (``contains``) and by an optional PGVector-style metadata filter.
        ``after`` pages with a keyset cursor (values strictly after it) and
        ``raise_errors`` propagates store failures instead of returning [].
        limit is clamped to 1–MAX_METADATA_VALUES_LIMIT.
        Raises ValueError for invalid field names, NotFoundError for missing silo.
        """
        import re
        if not field or not re.match(r'^[\w.\-]+$', field):
            raise ValueError(f"Invalid metadata field name: '{field}'")

        limit = min(max(1, limit), MAX_METADATA_VALUES_LIMIT)

        silo = SiloRepository.get_by_id(silo_id, db)
        if not silo:
            raise NotFoundError(f"Silo {silo_id} not found", "silo")

        collection_name = COLLECTION_PREFIX + str(silo_id)
        return _get_vector_store(silo).get_distinct_metadata_values(
            collection_name, field, prefix=prefix, limit=limit,
            filter_metadata=filter_metadata, contains=contains,
            after=after, raise_errors=raise_errors,
        )

    @staticmethod
    def estimate_indexing_cost(silo_id: int, documents: List[Dict[str, Any]], db: Session) -> dict:
        """Estimate the cost of indexing documents into a LightRAG silo.

        Returns a dict matching CostEstimationResponseSchema fields.
        Raises LookupError if silo not found, ValueError if not a LightRAG silo
        or missing required services.
        """
        silo = SiloRepository.get_by_id(silo_id, db)
        if not silo:
            raise LookupError(f"Silo {silo_id} not found")

        if getattr(silo, 'vector_db_type', None) != 'LIGHTRAG':
            raise ValueError("Cost estimation is only available for LightRAG silos")

        if not silo.indexing_service:
            raise ValueError("Silo has no indexing AI service configured")
        if not silo.embedding_service:
            raise ValueError("Silo has no embedding service configured")

        chunk_token_size = silo.lightrag_chunk_token_size or 1200
        # Pre-existing fallback, deliberately left as-is (0, not LightRAG's own
        # 100 default like count_resource_chunks uses) — out of scope for this
        # step; don't unify the two without a separate, deliberate change.
        chunk_overlap_token_size = silo.lightrag_chunk_overlap_token_size or 0

        from tools.vector_stores.lightrag_store import strip_page_markers  # noqa: PLC0415

        num_chunks = 0
        total_content_tokens = 0
        for doc in documents:
            doc_tokens = _count_tokens(strip_page_markers(doc.get('content', ''))[0])
            total_content_tokens += doc_tokens
            num_chunks += _chunks_from_tokens(doc_tokens, chunk_token_size, chunk_overlap_token_size)

        import config
        max_gleaning = config.ENTITY_EXTRACT_MAX_GLEANING

        # LightRAG extracts entities AND relationships in a SINGLE LLM call per
        # chunk (one JSON response with both), plus one extra call per gleaning
        # pass. So calls/chunk = 1 + max_gleaning (not 2 + max_gleaning).
        extraction_calls = num_chunks * (1 + max_gleaning)
        embedding_calls = num_chunks
        # Fixed prompt overhead per LightRAG extraction call on top of the chunk
        # content. JSON extraction is forced in code (lightrag.md §9.1.2): its prompt
        # (entity_extraction_json_system_prompt 1,144 + examples 112 + user 205,
        # o200k) plus entity-type/language guidance ≈ 1,700. Measured with
        # gpt-6-luna on 14 chunks: 1,725/call. (The old 3,800 was the delimited
        # prompt with its long few-shot examples, no longer sent.)
        _prompt_overhead_tokens = 1700
        # Entity+relationship JSON output varies with entity density and, for
        # reasoning models, includes the reasoning tokens. Generic default, plus
        # per-model values measured on real indexing (indexing_metric).

        def _service_model_name(service):
            if service is None:
                return ''
            return (
                getattr(service, 'description', None)
                or getattr(service, 'model_name', None)
                or getattr(service, 'name', None)
                or ''
            )

        # EXTRACT model drives indexing cost — prefer the new role column,
        # fall back to legacy indexing_service for older silos.
        extract_service = getattr(silo, 'extract_service', None) or silo.indexing_service
        model_name = _service_model_name(extract_service)
        _out_per_call_min, _out_per_call_avg, _out_per_call_max = _MEASURED_OUT_PER_CALL.get(
            model_name, (1000, 2000, 3000)
        )

        # Average real chunk size in tokens (last chunk of a doc is smaller than
        # chunk_token_size), used for the per-call content portion.
        avg_chunk_tokens = (total_content_tokens / num_chunks) if num_chunks else chunk_token_size

        merge_calls = int(num_chunks * _interp(_MERGE_PER_CHUNK, num_chunks))
        merge_out_tokens = merge_calls * _MERGE_CALL_TOKENS[1]
        estimated_llm_calls = extraction_calls + merge_calls
        estimated_input_tokens = int(
            extraction_calls * (avg_chunk_tokens + _prompt_overhead_tokens)
            + merge_calls * _MERGE_CALL_TOKENS[0]
        )
        estimated_output_tokens = int(extraction_calls * _out_per_call_avg + merge_out_tokens)

        # Embedding tokens = the chunks themselves + the entity/relationship vectors
        # (see _TOKENS_PER_VECTOR: their length grows with the corpus because merged
        # descriptions get longer, which the old "70% of the output" rule missed by ~2x).
        estimated_embedding_tokens = int(
            total_content_tokens
            + num_chunks * _VECTORS_PER_CHUNK * _interp(_TOKENS_PER_VECTOR, num_chunks)
        )

        estimated_cost_min = None
        estimated_cost_max = None

        warnings: List[str] = []

        embedding_model_name = (
            getattr(silo.embedding_service, 'description', None)
            or getattr(silo.embedding_service, 'model_name', None)
            or getattr(silo.embedding_service, 'name', None)
            or None
        )

        # --- Pricing ---
        from services.pricing_service import PricingService
        _ensure_pricing_catalog(db)

        currency = "USD"

        # Self-hosted inference (Ollama, or a Custom OpenAI-compatible endpoint
        # such as vLLM) has no per-token price, so it counts as 0 and the other,
        # genuinely billed side still yields a number — previously a self-hosted
        # extraction model made the whole estimate null even when embeddings were
        # billed by OpenAI. When BOTH sides are self-hosted there is nothing to
        # add up, and the real cost (GPU time, power) is not something this
        # estimate can know: it is reported as unavailable rather than "0.00",
        # which would read as "free".
        llm_self_hosted = getattr(extract_service, 'provider', None) in _SELF_HOSTED_PROVIDERS
        emb_self_hosted = getattr(silo.embedding_service, 'provider', None) in _SELF_HOSTED_PROVIDERS

        llm_price = None if llm_self_hosted else PricingService.get_llm_pricing(db, model_name)
        emb_price = (
            None if emb_self_hosted
            else PricingService.get_embedding_pricing(db, embedding_model_name)
        )

        llm_cost_min = llm_cost_max = None
        if llm_self_hosted:
            llm_cost_min = llm_cost_max = 0.0
        elif llm_price is not None:
            in_price, out_price = llm_price
            llm_input_cost = estimated_input_tokens * in_price / 1_000_000
            llm_cost_min = (
                llm_input_cost
                + (extraction_calls * _out_per_call_min + merge_out_tokens) * out_price / 1_000_000
            )
            llm_cost_max = (
                llm_input_cost
                + (extraction_calls * _out_per_call_max + merge_out_tokens) * out_price / 1_000_000
            )
        else:
            warnings.append(
                f"No pricing found for extraction model '{model_name}', so the "
                f"cost estimate is unavailable."
            )

        emb_cost = None
        if emb_self_hosted:
            emb_cost = 0.0
        elif emb_price is not None:
            emb_cost = estimated_embedding_tokens * emb_price / 1_000_000
        else:
            warnings.append(
                f"No pricing found for embedding model '{embedding_model_name}', "
                f"so the cost estimate is unavailable."
            )

        if llm_self_hosted and emb_self_hosted:
            warnings.append(
                "Cost estimate unavailable: both the extraction model "
                f"('{model_name}') and the embedding model "
                f"('{embedding_model_name}') are self-hosted, so there is no "
                "per-token price to add up."
            )
        elif llm_cost_min is not None and emb_cost is not None:
            estimated_cost_min = round(llm_cost_min + emb_cost, 4)
            estimated_cost_max = round(llm_cost_max + emb_cost, 4)

        # --- Time Estimates (seconds) ---
        # Account for worker concurrency. When we already have successful
        # indexing runs for this silo, prefer an empirical throughput derived
        # from real durations over static heuristics.
        #
        # Read from the real env vars LightRAG's own pipeline reads at RAG
        # construction time (see lightrag_store.py) — not a silo field.
        # llm_model_max_sync/embedding_model_max_sync never existed on Silo
        # (models/silo.py has no such column), so this getattr always
        # silently returned its default: the estimate was permanently deaf to
        # MAX_ASYNC_LLM/MAX_PARALLEL_INSERT, no matter how those were tuned.
        # A chunk's LLM extraction call also cannot start until it has a
        # feeder slot, so the real ceiling on concurrent LLM calls is
        # whichever of the two is smaller.
        llm_workers = min(
            int(os.getenv('MAX_ASYNC_LLM', 4) or 4),
            int(os.getenv('MAX_PARALLEL_INSERT', 3) or 3),
        )
        embedding_workers = int(os.getenv('EMBEDDING_FUNC_MAX_ASYNC', 8) or 8)
        overhead_factor = 1.1

        successful_metrics = (
            db.query(IndexingMetric)
            .filter(
                IndexingMetric.silo_id == silo.silo_id,
                IndexingMetric.status == 'success',
                IndexingMetric.total_tokens > 0,
                IndexingMetric.duration_seconds > 0,
            )
            .order_by(IndexingMetric.created_at.desc())
            .limit(10)
            .all()
        )

        # Cold start: the first indexing into a silo also creates the Neo4j
        # database + full-text/B-tree indexes, the Qdrant collections and
        # initialises LightRAG storages — tens of seconds that a warm silo
        # (existing successful runs) no longer pays.
        fixed_overhead_s = 8 if successful_metrics else 30

        # Scaled from the self-hosted baseline by provider (cloud vs
        # self-hosted) and, for a self-hosted LLM, its size — see
        # _llm_throughput_bounds. Historical metrics below can further refine
        # the estimate for an already-used silo, overriding this envelope
        # with this silo's own real throughput once it has any.
        llm_aggregate_opt, llm_aggregate_pess = _llm_aggregate_throughput(
            model_name, llm_self_hosted, llm_workers,
        )
        embedding_throughput_opt, embedding_throughput_pess = _embedding_throughput_bounds(
            emb_self_hosted,
        )

        # Phase 1 — extraction (1 call/chunk + gleaning passes). Total tokens
        # divided by the AGGREGATE throughput: the concurrency is already
        # baked into that figure, so dividing the chunk count by the worker
        # count as well would count the same parallelism twice.
        # Prompt AND completion. The aggregate throughput above was measured as
        # (prompt_tokens + completion_tokens) / wall-clock from indexing_metric,
        # so dividing only the input by it understates the work by ~a third —
        # extraction generates almost as many tokens as it reads (measured:
        # 3.30M prompt vs 3.15M completion on this corpus).
        # No (1 + max_gleaning) factor here: extraction_calls above already
        # carries it, so both figures are per-run totals, not per-chunk.
        llm_tokens_total = estimated_input_tokens + estimated_output_tokens
        llm_wall_s_opt = (llm_tokens_total / llm_aggregate_opt) * overhead_factor
        llm_wall_s_pess = (llm_tokens_total / llm_aggregate_pess) * overhead_factor

        # Embedding (parallel to LLM, but we take the max wall time)
        emb_tokens_total = estimated_embedding_tokens
        emb_raw_s_opt = (emb_tokens_total / embedding_throughput_opt) * overhead_factor
        emb_raw_s_pess = (emb_tokens_total / embedding_throughput_pess) * overhead_factor
        emb_wall_s_opt = emb_raw_s_opt / max(1, embedding_workers)
        emb_wall_s_pess = emb_raw_s_pess / max(1, embedding_workers)

        estimated_indexing_time_min = fixed_overhead_s + max(llm_wall_s_opt, emb_wall_s_opt)
        estimated_indexing_time_max = fixed_overhead_s + max(llm_wall_s_pess, emb_wall_s_pess)
        if successful_metrics:
            observed_total_tokens = sum(metric.total_tokens or 0 for metric in successful_metrics)
            observed_total_duration = sum(metric.duration_seconds or 0 for metric in successful_metrics)
            if observed_total_tokens > 0 and observed_total_duration > 0:
                observed_tokens_per_second = observed_total_tokens / observed_total_duration
                estimated_total_tokens = estimated_input_tokens + estimated_output_tokens
                observed_time = fixed_overhead_s + (estimated_total_tokens / observed_tokens_per_second)
                # REPLACES the heuristic, not min()'d against it. This silo's
                # own wall-clock is ground truth for this silo; min() meant a
                # reality slower than the heuristic was silently discarded, so
                # the estimate could never learn it was too optimistic — it
                # stayed at 11-28 min across five real runs averaging 115.
                estimated_indexing_time_min = observed_time * 0.85
                estimated_indexing_time_max = observed_time * 1.35

        estimated_indexing_time_min = round(max(fixed_overhead_s, estimated_indexing_time_min), 1)
        estimated_indexing_time_max = round(max(estimated_indexing_time_min, estimated_indexing_time_max), 1)
        estimated_indexing_time_avg = round((estimated_indexing_time_min + estimated_indexing_time_max) / 2, 1)

        # Emit per-role warnings for every configured role service.
        role_services = {
            'extract':  extract_service,
            'keywords': getattr(silo, 'keywords_service', None),
            'vlm':      getattr(silo, 'vlm_service', None),
        }
        for role, service in role_services.items():
            role_model = _service_model_name(service)
            if not role_model:
                continue
            warning = _validate_model_for_role(role, role_model)
            if warning:
                warnings.append(warning)

        return {
            "total_chunks": num_chunks,
            "chunk_token_size": chunk_token_size,
            "estimated_llm_calls": estimated_llm_calls,
            "estimated_embedding_calls": embedding_calls,
            "estimated_input_tokens": estimated_input_tokens,
            "estimated_output_tokens": estimated_output_tokens,
            "estimated_embedding_tokens": estimated_embedding_tokens,
            "estimated_cost_min": estimated_cost_min,
            "estimated_cost_max": estimated_cost_max,
            "currency": currency,
            "model_name": model_name or None,
            "embedding_model_name": embedding_model_name,
            "estimated_indexing_time_min": estimated_indexing_time_min,
            "estimated_indexing_time_max": estimated_indexing_time_max,
            "estimated_indexing_time_avg": estimated_indexing_time_avg,
            "warnings": warnings,
        }
