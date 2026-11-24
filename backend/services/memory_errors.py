"""Typed domain errors for the Memory feature (plain exceptions; routers map them to HTTP codes)."""


class MemoryConflictError(Exception):
    """Duplicate name or resource still in use (-> 409)."""


class MemoryPurgeIncompleteError(Exception):
    """Memory silos/collections could not be fully removed, so the surrounding deletion is incomplete.

    Already-purged data stays purged; the operation is idempotent and safe to retry (-> 503).
    """

    def __init__(self, failed_ids: list[int] | None = None) -> None:
        self.failed_ids = list(failed_ids or [])
        super().__init__(f"Memory data purge incomplete ({len(self.failed_ids)} silo(s) failed); retry later.")


class MemoryDescriptionRequiredError(Exception):
    """An agent-memory link and its memory both have a blank description (-> 422).

    Deliberately not a ``ValueError``: the agents router maps those to 400.
    """


class MemoryStoreUnavailableError(Exception):
    """The vector store failed while listing/deleting facts (-> 503 + Retry-After). Carries no detail."""
