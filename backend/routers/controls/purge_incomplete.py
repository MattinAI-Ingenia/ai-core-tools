"""Shared HTTP mapping for ``MemoryPurgeIncompleteError`` (retryable: nothing is half-deleted, retry completes)."""
from fastapi import HTTPException, status

RETRY_AFTER_SECONDS = "5"


def purge_incomplete_http_error(detail: str) -> HTTPException:
    """503 + ``Retry-After`` for a deletion whose memory purge is incomplete (never a 500)."""
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail=detail,
        headers={"Retry-After": RETRY_AFTER_SECONDS},
    )
