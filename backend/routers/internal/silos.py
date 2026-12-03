from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status, Request, Body, UploadFile, File, Form, Query, Response
from fastapi.responses import JSONResponse, StreamingResponse
from typing import List, Annotated, Optional
from lks_idprovider import AuthContext
from sqlalchemy.orm import Session
import asyncio
import json
import os
import shutil
import tempfile
import time
import asyncio

from services.silo_service import (
    SiloService, ResourceIndexingError, ensure_not_lightrag, LIGHTRAG_UNSUPPORTED_REINDEX_DETAIL,
    _end_read_transaction_before_lightrag, silo_allows_embedding_swap,
)
from services.silo_export_service import SiloExportService
from services.silo_import_service import SiloImportService
from models.silo import Silo

from schemas.silo_schemas import (
    SiloListItemSchema, SiloDetailSchema, CreateUpdateSiloSchema,
    CreateSiloSchema, UpdateSiloSchema, SiloSearchSchema, SiloCountRequestSchema,
    CostEstimationRequestSchema, CostEstimationResponseSchema,
    InferEntityTypesRequest,
)
from schemas.import_schemas import ConflictMode, ImportResponseSchema
from schemas.export_schemas import SiloExportFileSchema
from .auth_utils import get_current_user_oauth
from routers.controls.role_authorization import require_min_role, AppRole
from utils.error_handlers import ValidationError, ConflictError, NotFoundError
from utils.vector_db_immutability import assert_vector_db_type_immutable, assert_embedding_service_immutable

from db.database import get_db

from utils.logger import get_logger
from utils.service_lifecycle import ServiceRetiredError


SILO_NOT_FOUND_MSG = "Silo not found"
logger = get_logger(__name__)

silos_router = APIRouter()


def _validate_silo_app_ownership(silo_id: int, app_id: int, db: Session) -> Silo:
    """
    Validate that a silo exists and belongs to the specified app.
    
    Returns the Silo object if validation passes.
    Raises HTTPException(404) if silo not found.
    Raises HTTPException(403) if silo belongs to a different app.
    """
    silo = SiloService.get_silo(silo_id, db)
    if not silo or (silo.app_id == app_id and SiloService.is_temp_silo(silo_id, db)):
        # The hidden temp silo of a playground / Chat conversation answers like a missing silo.
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=SILO_NOT_FOUND_MSG
        )
    if silo.app_id != app_id:
        logger.warning(
            f"Access violation: silo {silo_id} (app {silo.app_id}) accessed from app {app_id}"
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Silo does not belong to this app"
        )
    return silo

@silos_router.post(
    "/import",
    summary="Import Silo",
    tags=["Silos", "Export/Import"],
    response_model=ImportResponseSchema,
    status_code=status.HTTP_201_CREATED
)
async def import_silo(
    app_id: int,
    file: Annotated[UploadFile, File(...)],
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
    role: Annotated[AppRole, Depends(require_min_role("administrator"))],
    conflict_mode: Annotated[ConflictMode, Query()] = ConflictMode.FAIL,
    new_name: Annotated[Optional[str], Query()] = None,
    selected_embedding_service_id: Annotated[Optional[int], Query()] = None,
):
    """Import Silo from JSON file.
    
    Note: If embedding service is not bundled in the export file,
    you must provide selected_embedding_service_id.
    """
    try:
        # Parse file
        content = await file.read()
        file_data = json.loads(content)
        export_data = SiloExportFileSchema(**file_data)
        
        # Validate import
        import_service = SiloImportService(db)
        validation = import_service.validate_import(export_data, app_id)
        
        # Check if embedding service selection is required but not provided
        if validation.requires_embedding_service_selection:
            if selected_embedding_service_id is None:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=(
                        "Embedding service selection required. "
                        "This silo requires an embedding service but none is bundled. "
                        "Please provide selected_embedding_service_id parameter."
                    )
                )
        
        # Import
        summary = import_service.import_silo(
            export_data,
            app_id,
            conflict_mode,
            new_name,
            selected_embedding_service_id
        )
        
        return ImportResponseSchema(
            success=True,
            message=f"Silo '{summary.component_name}' imported successfully",
            summary=summary
        )
    except HTTPException:
        raise
    except ValueError as e:
        if "already exists" in str(e):
            raise HTTPException(
                status.HTTP_409_CONFLICT, str(e)
            )
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(e))
    except Exception as e:
        logger.error(f"Import error: {str(e)}", exc_info=True)
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR, "Import failed"
        )


@silos_router.get("/", 
                  summary="List silos",
                  tags=["Silos"],
                  response_model=List[SiloListItemSchema])
async def list_silos(
    app_id: int,
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
    role: Annotated[AppRole, Depends(require_min_role("viewer"))],
):
    """
    List all silos for a specific app.
    """
    
    try:
        result = SiloService.get_silos_list(app_id, db)
        return result
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error retrieving silos: {str(e)}"
        )


@silos_router.get("/{silo_id}",
                  summary="Get silo details",
                  tags=["Silos"],
                  response_model=SiloDetailSchema)
async def get_silo(
    app_id: int,
    silo_id: int,
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
    role: Annotated[AppRole, Depends(require_min_role("viewer"))],
):
    """
    Get detailed information about a specific silo including form data for editing.
    """
    # Skip validation for silo_id == 0 (new silo creation)
    if silo_id != 0:
        _validate_silo_app_ownership(silo_id, app_id, db)

    try:
        result = SiloService.get_silo_detail(app_id, silo_id, db)
        if result is None and silo_id != 0:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=SILO_NOT_FOUND_MSG
            )
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error retrieving silo: {str(e)}"
        )


@silos_router.post("/",
                   summary="Create silo",
                   tags=["Silos"],
                   response_model=SiloDetailSchema,
                   status_code=status.HTTP_201_CREATED)
async def create_silo(
    app_id: int,
    silo_data: CreateSiloSchema,
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
    role: Annotated[AppRole, Depends(require_min_role("editor"))],
):
    """
    Create a new silo.
    """
    try:
        silo = SiloService.create_or_update_silo_router(app_id, 0, silo_data, db)
        logger.info(f"Silo created successfully: {silo.silo_id}")
        return await get_silo(app_id, silo.silo_id, auth_context, db, role)

    except HTTPException:
        raise
    except ValidationError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Error creating silo: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error creating silo: {str(e)}"
        )


@silos_router.put("/{silo_id}",
                  summary="Update silo",
                  tags=["Silos"],
                  response_model=SiloDetailSchema)
async def update_silo(
    request: Request,
    app_id: int,
    silo_id: int,
    silo_data: UpdateSiloSchema,
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
    role: Annotated[AppRole, Depends(require_min_role("editor"))],
):
    """
    Update an existing silo. Note: vector_db_type and embedding_service_id cannot be changed after creation.
    """
    _validate_silo_app_ownership(silo_id, app_id, db)

    try:
        raw_body = await request.json()
        existing_silo = SiloService.get_silo(silo_id, db)
        if existing_silo:
            assert_vector_db_type_immutable(existing_silo.vector_db_type, raw_body.get('vector_db_type'), "silo")
            if not silo_allows_embedding_swap(existing_silo):
                assert_embedding_service_immutable(existing_silo.embedding_service_id, raw_body.get('embedding_service_id'), "silo")

        silo = SiloService.create_or_update_silo_router(app_id, silo_id, silo_data, db)
        logger.info(f"Silo updated successfully: {silo.silo_id}")
        return await get_silo(app_id, silo.silo_id, auth_context, db, role)

    except HTTPException:
        raise
    except ValidationError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Error updating silo: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error updating silo: {str(e)}"
        )


@silos_router.delete("/{silo_id}",
                     summary="Delete silo",
                     tags=["Silos"])
async def delete_silo(
    app_id: int,
    silo_id: int,
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
    role: Annotated[AppRole, Depends(require_min_role("editor"))],
):
    """
    Delete a silo and all its documents.
    """    
    _validate_silo_app_ownership(silo_id, app_id, db)
    
    try:
        success = SiloService.delete_silo_router(silo_id, db)
        if not success:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=SILO_NOT_FOUND_MSG
            )
        
        return {"message": "Silo deleted successfully"}
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error deleting silo: {str(e)}"
        )


@silos_router.post(
    "/{silo_id}/export",
    summary="Export Silo",
    tags=["Silos", "Export/Import"],
    status_code=status.HTTP_200_OK
)
async def export_silo(
    app_id: int,
    silo_id: int,
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
    role: Annotated[AppRole, Depends(require_min_role("viewer"))],
    include_dependencies: Annotated[bool, Query(description="Bundle dependencies (embedding service, output parser)")] = True,
):
    """Export Silo configuration to JSON file.
    
    Note: Exports silo STRUCTURE only (no vector embeddings).
    Vector data must be regenerated after import by uploading documents.
    """
    try:
        export_service = SiloExportService(db)
        export_data = export_service.export_silo(
            silo_id,
            app_id,
            getattr(auth_context, 'user_id', None),
            include_dependencies
        )
        
        filename = f"{export_data.silo.name.replace(' ', '_')}_silo.json"
        
        return JSONResponse(
            content=export_data.model_dump(mode='json'),
            headers={"Content-Disposition": f'attachment; filename="{filename}"'}
        )
    except ValueError as e:
        logger.warning(f"Export failed: {str(e)}")
        if "not found" in str(e):
            raise HTTPException(status.HTTP_404_NOT_FOUND, str(e))
        else:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, str(e))
    except Exception as e:
        logger.error(f"Export error: {str(e)}", exc_info=True)
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Export failed")


@silos_router.post("/{silo_id}/search",
                   summary="Search documents in silo",
                   tags=["Silos", "Playground"],
                   responses={409: {"description": "A service used by this resource was retired"}})
async def search_silo_documents(
    app_id: int,
    silo_id: int,
    search_query: SiloSearchSchema,
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
    role: Annotated[AppRole, Depends(require_min_role("viewer"))],
    response: Response,
):
    """
    Search for documents in a silo using semantic search with optional metadata filtering.
    """
    logger.info(f"Search request received - app_id: {app_id}, silo_id: {silo_id}, user_id: {auth_context.identity.id}")
    logger.info(f"Search query: {search_query.query}, limit: {search_query.limit}, filter_metadata: {search_query.filter_metadata}")
        
    _validate_silo_app_ownership(silo_id, app_id, db)
    
    try:
        logger.info(f"Getting silo {silo_id} for validation")
        
        t0 = time.perf_counter()
        if search_query.lightrag_query_mode is not None:
            silo = SiloService.get_silo(silo_id, db)
            if not silo:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=SILO_NOT_FOUND_MSG)
            result = await SiloService._search_via_lightrag_retriever(
                silo,
                search_query.query,
                search_query.lightrag_query_mode,
                search_query.limit,
                search_query.filter_metadata,
            )
        else:
            result = SiloService.search_silo_documents_router(
                silo_id,
                search_query.query,
                search_query.filter_metadata,
                search_query.limit,
                search_query.search_type,
                search_query.score_threshold,
                search_query.fetch_k,
                search_query.lambda_mult,
                search_query.min_content_length,
                search_query.max_content_length,
                None,
                db,
            )
        elapsed_ms = round((time.perf_counter() - t0) * 1000)
        
        if result is None:
            logger.error(f"Silo {silo_id} not found")
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=SILO_NOT_FOUND_MSG
            )
        
        logger.info(f"Search completed, found {result['total_results']} results")
        logger.info(f"Returning {result['total_results']} results to frontend")
        response.headers["X-Server-Time-Ms"] = str(elapsed_ms)
        return result
        
    except ServiceRetiredError:
        # Already logged once by the lifecycle guard; mapped to 409 by the global handler.
        raise
    except HTTPException:
        logger.error("HTTPException in search_silo_documents, re-raising")
        raise
    except Exception as e:
        logger.error(f"Unexpected error in search_silo_documents: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error searching silo: {str(e)}"
        )


@silos_router.get(
    "/{silo_id}/documents/neighbors",
    summary="Get neighboring chunks from same source document",
    tags=["Silos"],
)
async def get_neighboring_chunks(
    app_id: int,
    silo_id: int,
    source_type: Annotated[str, Query(..., description="'media' or 'resource'")],
    source_id: Annotated[str, Query(..., description="The media_id or resource_id value")],
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
    role: Annotated[AppRole, Depends(require_min_role("viewer"))],
):
    """
    Return all chunks belonging to the same source document (media or resource),
    ordered by their position (chunk_index for media, page for resources).
    """
    _validate_silo_app_ownership(silo_id, app_id, db)
    try:
        chunks = SiloService.get_neighboring_chunks(silo_id, source_type, source_id, db)
        return {"source_type": source_type, "source_id": source_id, "chunks": chunks, "total": len(chunks)}
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


@silos_router.get(
    "/{silo_id}/metadata/{field}/values",
    summary="Get distinct values for a silo metadata field",
    tags=["Silos"],
)
async def get_metadata_field_values(
    app_id: int,
    silo_id: int,
    field: str,
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
    role: Annotated[AppRole, Depends(require_min_role("viewer"))],
    prefix: Annotated[Optional[str], Query(description="Filter by value prefix (case-insensitive)")] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
):
    """
    Distinct values for a metadata field — powers autocomplete in the filter UI.
    """
    _validate_silo_app_ownership(silo_id, app_id, db)
    try:
        values = SiloService.get_metadata_field_values(silo_id, field, prefix=prefix, limit=limit, db=db)
        return {"field": field, "values": values, "total": len(values)}
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


@silos_router.post(
    "/{silo_id}/documents/count",
    summary="Count documents matching a metadata filter (dry-run for delete-by-filter)",
    tags=["Silos"],
)
async def count_silo_documents(
    app_id: int,
    silo_id: int,
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
    role: Annotated[AppRole, Depends(require_min_role("editor"))],
    body: Annotated[SiloCountRequestSchema, Body()] = None,
):
    """
    Returns the number of documents matching the given filter.
    Pass an empty body or omit filter_metadata to count all documents.
    Used as dry-run before delete-by-filter.
    """
    if body is None:
        body = SiloCountRequestSchema()
    _validate_silo_app_ownership(silo_id, app_id, db)
    try:
        count = SiloService.count_docs_with_filter(
            silo_id,
            body.filter_metadata,
            db,
            min_content_length=body.min_content_length,
            max_content_length=body.max_content_length,
        )
        return {
            "silo_id": silo_id,
            "count": count,
            "filter_applied": body.filter_metadata is not None,
            "min_content_length": body.min_content_length,
            "max_content_length": body.max_content_length,
        }
    except Exception as e:
        logger.error(f"Error counting silo documents: {e}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@silos_router.post(
    "/{silo_id}/resources/{resource_id}/reindex",
    summary="Reindex a single repository resource into this silo",
    tags=["Silos"],
    responses={409: {"description": "A service used by this resource was retired, or the silo is a LightRAG silo"}},
)
async def reindex_silo_resource(
    app_id: int,
    silo_id: int,
    resource_id: int,
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
    role: Annotated[AppRole, Depends(require_min_role("editor"))],
):
    """
    Re-extracts and re-indexes a single Resource document into the silo.
    The resource must belong to a repository whose silo_id matches this silo.
    """
    _validate_silo_app_ownership(silo_id, app_id, db)
    from models.resource import Resource
    resource = db.query(Resource).filter(Resource.resource_id == resource_id).first()
    if not resource:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Resource not found")
    if resource.repository.silo_id != silo_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Resource does not belong to this silo",
        )
    ensure_not_lightrag(resource.repository.silo, LIGHTRAG_UNSUPPORTED_REINDEX_DETAIL)
    # Same exclusion as an upload: two LightRAG runs on one workspace do
    # read-modify-write on the same graph nodes, so concurrent merges silently
    # lose descriptions and source-ids. LightRAG's own guard is per-process and
    # would not see a run started by another uvicorn worker.
    from services import silo_indexing_lock

    lock_conn = silo_indexing_lock.acquire(silo_id)
    if lock_conn is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This silo is being indexed right now. "
                   "Please wait for it to finish before reindexing a file.",
        )
    try:
        # The blocking reindex below must not hold this request's read
        # transaction open across LightRAG's first-run CREATE INDEX
        # CONCURRENTLY — that mutual wait is the reindex deadlock.
        _end_read_transaction_before_lightrag(db)
        # Reindex is blocking I/O (DB + embedding HTTP + vector store); run it off the
        # event loop so it does not stall other requests on this worker.
        await asyncio.to_thread(SiloService.reindex_resource, resource)
        return {"message": f"Resource {resource_id} reindexed successfully", "resource_id": resource_id}
    except ServiceRetiredError:
        # Mapped to 409 by the global handler; already logged once by the lifecycle guard.
        raise
    except ValueError as e:
        # Includes ResourceNotIndexableError (no text / no embedding service): previous chunks are kept.
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(e))
    except ResourceIndexingError as e:
        if isinstance(e.__cause__, ServiceRetiredError):
            raise e.__cause__ from None
        # User-facing reason, also stored on the resource (e.g. the embedding service rejected its key).
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))
    except Exception as e:
        logger.error(f"Error reindexing resource {resource_id}: {e}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to reindex resource")
    finally:
        silo_indexing_lock.release(lock_conn, silo_id)


@silos_router.delete("/{silo_id}/documents",
                     summary="Delete documents from silo by IDs",
                     tags=["Silos"])
async def delete_silo_documents(
    app_id: int,
    silo_id: int,
    document_ids: Annotated[List[str], Body(..., embed=True)],
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
    role: Annotated[AppRole, Depends(require_min_role("editor"))],
):
    """
    Delete documents from a silo by their IDs.
    Example request body: {"document_ids": ["uuid-1", "uuid-2"]}
    """    
    try:
        # Validate silo exists and belongs to app
        _validate_silo_app_ownership(silo_id, app_id, db)
        
        # Delete documents using existing service method
        SiloService.delete_docs_in_collection(silo_id, document_ids, db)
        
        return {
            "message": f"Successfully deleted {len(document_ids)} document(s)",
            "deleted_count": len(document_ids)
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting silo documents: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error deleting documents: {str(e)}"
        ) 


@silos_router.post(
    "/{silo_id}/estimate-indexing",
    summary="Estimate LightRAG indexing cost",
    tags=["Silos"],
    response_model=CostEstimationResponseSchema,
)
async def estimate_indexing_cost(
    app_id: int,
    silo_id: int,
    request: Annotated[CostEstimationRequestSchema, Body(...)],
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
    role: Annotated[AppRole, Depends(require_min_role("editor"))],
):
    """
    Estimate the cost of indexing documents into a LightRAG silo.
    Returns estimated chunks, LLM calls, tokens, and optional cost range.
    """
    _validate_silo_app_ownership(silo_id, app_id, db)
    try:
        result = SiloService.estimate_indexing_cost(silo_id, request.documents, db)
        return CostEstimationResponseSchema(**result)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except LookupError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))


@silos_router.post(
    "/admin/pricing/refresh",
    summary="Refresh pricing catalog from providers (OMNIADMIN only)",
    tags=["Pricing"],
)
async def refresh_pricing_catalog(
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
):
    """
    Fetch and cache pricing from all providers (OpenAI, Anthropic, Mistral, Google).
    Requires OMNIADMIN role.

    Returns:
        Dict with 'success', 'failed', 'total', and 'details' fields.
    """
    from services.pricing_service import PricingService
    from models import User

    # Check if user is OMNIADMIN
    user = db.query(User).filter(User.user_id == auth_context.user_id).first()
    if not user or not user.is_omniadmin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only OMNIADMIN can refresh pricing catalog"
        )

    try:
        result = PricingService.update_pricing_catalog(db, force=True)
        return result
    except Exception as e:
        logger.error(f"Error refreshing pricing catalog: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to refresh pricing: {str(e)}"
        )


@silos_router.get("/{silo_id}/resources/{resource_id}/indexing-metrics")
def get_resource_indexing_metrics(
    app_id: int,
    silo_id: int,
    resource_id: int,
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
    role: Annotated[AppRole, Depends(require_min_role("viewer"))],
):
    """Return the summed indexing metrics for a specific resource.

    A resource can take more than one run to reach 'ready' (an interrupted
    batch resumed later, a manual reindex after a partial failure); this
    sums every run recorded for it instead of showing only the latest, which
    silently dropped every earlier run's cost/time/tokens.

    Returns 204 No Content when no metric has been recorded yet.
    """
    from repositories.indexing_metric_repository import IndexingMetricRepository
    from schemas.indexing_metric_schemas import IndexingMetricSchema

    _validate_silo_app_ownership(silo_id, app_id, db)

    summed = IndexingMetricRepository.get_summed_by_resource(db, resource_id=resource_id, silo_id=silo_id)
    if summed is None:
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    return IndexingMetricSchema(**summed)


@silos_router.get("/{silo_id}/indexing-metrics")
def get_silo_indexing_metrics(
    app_id: int,
    silo_id: int,
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
    role: Annotated[AppRole, Depends(require_min_role("viewer"))],
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
):
    """Return summed indexing metrics for all resources in a silo, with totals.

    Each resource's entry sums every run recorded for it (see
    ``get_resource_indexing_metrics``) instead of showing only its latest
    run, which silently dropped every earlier run's cost/time/tokens both
    per-resource and in the silo-wide totals below.
    """
    from repositories.indexing_metric_repository import IndexingMetricRepository
    from schemas.indexing_metric_schemas import (
        IndexingMetricSchema,
        SiloIndexingTotalsSchema,
        SiloIndexingMetricsResponseSchema,
    )

    _validate_silo_app_ownership(silo_id, app_id, db)

    summed_rows = IndexingMetricRepository.list_summed_by_silo(db, silo_id=silo_id, limit=limit, offset=offset)
    raw_totals = IndexingMetricRepository.get_silo_totals(db, silo_id=silo_id)

    metrics = [IndexingMetricSchema(**row) for row in summed_rows]
    totals = SiloIndexingTotalsSchema(**raw_totals)

    return SiloIndexingMetricsResponseSchema(
        metrics=metrics,
        totals=totals,
        count=len(metrics),
    )


# ---------------------------------------------------------------------------
# Knowledge-graph endpoint
# ---------------------------------------------------------------------------


@silos_router.get("/{silo_id}/graph")
def get_silo_graph(
    app_id: int,
    silo_id: int,
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
    role: Annotated[AppRole, Depends(require_min_role("viewer"))],
    max_nodes: int = Query(default=200, ge=1, le=1000),
    max_edges: int = Query(default=1000, ge=1, le=5000),
    entity_types: Optional[List[str]] = Query(default=None),
    search: Optional[str] = Query(default=None),
):
    """Return the knowledge graph for a LightRAG silo.

    - **409 Conflict**: silo is not a LightRAG silo.
    - **503 Service Unavailable**: Neo4j is unreachable or not configured.
    """
    from services.silo_graph_service import SiloGraphService
    from schemas.silo_graph_schemas import SiloGraphResponse, GraphNode, GraphEdge, GraphEntityType

    silo = _validate_silo_app_ownership(silo_id, app_id, db)

    if getattr(silo, "vector_db_type", None) != "LIGHTRAG":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Knowledge graph is only available for LightRAG silos.",
        )

    try:
        data = SiloGraphService.get_silo_graph(
            silo_id=silo_id,
            max_nodes=max_nodes,
            max_edges=max_edges,
            entity_types=entity_types or None,
            search=search,
            db=db,
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        )

    return SiloGraphResponse(
        nodes=[GraphNode(**n) for n in data["nodes"]],
        edges=[GraphEdge(**e) for e in data["edges"]],
        entity_types=[GraphEntityType(**t) for t in data["entity_types"]],
        node_count=data["node_count"],
        edge_count=data["edge_count"],
        total_nodes=data["total_nodes"],
        total_edges=data["total_edges"],
        truncated=data["truncated"],
    )


@silos_router.get("/{silo_id}/graph/neighbors")
def get_silo_graph_neighbors(
    app_id: int,
    silo_id: int,
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
    role: Annotated[AppRole, Depends(require_min_role("viewer"))],
    node_id: str = Query(..., min_length=1),
    depth: int = Query(default=1, ge=1, le=3),
    max_nodes: int = Query(default=200, ge=1, le=1000),
):
    """Return the entity subgraph rooted at one node (expand / center-here).

    - **404 Not Found**: the canonical id has no entity node.
    - **409 Conflict**: silo is not a LightRAG silo.
    - **503 Service Unavailable**: Neo4j is unreachable or not configured.
    """
    from services.silo_graph_service import SiloGraphService
    from schemas.silo_graph_schemas import SiloGraphResponse, GraphNode, GraphEdge, GraphEntityType

    silo = _validate_silo_app_ownership(silo_id, app_id, db)

    if getattr(silo, "vector_db_type", None) != "LIGHTRAG":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Knowledge graph is only available for LightRAG silos.",
        )

    try:
        data = SiloGraphService.get_node_neighbors(
            silo_id=silo_id,
            node_id=node_id,
            depth=depth,
            max_nodes=max_nodes,
            db=db,
        )
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        )

    return SiloGraphResponse(
        nodes=[GraphNode(**n) for n in data["nodes"]],
        edges=[GraphEdge(**e) for e in data["edges"]],
        entity_types=[GraphEntityType(**t) for t in data["entity_types"]],
        node_count=data["node_count"],
        edge_count=data["edge_count"],
        total_nodes=data["total_nodes"],
        total_edges=data["total_edges"],
        truncated=data["truncated"],
    )


@silos_router.get("/{silo_id}/graph/sources")
def get_silo_graph_sources(
    app_id: int,
    silo_id: int,
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
    role: Annotated[AppRole, Depends(require_min_role("viewer"))],
    ids: str = Query(..., min_length=1),
):
    """Resolve chunk ids (a node/edge's ``source_id``, SEP-joined) to the
    source documents + pages they were extracted from. Max 100 ids.

    - **409 Conflict**: silo is not a LightRAG silo.
    - **422 Unprocessable Entity**: more than 100 ids requested.
    """
    from services.silo_graph_sources_service import SiloGraphSourcesService
    from schemas.silo_graph_schemas import GraphSourcesResponse, GraphSource

    chunk_ids = [c.strip() for c in ids.split(",") if c.strip()]
    if len(chunk_ids) > SiloGraphSourcesService.MAX_IDS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Too many chunk ids requested (max {SiloGraphSourcesService.MAX_IDS}).",
        )

    silo = _validate_silo_app_ownership(silo_id, app_id, db)

    if getattr(silo, "vector_db_type", None) != "LIGHTRAG":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Knowledge graph is only available for LightRAG silos.",
        )

    sources = SiloGraphSourcesService.resolve_sources(silo_id, chunk_ids, db)
    return GraphSourcesResponse(sources=[GraphSource(**s) for s in sources])


@silos_router.get("/{silo_id}/resources/{resource_id}/file")
def download_silo_resource(
    app_id: int,
    silo_id: int,
    resource_id: int,
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
    role: Annotated[AppRole, Depends(require_min_role("viewer"))],
):
    """Serve a resource's file by resource_id alone, scoped to its silo.

    For "open the source PDF" links off a retrieved chunk: the playground
    knows a silo and a resource_id (parsed from the LightRAG chunk id — see
    CHUNK_ID_RESOURCE_PAGE_RE), not which repository the resource lives in.
    """
    from fastapi.responses import FileResponse
    from models.resource import Resource
    from services.resource_service import ResourceService

    _validate_silo_app_ownership(silo_id, app_id, db)

    resource = db.query(Resource).filter(Resource.resource_id == resource_id).first()
    if not resource or not resource.repository or resource.repository.silo_id != silo_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Resource not found in this silo")

    file_path, _ = ResourceService.download_resource_from_repository(
        app_id=app_id,
        repository_id=resource.repository_id,
        resource_id=resource_id,
        user_id=auth_context.identity.id,
        db=db,
    )
    import mimetypes
    return FileResponse(path=file_path, filename=resource.uri, media_type=mimetypes.guess_type(resource.uri)[0] or "application/pdf")


# ---------------------------------------------------------------------------
# LightRAG entity-type inference
# ---------------------------------------------------------------------------


@silos_router.post("/{silo_id}/lightrag/infer-entity-types", status_code=status.HTTP_202_ACCEPTED)
async def infer_entity_types(
    app_id: int,
    silo_id: int,
    background_tasks: BackgroundTasks,
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
    role: Annotated[AppRole, Depends(require_min_role("editor"))],
    body: InferEntityTypesRequest = Body(default=InferEntityTypesRequest()),
):
    """Kick off entity-type inference over the silo's uploaded documents.

    Returns a job id to poll; the proposal is never saved here, because the
    field is immutable after the first index and a human has to confirm it.
    """
    from db.database import SessionLocal
    from services.entity_type_inference_service import EntityTypeInferenceService

    _validate_silo_app_ownership(silo_id, app_id, db)

    if SiloService.is_lightrag_config_locked(silo_id, db):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This silo has already been indexed; entity types can no longer be changed.",
        )

    try:
        job_id = EntityTypeInferenceService.start(silo_id, body.ai_service_id, db)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    # A session of its own: the request's is closed when this returns.
    background_tasks.add_task(
        EntityTypeInferenceService.run, job_id, silo_id, body.ai_service_id, SessionLocal(),
        body.import_job_id,
    )
    return {"job_id": job_id, "status": "pending"}


@silos_router.post("/{silo_id}/lightrag/infer-entity-types/upload", status_code=status.HTTP_202_ACCEPTED)
async def infer_entity_types_upload(
    app_id: int,
    silo_id: int,
    background_tasks: BackgroundTasks,
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
    role: Annotated[AppRole, Depends(require_min_role("editor"))],
    files: Annotated[List[UploadFile], File(...)],
    ai_service_id: Annotated[Optional[int], Form()] = None,
):
    """Entity-type inference over PDFs picked in the ingestion dialog.

    On a brand-new silo the files are not saved until the ingestion is
    confirmed, so there is nothing for the job to read yet. These files are
    written to a staging directory that the job removes when it finishes; they
    are never added to the silo here.
    """
    from db.database import SessionLocal
    from services.entity_type_inference_service import EntityTypeInferenceService

    _validate_silo_app_ownership(silo_id, app_id, db)

    if SiloService.is_lightrag_config_locked(silo_id, db):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This silo has already been indexed; entity types can no longer be changed.",
        )

    pdfs = [f for f in files if (f.filename or "").lower().endswith(".pdf")]
    if not pdfs:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Only PDF files can be used to infer entity types.")

    staging_dir = tempfile.mkdtemp(prefix="entity-types-")
    try:
        for index, upload in enumerate(pdfs):
            # Index prefix keeps names unique; basename blocks path traversal.
            name = f"{index}-{os.path.basename(upload.filename)}"
            with open(os.path.join(staging_dir, name), "wb") as fh:
                fh.write(await upload.read())
        job_id = EntityTypeInferenceService.start(silo_id, ai_service_id, db)
    except ValueError as exc:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    background_tasks.add_task(
        EntityTypeInferenceService.run, job_id, silo_id, ai_service_id, SessionLocal(),
        None, staging_dir,
    )
    return {"job_id": job_id, "status": "pending"}


@silos_router.get("/{silo_id}/lightrag/infer-entity-types/{job_id}")
async def infer_entity_types_status(
    app_id: int,
    silo_id: int,
    job_id: str,
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
    role: Annotated[AppRole, Depends(require_min_role("viewer"))],
):
    """Poll an inference job: progress while running, the proposal when done."""
    from services.entity_type_inference_service import EntityTypeInferenceService

    _validate_silo_app_ownership(silo_id, app_id, db)

    job = EntityTypeInferenceService.status(job_id, db)
    # silo_id is checked so a job id cannot be read across silos.
    if not job or job.get("silo_id") != silo_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
    return job


# ---------------------------------------------------------------------------
# LightRAG vector rebuild (service-failure warnings repair path)
# ---------------------------------------------------------------------------

def _rebuild_app_error(exc) -> HTTPException:
    """Render a typed AppError with its error_code (the frontend repair flow keys on it)."""
    return HTTPException(
        status_code=exc.status_code,
        detail={"message": exc.message, "error_code": exc.error_code},
    )


@silos_router.get("/{silo_id}/lightrag/rebuild-estimate",
                  summary="Estimate a LightRAG vector rebuild",
                  tags=["Silos"])
async def rebuild_estimate(
    app_id: int,
    silo_id: int,
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
    role: Annotated[AppRole, Depends(require_min_role("administrator"))],
):
    """Counts, tokens, seconds and cost of re-embedding the silo's graph and chunks."""
    from services.lightrag_rebuild_service import LightRagRebuildService

    silo = _validate_silo_app_ownership(silo_id, app_id, db)
    try:
        return await asyncio.to_thread(LightRagRebuildService.estimate_rebuild, db, silo)
    except ServiceRetiredError:
        raise  # global handler → 409 SERVICE_RETIRED
    except (ConflictError, NotFoundError) as exc:
        raise _rebuild_app_error(exc)
    except HTTPException:
        raise  # preflight 503/509 with its detail
    except Exception as exc:
        logger.exception("Rebuild estimate failed for silo %s: %s", silo_id, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not estimate the vector rebuild",
        )


@silos_router.post("/{silo_id}/lightrag/rebuild-vectors",
                   summary="Start a LightRAG vector rebuild",
                   tags=["Silos"])
async def rebuild_vectors(
    app_id: int,
    silo_id: int,
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
    role: Annotated[AppRole, Depends(require_min_role("administrator"))],
):
    """Start the rebuild in the background (202). Runs once per silo at a time."""
    from services.lightrag_rebuild_service import LightRagRebuildService

    _validate_silo_app_ownership(silo_id, app_id, db)
    try:
        result = await asyncio.to_thread(LightRagRebuildService.start_rebuild, db, silo_id)
    except ServiceRetiredError:
        raise
    except (ConflictError, NotFoundError) as exc:
        raise _rebuild_app_error(exc)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Starting the rebuild failed for silo %s: %s", silo_id, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not start the vector rebuild",
        )
    return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content=result)


@silos_router.get("/{silo_id}/lightrag/rebuild-status",
                  summary="LightRAG rebuild progress",
                  tags=["Silos"])
async def rebuild_status(
    app_id: int,
    silo_id: int,
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
    role: Annotated[AppRole, Depends(require_min_role("administrator"))],
):
    from services.lightrag_rebuild_service import LightRagRebuildService

    silo = _validate_silo_app_ownership(silo_id, app_id, db)
    return LightRagRebuildService.rebuild_status(db, silo)
