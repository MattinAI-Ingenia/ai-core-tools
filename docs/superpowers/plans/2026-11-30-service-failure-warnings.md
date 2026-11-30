# Service Failure Warnings + LightRAG Rebuild Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Surface provider failures (dead LLM/embedding services, inconsistent indexes) as distinct red messages in chat with a repair link for admins, persistent warnings on silos/repositories/agent rows, and an in-platform LightRAG vector rebuild with time/cost estimate.

**Architecture:** Reuse the existing `ServiceHealthMixin` (`last_error`/`last_error_at` on `AIService`/`EmbeddingService`, written by `ServiceHealthService`) and extend it to query/chat paths. Silos get their own `last_error` (for index inconsistency) and rebuild-state columns via one migration. Structural failures raise typed `AppError`s that propagate to SSE `error` events (same mechanism as `SERVICE_RETIRED` in `agent_streaming_service.py:909`); the frontend maps new codes to red messages with role-gated repair links. Rebuild = the programmatic `rebuild_entities_vdb`/`rebuild_relationships_vdb`/`rebuild_chunks_vdb` functions from `lightrag.tools.rebuild_vdb` run in-process against the store's LightRAG instance.

**Tech Stack:** FastAPI + SQLAlchemy + Alembic; LangChain; LightRAG 1.5.8; React 18 + TypeScript + Tailwind; Vitest + Testing Library.

**Spec:** `.claude/specs/service-failure-warnings.md` (read both; the spec is the source of truth for behavior).

## Global Constraints

- Detection is passive only: record failures where real calls fail; **no periodic probes** (spec).
- Warnings auto-clear on first successful use; also cleared when connection settings change (`track_service_health` already does the latter for services).
- All user-facing text via i18n: keys in `en` + `es` + `eu` with identical key paths; `frontend/tests/I18nLocales.test.cjs` must pass (`npm test`).
- Frontend styling per `.github/instructions/frontend-design.instructions.md`; reuse `frontend/src/components/ui` components.
- No commits with GPG signing (`git commit -m` only).
- Backend tests: `SQLALCHEMY_DATABASE_URI=postgresql://test_user:test_pass@localhost:5433/test_db SECRET_KEY=<64 hex> .venv/bin/python -m pytest <tests> -q` (db_test via `docker compose -f docker/docker-compose.yaml --profile test up -d db_test`).
- Frontend tests: `cd frontend && npm test`.
- Migration naming: `silohealth001` (pattern: `ichat001`, `svceos001`); always verify downgrade.

## Review Focus

- A shared AIService failing lights every silo using it (correct per spec: service is dead, all consumers affected) — test that a silo whose services are healthy shows NO warning even when unrelated services are broken (Task 7 test).
- The success-clearing path must not add a DB write per call in the healthy case (`record_success` checks the loaded instance first) — regression test exists in Task 1's suite; keep it passing.
- 429 `credit_balance_exhausted` (structural) vs 429 rate-limit (transient) must classify differently — both arrive as OpenAI 429; only the message/code differs (Task 1 test).
- Agent-tool errors must NOT turn structural failures into the old "could not answer" string; only genuinely unknown errors fall back to it (Task 4 test).
- Rebuild must be refused when another rebuild is running for the same silo, across workers (DB-backed state, not in-memory) — Task 6 test.

---

### Task 1: ProviderError transience + ServiceHealthService query-path helpers

**Files:**
- Modify: `backend/utils/provider_errors.py`
- Test: `tests/unit/utils/test_provider_errors.py` (create if missing; check `tests/unit/utils/` layout)

**Interfaces:**
- Produces: `ProviderError.is_transient: bool` — True for `UNAVAILABLE`, `RETIRED`, and for `RATE_LIMIT` whose message lacks quota markers (`"credit_balance_exhausted"`, `"insufficient_quota"`, `"billing"`, `"plan"`); False for `AUTH` and quota `RATE_LIMIT`. Structural ≈ `not is_transient`.
- Produces: `classify_provider_error(exc, service_label)` already exists (reused by Tasks 3–4, no change).

- [ ] **Step 1: Write failing tests** — `test_quota_429_is_structural` (OpenAI 429 with `code: credit_balance_exhausted` → `is_transient is False`), `test_rate_limit_429_is_transient` (429 "rate limit reached" → `is_transient is True`), `test_auth_is_structural`, `test_5xx_is_transient`.
- [ ] **Step 2: Run** `pytest tests/unit/utils/test_provider_errors.py -q` → FAIL (no attribute).
- [ ] **Step 3: Implement** `is_transient` as a `@property` on `ProviderError` with the marker set above.
- [ ] **Step 4: Run** → PASS. Also run existing `tests/unit/utils/` to confirm no regression.
- [ ] **Step 5: Commit** `feat: provider error transience classification`

### Task 2: Silo health + rebuild columns (migration)

**Files:**
- Modify: `backend/models/silo.py`
- Create: `backend/alembic/versions/<rev>_silohealth001_silo_health_and_rebuild_state.py`
- Test: `tests/integration/test_silohealth001_migration.py` (follow `tests/integration/test_ichat001_migration.py` pattern)

**Interfaces:**
- Produces: `Silo.last_error: Text nullable`, `Silo.last_error_at: DateTime nullable`, `Silo.rebuild_state: String(16) nullable` (None | 'running'), `Silo.rebuild_progress: Text nullable` (JSON string `{stage, done, total}`).

- [ ] **Step 1: Write failing migration test** — upgrade adds the 4 columns; downgrade removes them; upgrade idempotent no-op on second run.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** migration + model columns. Copy the `ServiceHealthMixin` column definitions (plain Columns; do NOT apply `ServiceHealthMixin` to Silo — its reconfigure hook is service-specific; Silo errors clear on successful query in Task 3).
- [ ] **Step 4: Run** → PASS (upgrade, downgrade, re-upgrade).
- [ ] **Step 5: Commit** `feat: silo health and rebuild state columns`

### Task 3: Record failures in the LightRAG retrieval path

**Files:**
- Modify: `backend/tools/vector_stores/lightrag_store.py` (query result/error handling around `_run_on_collection_loop` usage, lines ~1846–1900, and the retriever wrapper that calls it)
- Modify: `backend/services/service_health_service.py` (only if a `record_silo_failure`/`record_silo_success` helper is cleaner than inline writes; prefer inline `Silo` bulk update via short session mirroring `record_failure`'s own-session pattern)
- Test: `tests/unit/tools/vector_stores/lightrag/test_lightrag_store.py`

**Interfaces:**
- Consumes: `classify_provider_error(exc, service_label)` (Task 1 usage), `ProviderError.is_transient`.
- Produces: on retrieval failure: `record_failure(AIService, silo.extract_service|keywords_service)` for LLM errors, `record_failure(EmbeddingService, silo.embedding_service)` for embedding errors (attribute name for query-time embedding per `storage_config`/factory: the query embedding uses the silo's embedding service — implementer verifies which role the failing call belongs to from the exception's origin; when ambiguous, record on extract + embedding both); on `VectorStorageEmptyError`: set `Silo.last_error`/`last_error_at` (bulk update, own session). On success: `record_success(...)` for the same roles and clear `Silo.last_error` if set.
- Produces (for Task 4): structural failures are **re-raised** as typed errors after recording (Task 4 defines `backend/utils/service_failure_errors.py` with the factories; to avoid a forward dependency, Task 3 calls them via a small lazy-import shim `_silo_failure_exc(silo, service, error)` that imports `silo_service_failure` / `silo_index_inconsistent` from that module — write the call sites now with a stub raising the raw error, then switch to the typed factories in Task 4).

- [ ] **Step 1: Write failing tests** — (a) `test_query_failure_records_service_failure`: fake rag whose `aquery_llm` raises OpenAI 429 quota; assert `ServiceHealthService.record_failure` called with the keywords/extract AIService and that the error still surfaces (raise preserved); (b) `test_query_success_clears_service_failure`: service with `last_error` set → success clears it; (c) `test_vector_storage_empty_sets_silo_error`: `VectorStorageEmptyError` → `Silo.last_error` set to the message; (d) `test_structural_error_reraises`: quota 429 re-raises (after Task 4 wiring: as typed error).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** wrap points (query call + success return) in `lightrag_store.py`.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat: record service health on LightRAG retrieval`

### Task 4: Typed service-failure errors + agent-tool propagation + agent LLM recording

**Files:**
- Create: `backend/utils/service_failure_errors.py`
- Modify: `backend/tools/agentTools.py` (~2440–2460 catch block)
- Modify: `backend/services/agent_execution_service.py` (turn-level except ~3285; streaming emission in `backend/services/agent_streaming_service.py` ~909 area if the new errors need a dedicated SSE branch — reuse `exc.to_dict()` pattern from approval errors, line 341)
- Test: `tests/unit/tools/test_agent_tool_error_propagation.py` (or nearest existing agentTools test module); `tests/unit/services/test_service_failure_errors.py`

**Interfaces:**
- Produces: `ServiceCallFailedError(AppError)` with `def __init__(self, *, message, code, service_name, app_id=None, target_id=None)` and `def to_dict(self)` returning `{"message", "code", "service_name", "app_id", "target_id"}`. Three module-level factories: `agent_service_failure(agent, error) -> AgentServiceFailedError` (code `AGENT_SERVICE_FAILED`, target_id=agent.agent_id), `silo_service_failure(silo, service, error) -> SiloServiceFailedError` (code `SILO_SERVICE_FAILED`, target_id=silo.silo_id, message names silo + service), `silo_index_inconsistent(silo, error) -> SiloIndexInconsistentError` (code `SILO_INDEX_INCONSISTENT`). Status 500.
- Produces: `agentTools.py` catch re-raises `ServiceCallFailedError` (before the generic `return "The specialist could not answer..."`), alongside the existing `except ServiceRetiredError: raise`. Transient errors keep the existing graceful string path.
- Produces: `agent_execution_service.py` turn except: for provider-classified exceptions from the agent's own LLM call — `record_failure(AIService, agent.ai_service, err)`; on turn success, `record_success(AIService, agent.ai_service)`. Typed service errors are re-raised (not re-classified). Chat turns (`turn_config is not None`) keep their summary behavior: typed errors pass through, others unchanged.
- Produces: `agent_streaming_service.py`: in the error-event emission, if the exception has `to_dict`, emit its dict as the event data (mirroring approval errors) so the frontend gets `code`, `service_name`, `target_id`.

- [ ] **Step 1: Write failing tests** — (a) error factories produce correct code/fields; (b) agent tool with an inner function raising quota-429 `ServiceCallFailedError` propagates instead of returning the string; (c) transient 429 rate-limit still returns the graceful string; (d) `agent_streaming_service` emits `to_dict()` payload for typed errors (unit-test the emission helper).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** the module + the three call-site changes.
- [ ] **Step 4: Run** → PASS; run the full `tests/unit/tools/` suite for regressions.
- [ ] **Step 5: Commit** `feat: typed service-failure errors reach chat as red turn errors`

### Task 5: Health fields in silo and agent list/detail responses

**Files:**
- Modify: `backend/schemas/silo.py` (find the list/detail response schema), `backend/services/silo_service.py` (serializer)
- Modify: `backend/schemas/agent.py`, `backend/services/agent_service.py` (same pattern)
- Test: `tests/integration/routers/test_silos.py` / nearest existing silo router tests; `tests/integration/routers/test_agents*.py`

**Interfaces:**
- Produces: Silo responses gain `health: {status: "ok"|"warning", source: Optional[str] ("embedding_service"|"extract_service"|"keywords_service"|"silo"), message: Optional[str], since: Optional[datetime]}` — warning iff any of the silo's services has `last_error` non-null, or `Silo.last_error` is set. Agent responses gain `service_health: {status, message, since}` derived from the agent's `AIService.last_error`. Eager-load the two/three services to avoid N+1 (follow the existing eager-load pattern in the list serializer).

- [ ] **Step 1: Write failing tests** — silo with failing embedding service returns `health.status == "warning"`, `source == "embedding_service"`; healthy silo returns `status == "ok"`; agent with failing service returns `service_health.status == "warning"`.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** schema + serializer.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat: expose service health on silo and agent responses`

### Task 6: Rebuild estimate + rebuild endpoint + progress

**Files:**
- Create: `backend/services/lightrag_rebuild_service.py`
- Modify: `backend/routers/internal/silos.py`
- Test: `tests/unit/services/test_lightrag_rebuild_service.py` (mock storages)

**Interfaces:**
- Consumes: `lightrag.tools.rebuild_vdb.rebuild_entities_vdb / rebuild_relationships_vdb / rebuild_chunks_vdb` (programmatic, async, take `graph`, `vdb`, `global_config`, `progress_callback`); the store's LightRAG instance via the existing `VectorStoreFactory`/`LightRAGVectorStore` open path (same as `silo_66` verification script); `PricingService.get_embedding_pricing(session, model_name)` for cost.
- Produces: `LightRagRebuildService.estimate_rebuild(db, silo) -> {"entities": int, "relationships": int, "chunks": int, "estimated_tokens": int, "estimated_seconds": int, "estimated_cost_usd": float|None}` — counts from the workspace's graph/KV storages (iter counts, same sources `rebuild_vdb` uses); tokens ≈ total_chars/4; seconds = measured rate from a 16-item sample embed of the silo's embedding service (extrapolate); cost from `PricingCatalog` (`None` when the model is absent → frontend shows tokens only).
- Produces: `LightRagRebuildService.start_rebuild(db, silo_id) -> {"already_running": bool}` — refuses with `409 SILO_REBUILD_RUNNING` (typed `AppError`) when `Silo.rebuild_state == 'running'`; otherwise sets `rebuild_state='running'`, launches a daemon thread (own DB session, same pattern as `hitl_expiry_worker`), runs the three rebuild functions in the store's collection loop, updates `rebuild_progress` (`{stage, done, total}`) via progress callback, then sets `rebuild_state=None`, clears `Silo.last_error`, records `record_success(EmbeddingService, silo.embedding_service)`; on failure sets `rebuild_state=None` and `Silo.last_error` to the failure summary.
- Produces: routes in `routers/internal/silos.py`, all `@require_min_role(AppRole.ADMINISTRATOR)`:
  - `GET /internal/apps/{app_id}/silos/{silo_id}/lightrag/rebuild-estimate` → estimate dict (409 `SILO_NOT_LIGHTRAG` when vector_db_type != 'LIGHTRAG').
  - `POST /internal/apps/{app_id}/silos/{silo_id}/lightrag/rebuild-vectors` → 202 `{"already_running": false}`.
  - `GET /internal/apps/{app_id}/silos/{silo_id}/lightrag/rebuild-status` → `{"running": bool, "progress": {...}|null}`.

- [ ] **Step 1: Write failing tests** — (a) estimate math on fake storages (counts, tokens = chars/4, seconds from fake sample rate, cost from fake pricing); (b) start_rebuild refuses when `rebuild_state='running'`; (c) successful run clears `rebuild_state` and `Silo.last_error`; (d) failed run records `last_error` and clears state; (e) route permission: EDITOR gets 403.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** service + routes.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat: LightRAG vector rebuild with estimate and progress`

### Task 7: Frontend — chat red messages + role-gated repair link + i18n

**Files:**
- Modify: `frontend/src/components/playground/chatTransport.ts` (new codes in `STREAM_ERROR_CODES` + a typed payload read)
- Modify: the chat error-rendering component(s) that currently show `serviceRetired` — follow the same path; grep `serviceRetired` in `frontend/src/components/`
- Modify: i18n `frontend/src/i18n/locales/{en,es,eu}/common.json`
- Test: `frontend/tests/ui/` (add render tests mirroring existing transport/error tests)

**Interfaces:**
- Consumes: SSE error payloads from Task 4 (`{code, message, service_name, app_id, target_id}`); `useUser()` role check (`AppRole` ≥ ADMINISTRATOR — reuse the existing role helper used by admin-gated UI).
- Produces: codes `agent_service_failed`, `silo_service_failed`, `silo_index_inconsistent` → distinct red messages: chat user sees "{message} — {t('serviceFailure.contactIt')}" with the cause; ADMINISTRATOR+ additionally sees a link: `silo_service_failed`/`silo_index_inconsistent` → `/apps/{app_id}/silos/{target_id}` (silo detail, repair panel from Task 9); `agent_service_failed` → `/apps/{app_id}/agents/{target_id}`. Transient errors keep today's behavior (no new UI).

- [ ] **Step 1: Write failing UI tests** — red message rendered per code with the service name; non-admin sees no repair link; admin sees the link with correct route.
- [ ] **Step 2: Run** `npm run test:ui` → FAIL.
- [ ] **Step 3: Implement** transport mapping + component changes + keys in 3 locales (naming: `serviceFailure.*`).
- [ ] **Step 4: Run** `npm test` → PASS (includes I18n parity).
- [ ] **Step 5: Commit** `feat: red service-failure messages in chat with admin repair link`

### Task 8: Frontend — silo/repo badges + agent red rows

**Files:**
- Modify: `frontend/src/pages/SilosPage.tsx` (+ types in `frontend/src/types/`)
- Modify: the repositories list/detail component that shows the silo link (grep repository page for silo association)
- Modify: `frontend/src/pages/AgentsPage.tsx`
- Modify: i18n files (same 3)
- Test: `frontend/tests/ui/`

**Interfaces:**
- Consumes: `health` / `service_health` fields from Task 5.
- Produces: amber/red badge on silo rows (warning) and repository rows (derived from its silo's health via the repository list response — if the repository response does not carry silo health, add it to the repository serializer in `backend/schemas/` as part of this task, backend test included); agent rows get a red accent (border/left indicator per design instructions) when `service_health.status == "warning"`, with tooltip = the message.

- [ ] **Step 1: Write failing UI tests** — badge appears for warning silo/repo; agent row gets the red accent class for warning service.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** (+ backend serializer addition if needed, with its test).
- [ ] **Step 4: Run** both suites → PASS.
- [ ] **Step 5: Commit** `feat: service-failure badges on silos, repositories and agents`

### Task 9: Frontend — silo repair panel (estimate + run + progress)

**Files:**
- Modify: silo detail page component for LIGHTRAG silos (the route `/apps/:appId/silos/:siloId`; find the component in `frontend/src/pages/`)
- Modify: `frontend/src/services/api.ts` (three new calls)
- Modify: i18n files
- Test: `frontend/tests/ui/`

**Interfaces:**
- Consumes: Task 6 endpoints (`rebuild-estimate`, `rebuild-vectors`, `rebuild-status`).
- Produces: on LIGHTRAG silo detail, a "Regenerate vectors" section: shows estimate (entities/relationships/chunks counts, ~time, ~cost € or tokens); button (ADMINISTRATOR+; hidden or disabled below) starts the rebuild with confirm dialog; polls status (2 s) and shows progress bar from `progress`; on completion shows success and clears the silo warning badge (refetch silo).

- [ ] **Step 1: Write failing UI tests** — estimate renders; admin sees enabled button, editor sees disabled/hidden; polling renders progress; completion clears warning state.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** panel + api calls + i18n keys (`siloRebuild.*`).
- [ ] **Step 4: Run** `npm test` → PASS.
- [ ] **Step 5: Commit** `feat: silo vector rebuild panel with estimate and progress`

### Task 10: Full-suite verification + dev-stack smoke

- [ ] **Step 1:** `pytest tests/unit -q` and the touched integration tests green.
- [ ] **Step 2:** `cd frontend && npm test` green.
- [ ] **Step 3:** Rebuild the dev backend image and smoke on the dev stack: break nothing; verify with the live dev DB that silo 66 (now healthy) shows no badge and a query succeeds; if a silo with a dead service exists, verify the badge + red chat message appear. (Only read-only checks on dev; no destructive rebuilds unless the user asks.)
- [ ] **Step 4:** Commit any doc updates; update `docs/` only if user-visible behavior docs exist for silos (check `docs/guides/chat-bot/`).
