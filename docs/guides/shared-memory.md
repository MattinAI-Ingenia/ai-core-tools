# Shared Agent Memory

> Part of [Mattin AI Documentation](../README.md)

## Overview

A **Memory** is a long-term store of short facts ("the customer prefers invoices in euros") that belongs to an App and can be attached to several agents. It is separate from conversation memory (`has_memory`, the LangGraph checkpointer): conversation memory holds one conversation's history, a Memory holds durable facts learned across conversations.

- **Read**: each attached memory the agent may read becomes a `recall_<name>` tool the model calls when it needs a fact. Nothing is injected into the prompt.
- **Write**: every `write_every_n_turns` turns of a conversation, a background job asks an LLM to extract durable facts from those turns and stores them as vectors.
- **Access per link**: each agent-memory link can allow read, write or both, see [Access per link](#access-per-link).

```
turn ends ──► buffer row per active memory with W (memory_pending_turn)
                     │  N completed turns
                     ▼
         background job: LLM extracts facts ──► silo of the memory key (vector store)
                                                        ▲
agent turn ──► recall_<name>(query) ──► similarity search ┘
```

## Data model

| Entity | Purpose |
|---|---|
| `Memory` | App-scoped: `name` (unique per App, case-insensitive), `scope` (`user`/`open`), `vector_db_type`, `embedding_service_id`, optional `ai_service_id` (extraction LLM; empty = the agent's own), `extraction_prompt`, `write_every_n_turns` (1-100, default 5), `recall_k` (1-20, default 5), `default_access` (`read`/`write`/`read_write`, NOT NULL, default `read_write`), `context_turns` (0-10, default 2, migration `agmem007`: turns kept as [context](#turn-buffer), 0 = none), `max_facts` (10-1000, `NULL` = no cap, default) and `cap_strategy` (`oldest`/`merge_oldest`/`llm_forget`, default `oldest`), migration `agmem008`, see [Fact cap](#fact-cap) |
| `AgentMemory` (`agent_memories`) | Agent-Memory association (N:M) with an optional `description` (0-1000 chars) that overrides the memory's own (see [Effective description](#effective-description)) and optional per-agent overrides `recall_k` (1-20), `write_every_n_turns` (1-100) and `access` (`read`/`write`/`read_write`); `NULL` inherits the memory's value (`access`: its `default_access`) |
| Memory silo | Hidden `Silo` with `Silo.memory_id` set, named `memory_{id}_{u\|e\|o}_{suffix}`. Its vectors (created on first write) live in its own collection `silo_{id}` with PGVector; with Qdrant, all silos of a memory share one collection, see [Vector layout](#vector-layout) |
| `memory_pending_turn` | Buffer: one row per (turn, active memory with write) with the user text, the final answer and the silo key at record time. After a successful extraction the newest `Memory.context_turns` rows (default 2) of each (conversation, memory, silo key), counting its earlier context rows, are kept as **context rows** (`processed_at` set, migration `agmem003`); the other rows are deleted |
| `Agent.memory_enabled` | Per-agent switch (default `true`); off keeps the associations but disables read and write |
| `Conversation.memory_excluded` | Conversation excluded from memory writes |
| `Conversation.memory_updated_at` | Last time an extraction of the conversation inserted facts (migration `agmem004`). Exposed on `GET /internal/conversations/{id}` |

`scope`, `vector_db_type` and `embedding_service_id` are **immutable** after creation (sending the same value is accepted). The extraction prompt is mandatory; the create form preloads the default from `backend/system_defaults.yaml` (`memory.default_extraction_prompt`, also `GET /internal/apps/{id}/memories/default-prompt`). The input description, the fact format, the JSON output format and the safety rules are appended by the code (a fixed suffix) and cannot be edited. The current default prompt applies only to **new** memories: existing ones keep their prompt.

Memory silos are hidden: they never appear in silo lists, quotas, tier counters, freeze, exports or "used by", cannot be assigned to an agent and answer 404 by id, like [App Chat](../ai/app-chat.md) temp silos. Migrations: `agmem001` (tables), `agmem002` (per-agent overrides), `agmem003` (`memory_pending_turn.processed_at`), `agmem004` (`Conversation.memory_updated_at`), `agmem005` (`Memory.default_access`, `agent_memories.access`; existing memories end up `read_write` and links `NULL`, so nothing changes; the downgrade drops both columns and their CHECKs), `agmem007` (`Memory.context_turns`), `agmem008` (`Memory.max_facts`, `Memory.cap_strategy`; existing memories end up with no cap and `oldest`; the downgrade drops both columns and their CHECKs, and the `last_seen_at` already written stays and is ignored).

## Access per link

Each link says what the agent may do with the memory. The memory sets a default, the link may override it.

| Value | Read (R) | Write (W) |
|---|---|---|
| `read` | Yes | No |
| `write` | No | Yes |
| `read_write` | Yes | Yes |

**Inheritance.** `Memory.default_access` is NOT NULL (default `read_write`). `agent_memories.access` is one of the same values or `NULL` = inherit. Effective access = `access ?? default_access`, recomputed on every turn (`effective_access` in `backend/tools/memory/settings.py`).

**Read (R).** Only memories with effective R get the `recall_<name>` tool and a mention in the prompt hint. A write-only memory can be active without any tool.

**Write (W).** Only links with effective W buffer turns and are extracted. The agent also needs `has_memory`, a conversation that is not excluded and a turn that is not App Chat. A link without W creates no buffer rows and no LLM calls. The playground "Exclude from memory" toggle appears only for agents with `has_memory`, `memory_enabled` and at least one link with W, and the "Memory updated" badge links to the only memory with W (the list if there are several).

**Sub-agents.** Only R counts: a sub-agent gets `recall_*` tools for its own links with R and never records turns, so W has no effect there.

**Without a conversation.** The backend accepts W on agents without `has_memory` but writes nothing. The UI disables an explicit W on those agents and warns about an inherited `write`. This is temporary, until the future spec `memory-stateless-write`.

**Description.** It is required only on links with effective R, also when editing the memory: clearing the memory's description or changing its `default_access` can answer 422 (see [Effective description](#effective-description)).

**Losing W purges the buffer** when the change is saved, in the same transaction as the change, with bounded lock timeouts:

| Change | Rows deleted (pending, paused and context) |
|---|---|
| Save an agent with a link that loses W | That link's rows in the agent's conversations, as when unlinking |
| Change `Memory.default_access` from a value with W to one without | Only the rows of agents that inherit; links with an explicit `access` are untouched |

If the locks cannot be taken the request answers **503 + `Retry-After`** and nothing changes. Gaining W recovers nothing. An extraction racing a change re-checks, before writing facts, that the link exists and has W: when the save-time purge already deleted its rows it logs `memory_gone`; `no_write_access` appears only when the access changed without a purge reaching those rows. Either way the rows are dropped and nothing is written.

**Use cases** (washing-machine after-sales chatbots):

| Memory | Scope | Access |
|---|---|---|
| Solutions | `open` | `read` for the customer chatbot, `read_write` for the technicians' assistant |
| Complaints | `open` | `write` (customers' chatbot only feeds it) |
| My washing machine | `user` | `read_write` |
| User profile | `user` | `read` for the specialists, `read_write` for onboarding |

**Write-only caveat.** A sub-agent with its own `read` / `read_write` link to the same memory gives a write-only parent agent a way to read it through that sub-agent's tool. This is by design: the sub-agent's own link decides.

## Scopes and silo keys

Each memory has one silo per key. A key never mixes with another:

| Channel / situation | `user` scope | `open` scope |
|---|---|---|
| Playground (internal user) | One silo per user | One common silo for everyone |
| Public API with `external_id` for that memory | One silo per `external_id` | One silo per `external_id` |
| Public API without `external_id` | Memory inactive for the turn (an API key is not a user) | The common silo (same one as the playground) |

A silo is created on the first **write**. Reading a key with no silo returns "no memories" and creates nothing.

### Vector layout

| Store | Collections | Isolation between keys |
|---|---|---|
| PGVector | One collection `silo_{id}` per silo (a row in `langchain_pg_collection`, so practically free) | Separate collections |
| Qdrant | One collection `memory_{memory_id}` per memory, shared by all its silos | Every fact carries `metadata.silo_key` = its silo id. Search, listing, edit and delete filter by it, so a fact id of another key is "not found". `is_tenant` keyword index on `metadata.silo_key`, HNSW per tenant only (`m=0`, `payload_m=16`) |

In Qdrant every collection costs memory, disk and start-up time whatever its size, so one per key degraded with thousands of keys. With one per memory, the cost grows with the number of memories, not keys. Reset, member removal and user deletion delete a key's points by filter; deleting the memory drops its collection. The public API is unchanged.

## Channels

Memory is active only where a router explicitly adds the identity to the turn.

| Channel | Memory |
|---|---|
| Playground `/chat`, `/chat/stream` | Yes |
| Public API `/call`, `/call/stream` | Yes |
| App Chat, MCP, A2A, OpenAI-compatible, scheduled tasks, marketplace, platform chatbot | No |
| Approval resume (`/approvals/.../decisions`) | No tools on the resumed leg (see [Approvals](#approvals)) |

Sub-agents (agent-as-tool) get their own memory tools with the identity of the turn. Sub-agent calls never record turns.

## Reading

- One `recall_<slug>` tool per active memory with effective read (`read` / `read_write`, see [Access per link](#access-per-link)), with the [effective description](#effective-description). The name is unique among the agent's tools.
- The tool looks the silo up per call and runs a similarity search (`recall_k` results). Failures and timeouts (8 s) return "No memories available."; they never fail the turn.
- `recall_k` (and the extraction cadence below) can be overridden per agent on the link: `NULL` inherits the memory's value.
- Recalled text is wrapped in a `<memory_notes>` block marked as data and neutralised, so stored facts are not instructions.

## Writing

- Only agents with **conversation memory** (`has_memory`) and `memory_enabled` record turns, and only for links with effective write (`write` / `read_write`); with `has_memory` off the agent can only read.
- Each completed turn (user text + final answer, no tool traces) adds one buffer row per active memory with effective write. Failed, cancelled, step-limited and unanswered approval turns record nothing.
- When a memory has at least `write_every_n_turns` completed turns for a conversation, an in-process job extracts facts from the oldest `max(N, 20)` turns. Each memory counts independently.
- A conversation that goes quiet is also extracted: the [buffer sweep](#buffer-sweep) memorizes the pending turns of a pair idle for [`memory_idle_flush_hours`](#buffer-timers), even below N. The sweep is also the retry of extractions that were skipped (`saturated`, `claimed_elsewhere`) or failed transiently.
- The extraction is serialised per (conversation, memory) with a session-level advisory lease: rows are read and the transaction is committed, the **LLM is called with no open transaction**, embeddings are computed before taking the shared silo lock, and each key group is written in a short transaction that re-checks the memory and the buffer rows. If the call fails, the rows stay and the next trigger includes them. No row locks are held during extraction.
- Each `User:` line reaches the LLM with the turn's date, `[YYYY-MM-DD]` (the database date, no time or zone). The fixed suffix tells the model to turn relative dates ("tomorrow", "last week") into absolute ones computed from that date.
- **Context.** After a successful extraction, the newest `context_turns` turns (per memory, 0-10, default 2) of each (conversation, memory, silo key) stay in `memory_pending_turn` as context rows. The earlier context counts too, so a batch smaller than `context_turns` (N=1, an idle flush) does not shrink it: once that many turns were processed there are always exactly the last `context_turns`. The next extraction for that key receives them in a `<context>` block, only to understand the conversation: no facts are extracted from them. Context rows do not count toward the N-turn cadence.
- The fixed suffix (added by the code, not editable) describes the input (conversation and context), the fact format (self-contained, explicit subject, absolute dates, only the current value when the user corrects something), the rule that facts stated only in `<context>` are never output, and the output format and safety rules.
- Facts are deduplicated by deterministic id (`uuid5` of silo and normalised fact), so a repeated fact is not stored twice. [Consolidation](#consolidation) also compares candidates with similar existing facts.
- Output is validated strictly (`{"facts": [...]}`), trimmed to the global caps and passed through a deterministic filter that drops secrets, URLs and injection-looking facts. An invalid answer or a provider rejection (400/413/422) drops that batch. Failed paths (`invalid_output`, `provider_rejected`, `memory_gone`, `no_write_access`, `access_revoked`) delete their batch and keep no new context rows (context rows from an earlier successful extraction stay).
- The extraction never delays the answer; if `AICT_MEMORY_MAX_CONCURRENT_EXTRACTIONS` jobs run, new triggers are skipped (`saturated`) and the turns wait for the next one.
- A system AI service used for extraction is billed to the user of the turn.

Limits: `AICT_MEMORY_MAX_FACTS_PER_EXTRACTION` (20), `AICT_MEMORY_MAX_CHARS_PER_FACT` (500), turn text 8000 chars, at most 200 buffer rows per (conversation, memory), context rows included (oldest dropped, see [Buffer cap](#buffer-cap)).

### Turn buffer

`memory_pending_turn` holds one row per (turn, active memory with write). Two kinds of rows share the table, told apart by `processed_at`:

| `processed_at` | Kind | Meaning |
|---|---|---|
| `NULL` | Pending | Waits for extraction (`assistant_text` is also `NULL` while an approval is unanswered) |
| set | Context | Kept after a successful extraction; passed to the next one in `<context>`, never extracted again |

The cadence count and the batch read filter `processed_at IS NULL`; the context read filters `IS NOT NULL`. The 200 cap counts every row. Context is per silo key (user / `external_id` / open): each key group of a batch receives only its own context rows, at most the newest `context_turns`.

**Cadence and batch.** A memory is due when its completed pending turns reach the effective `write_every_n_turns` (the agent link's override, else the memory's value). The batch is the oldest `max(N, 20)` completed turns, each trimmed so the conversation block stays within 48 000 characters. Only one extraction runs per (conversation, memory) at a time, through the advisory lease. Extractions run on a thread pool bounded by `AICT_MEMORY_MAX_CONCURRENT_EXTRACTIONS`; when it is saturated nothing is queued (`saturated`) and the rows wait for the next trigger.

**Lifecycle (N = 5, `context_turns` = 2, one key).**

| Turn | What happens |
|---|---|
| 1-5 | Buffered as pending; the 5th makes the memory due and triggers an extraction with an empty `<context>` |
| after the extraction succeeds | Rows 1-3 are deleted; rows 4-5 become context |
| 6-10 | Buffered; the 10th triggers the next extraction, with 4-5 inside `<context>` |
| after it succeeds | Rows 4-5 and 6-8 are deleted; rows 9-10 become context |

`retire_processed` does this in the same transaction as the fact write: of the key's previous context rows (`FOR UPDATE SKIP LOCKED`) plus the batch, it keeps the newest `context_turns` as context and deletes the rest. Lowering `context_turns` applies at the next extraction (its `<context>` already uses the new value); raising it fills up as turns are processed; 0 keeps none.

**Who deletes context rows** (and pending ones); nothing outside this list does:

- The next successful extraction of that key: only the rows beyond the newest `context_turns`.
- The [buffer cap](#buffer-cap), oldest rows first, only while extractions keep failing.
- Deleting the conversation (foreign-key cascade) or resetting it.
- Excluding the conversation.
- Unlinking the memory from the agent, or deleting the memory.
- Deleting the user or removing a member from the App.
- The [buffer sweep](#buffer-sweep): context rows of a pair idle longer than [`memory_context_retention_days`](#buffer-timers).

A memory **reset does not** delete them (deliberate): retention does, later.

#### Buffer cap

`MAX_PENDING_TURNS_PER_CONVERSATION = 200` per (conversation, memory). It is normally never reached: the buffer only grows when extractions keep failing. Over the cap the oldest rows are deleted and `buffer_overflow` is logged. Context rows are counted, so a client that rotates `external_id` inside one conversation cannot grow the buffer without bound. "Completed turns" for N do not count them. Each turn text is truncated to 8 000 characters.

#### Buffer timers

Two global system settings, the same for every memory and agent (they are buffer housekeeping, not agent behaviour). An omniadmin changes them on the **System settings** page (category "Agent memory"); an `AICT_SYSTEM_*` environment variable overrides the page, and `backend/system_defaults.yaml` holds the defaults.

| System setting | Env override | Range | Default | Effect |
|---|---|---|---|---|
| `memory_idle_flush_hours` | `AICT_SYSTEM_MEMORY_IDLE_FLUSH_HOURS` | 0-48 | 1 | Hours without activity before pending turns are extracted. 0 = off |
| `memory_context_retention_days` | `AICT_SYSTEM_MEMORY_CONTEXT_RETENTION_DAYS` | 3-365 | 7 | Days without activity before context rows are deleted |

The sweep reads both at its start, so a change applies at the next sweep; nothing is deleted or extracted at save time. A value outside its range is clamped (WARNING in the log); an unreadable one falls back to the default. The minimum retention (3 days) is above the maximum flush (48 h), so the context of a pair is not expired before its pending turns are flushed.

#### Buffer sweep

One background worker (`backend/services/memory_sweep_worker.py`, started in the app lifespan) sweeps the buffer at startup and then every `AICT_MEMORY_SWEEP_INTERVAL_SECONDS` (3600), counted from the end of the previous sweep. Granularity is therefore hourly: a 1 h flush can take about 2 h.

**Last activity** of a (conversation, memory) pair is the newest `create_date` of its buffer rows (pending, paused and context), on the database clock. There is no index: each phase runs one aggregate query.

| Phase | What it does | Runs when |
|---|---|---|
| 1. Retention | Deletes **context rows** of pairs idle longer than `memory_context_retention_days`. Never pending or paused rows | Always: also with the kill switch off, a disabled agent, an excluded conversation, a link without W or no link |
| 2. Idle flush | Extracts the pending turns of eligible pairs | Only with the kill switch on and `memory_idle_flush_hours` > 0 |

Retention deletes in batches of 1000 (`FOR UPDATE SKIP LOCKED`), each in its own short transaction with timeouts; idleness is evaluated in the same statement as the delete. A shutdown stops after the batch in flight.

**A pair is eligible for the flush** when all of these hold:

- the pair is idle longer than `memory_idle_flush_hours`;
- at least one completed pending turn;
- the conversation is not excluded;
- the agent has `has_memory` and `memory_enabled`;
- the link exists and has effective W.

Every eligible pair is processed on every sweep, with no cap, grouped by conversation and oldest first. Each conversation runs the normal extraction with the threshold set to 1 for its eligible memories (the others keep N), one batch per pair and sweep.

**Pool sharing.** Sweep extractions count toward `AICT_MEMORY_MAX_CONCURRENT_EXTRACTIONS`. With a bound above 1 the sweep always leaves one slot to turns; with 1 it uses the only slot when it is free. The sweep waits for a slot (a turn trigger still skips with `saturated`) and waits for its own extractions before releasing the lock, for 15 minutes at most in all. After that it starts no more extractions and releases the lock. This holds even if an LLM never answers: a provider that trickles bytes never hits the client's read timeout. Extractions still running keep their thread and their per-pair lease. The pairs it did not reach wait for the next sweep.

**Lock.** A session advisory lock (`pg_try_advisory_lock`, dedicated connection, no open transaction) lets one replica or worker sweep at a time. PostgreSQL releases it if the process dies. The replica that sweeps uses 2 extra database connections while it sweeps (the lock and the sweep session); its extractions use the usual ones.

**Logs.** One INFO line per sweep, `memory sweep: flushed=<conversations> expired_rows=<n> idle_flush_hours=<h> context_retention_days=<d> duration_ms=<n>` (the settings that sweep applied), and `trigger=turn|idle` on every `memory extraction:` line. A failed phase logs a WARNING with the exception class name only. Batches already committed still count in `expired_rows` if a later one fails.

### Failure behaviour

| Where | Failure | Result |
|---|---|---|
| Extraction | Transient (timeout, 5xx, network, store down) | Rows stay; the next trigger (a turn or the [sweep](#buffer-sweep)) retries the same batch |
| Extraction | `invalid_output` (not `{"facts": [...]}`) or `provider_rejected` (400/413/422) | The batch is dropped, no new context rows; existing context rows stay |
| Extraction | Memory, link, write access or silo gone (`memory_gone`, `no_write_access`, `access_revoked`) | The group's rows are dropped |
| Extraction | Retired or missing service (`embedding_retired`, `extraction_llm_retired`, `disabled`) | Nothing is processed; rows stay |
| Consolidation | Invalid output or 400/413/422 | Every candidate is `add` (`consolidation_invalid`); rows are retired |
| Consolidation | Transient LLM failure | The extraction fails; rows stay |
| Consolidation | Neighbour search fails | Consolidation skipped, every candidate is `add` (`consolidation_skipped`) |
| Fact cap | `merge_oldest` / `llm_forget` fails (LLM, invalid output, retired service, unreadable snapshot, merged embeddings, changed originals) | That write uses `oldest` (`cap_fallback`); the extraction does not fail |
| Touch | Setting `last_seen_at` fails | WARNING with the class name; the write still succeeds |
| Fact cap | `oldest` fails, or the cap lock times out (2 s) | The write fails; rows stay for the next trigger |

## Known limits

- Sweep granularity is hourly: a 1 h idle flush can take about 2 h.
- A pair that always fails transiently is retried on every sweep (up to 2 LLM calls per pair and sweep; rows are capped at 200 and the batch is `max(N, 20)`). Setting `memory_idle_flush_hours` to 0 stops it, for every memory.
- The timers are global: they cannot differ per memory or per agent.
- A pair with a retired service is re-checked on every sweep (cheap, no LLM call).
- Every sweep phase, and every retention batch, runs the buffer aggregate (no index, bounded table). Fine in steady state; a large first-deploy backlog of expired context takes many batches.
- The first deploy flushes the backlog of every idle conversation with pending turns (an LLM cost, once).
- The sweep holds its lock connection for the whole sweep, including the LLM-bound flush.
- With `AICT_MEMORY_MAX_CONCURRENT_EXTRACTIONS=1` the sweep and the turn trigger compete for the single slot.
- A turn that arrives between the sweep query and the extraction can make a pair be extracted once below N (accepted).
- On shutdown, queued extractions are dropped and running ones keep their thread until their LLM call returns.
- `memory_pending_turn` has no index on `memory_id` alone (the index is `conversation_id, memory_id, id`), so deleting a memory scans the table.
- The PGVector neighbour search still reads every row of the collection. The `collection_id` index (migration `pgvidx001`) keeps it to that silo's rows, but there is no HNSW: the embedding column has no fixed dimension. On a timeout, consolidation is skipped and everything is `add`.
- The Qdrant neighbour search runs one query per candidate.
- A consolidation LLM timeout is treated as transient: the rows stay and the same batch is retried on every trigger, billing up to 2 LLM calls each time.
- A context row that makes the provider reject the request (for example a content filter) causes every later batch of that key in that conversation to be dropped.
- A memory reset keeps the context rows.
- Write needs a conversation (`has_memory`) until the future spec `memory-stateless-write`. A `write` inherited by an agent without `has_memory` does nothing.
- The [fact cap](#fact-cap) is lazy: a silo over a lowered cap is trimmed only on its next inserting write, and one that never receives writes stays over it.
- With Qdrant, the cap reads the whole tenant (every fact of the silo) to order by age, on each capped inserting write.
- A failure after the vector insert can leave a capped silo over the cap (with `merge_oldest`, merged facts next to their originals) until the next write with new facts. A retry does not fix it: it finds the copies as duplicates and inserts nothing.
- A capped write makes concurrent writers and manual edits of the same silo wait up to 2 s.
- Qdrant race: a manual delete right after B's check of the originals can leave its content inside a merged fact. PGVector locks those originals.
- Fact quality depends on the size of the extraction LLM.

## Future work

- Fact cap: a separate AI service for the cap decisions, eviction by recall (LRU) and eager enforcement when the cap is lowered.
- Scalability: batched Qdrant queries, `memory_id` index on the buffer.
- Handling of consolidation timeouts.

## Consolidation

Before writing, the extraction compares each new fact with what the silo already knows, so the memory does not fill with duplicates or stale values.

**How it works** (per key group, after the embeddings):

1. The 5 nearest existing facts of each candidate are read from the key's silo, using the already computed vector, with no similarity threshold, deduplicated. PGVector: one statement per group ordered by distance, using the `collection_id` index (migration `pgvidx001`). Qdrant: one query per candidate. No lock is taken.
2. One LLM call per group, with the extraction LLM (same limits and billing, tracing off), decides for each candidate:

| Decision | Effect |
|---|---|
| `add` | Stored |
| `duplicate` | Not stored (an existing fact already says it, or only adds a passing detail). The existing facts it repeats are **touched**: their `last_seen_at` is set to now (see [Fact cap](#fact-cap)) |
| `replace` | Stored, and the listed existing facts are **physically deleted** (no history). Needs lasting new information |

3. The consolidation prompt is fixed, and the LLM can only delete ids it was shown. In PGVector, deletes run in sorted id order.

No call is made when there are no candidates, the silo does not exist yet or there are no neighbours: everything is added.

**Cost.** At most 2 LLM calls per group and extraction. No new embedding calls.

**Failures.** None of them affects the user's turn.

- Invalid output or a 400/413/422 rejection: all candidates are added (`consolidation_invalid`) and the rows are retired.
- Timeout, 5xx or network error: the rows stay for the next trigger.
- Neighbour search fails (e.g. PGVector statement timeout on a large shared table, a Qdrant error): consolidation is skipped for that group, all candidates are added, a WARNING with the exception class name only is logged and the `written` line counts `consolidation_skipped`. A store that is really down still fails the write and the rows stay.

**Order.** Insert first, then delete. If the delete fails a duplicate remains, but nothing is lost. A fact with the same normalised text as a neighbour has the same id and is never deleted.

**Accepted races.** Neighbours are read without a lock, so two concurrent extractions on the same silo can leave a duplicate or a contradiction. A manual edit of the same fact in the UI during those seconds can be deleted, with its new text.

**Observability.** The `reason=written` log line carries counts, never texts:

| Field | Meaning |
|---|---|
| `facts` | Facts inserted |
| `facts_dropped` | Facts dropped by caps and filter |
| `duplicates` | Candidates not stored as duplicates |
| `replaced` | Existing facts really deleted |
| `consolidations` | Consolidation LLM calls made |
| `consolidation_invalid` | Groups where the output was invalid or rejected |
| `consolidation_skipped` | Groups where the neighbour search failed |
| `evicted` | Facts deleted by the [fact cap](#fact-cap), including B's originals and C's forgotten facts |
| `merged` | Merged facts inserted by `merge_oldest` |
| `touched` | Existing facts whose `last_seen_at` was set by a `duplicate` |
| `cap_calls` | Fact cap LLM calls made |
| `cap_fallback` | Groups where `merge_oldest` / `llm_forget` fell back to `oldest` |

`facts` counts only extracted facts, not merged ones.

## Fact cap

An optional per-memory limit on stored facts, so a memory does not grow without bound.

| Setting | Values |
|---|---|
| `Memory.max_facts` | 10-1000; `NULL` = no cap (default) |
| `Memory.cap_strategy` | `oldest` (default), `merge_oldest` or `llm_forget`; kept even while the cap is off |

Both are set on the memory (internal API only; no per-link override, and not in the public API, MCP, A2A or App Chat). They follow the same rules as the other memory fields, and EDITOR+ can change them (VIEWER+ can read them). On update, omitting `max_facts` keeps it, `max_facts: null` turns the cap off and `cap_strategy: null` is ignored; out-of-range values answer 422. Existing memories (migration `agmem008`) have no cap and `oldest`.

**Per key.** The cap counts per silo: `user` = per user, `open` = all facts together, `external_id` = per `external_id`.

**When it applies.** Only to an extraction write (turn or [sweep](#buffer-sweep)) that inserts at least one fact. Manual edit and delete do not apply it. Lowering the cap deletes nothing on save: each silo is trimmed at its next inserting write, and a silo with no writes stays over the cap. Removing the cap recovers nothing that was deleted.

**Age and touch.** The age of a fact is `metadata.last_seen_at` if present, else `created_at`; with neither it is the oldest; ties break by id. When [consolidation](#consolidation) decides `duplicate`, it names the existing facts it repeats and the write sets their `last_seen_at` to now (the **touch**). The touch is always on, with or without a cap, never creates a fact, and a failure is a WARNING. A group with only duplicates touches without applying the cap and without the "Memory updated" badge. `created_at` stays the date of the text's last extraction.

**Strategies.**

| Strategy | Behavior |
|---|---|
| `oldest` (A) | Deletes the oldest facts with no LLM, never one inserted by the same write. If the inserts alone exceed the cap, the first extracted win. The silo ends at exactly `min(count, cap)` |
| `merge_oldest` (B) | Trims to 90 % (`floor(0.9 x cap)`). One call to the extraction LLM rewrites a window of the oldest facts into between 1 and `window - k` facts, sanitised like extracted ones. Merged facts take the newest age of the facts they merge and the writing agent (so they show in the facts tab like any other). The originals are deleted |
| `llm_forget` (C) | Same window; one call picks exactly k ids to forget, only among those shown. It never writes new text |

**Window.** The `min(50, max(10, 2r))` oldest facts, where r is how many must go to reach the 90 % target. Facts inserted, deleted or touched by that write are never in it. B and C run only when the projected count exceeds the cap, at most one extra call per group (up to 3 with extraction and consolidation); the 90 % margin means it does not happen on every extraction. B adds one `embed_documents` call for the merged facts.

**Safety rules.** B's plan is applied only if, under the locks, every window original still exists with the same text; otherwise the write uses A. B's reply is also rejected (use A) if the safety filter drops any merged fact. Any B/C failure (LLM, invalid output, retired service, unreadable snapshot, merged embeddings, changed originals) makes that write use A (`cap_fallback`) without failing the extraction. A always runs last as a safety net.

**Locks.** Every inserting write takes a per-silo, transaction-scoped cap lock (`MEMORY_CAP_LOCK_NS`) after the shared silo lock and before writing: exclusive with a cap, shared without one. Manual fact edit and delete take it shared too (PGVector delete and edit, Qdrant edit). So a capped write makes concurrent uncapped writers and manual edits of the same silo wait, bounded at 2 s: on a timeout a writer fails with its rows kept for the next trigger and a manual edit answers 503 + `Retry-After`. Concurrent capped writes of a silo are serialised.

**Accepted risks.** The vector insert is committed by the store (Qdrant, or LangChain's own session on PGVector), not by our transaction: a failure after the insert can leave the silo over the cap until the next write with new facts (see [Known limits](#known-limits)). A manual delete in Qdrant just after B's originals check can leave its content inside a merged fact.

**Cost.** `oldest` adds no calls. B and C add at most one call per group, and B one embedding call.

**Observability.** The `reason=written` line adds `evicted`, `merged`, `touched`, `cap_calls` and `cap_fallback` (see the [Consolidation](#consolidation) table).

## Effective description

The description the model reads on `recall_<name>` is the **effective description**: the agent link's description if it is not blank after trimming, otherwise the memory's own `description`, capped at 1000 characters. The link description is optional; leaving it empty (stored as `''`) uses the memory's.

The agent form fills the field with the memory's current description as real, editable text. Saving the unchanged text stores `''` — it keeps inheriting, so a later change of the memory's description reaches the agent too — and clearing the field does the same; typing anything else stores the override.

The description is required only on links with effective read, since only they get a recall tool. A write-only link needs none.

Writes answer **422** so a recall tool never ends up with no description:

- Saving an agent with a link with effective read whose description is blank when the memory has none.
- Clearing a memory's description while some link with effective read relies on it (has no override of its own).
- Changing a memory's `default_access` (same request or alone) so that a link without its own description gets effective read while the memory's description is blank.

If both are blank anyway (two concurrent requests), the tool gets a generic description.

## Viewing and editing memories

The memory page lists the stored facts and lets you edit or delete single ones. It does not create facts; new ones come only from extraction.

**Editing.** `PUT /internal/apps/{id}/memories/{memory_id}/facts/{fact_id}` with `{"text": "..."}` (1-500 chars after trimming) replaces a fact's text. Same visibility/permissions as deleting (own `user` silo: any role; `open` silo: ADMINISTRATOR+, else 403). The id and metadata (agent, `created_at`) are kept; the text is re-embedded with the silo's embedding service, which must be active (retired → 409 `SERVICE_RETIRED`). Edited text goes through the same read-path neutralisation as extracted facts, so it can never act as instructions; it is not re-filtered, though, so the safety regex of the extractor does not apply to manual edits. A re-extraction that produces the same normalised text still upserts over the edit (deterministic ids).

**Page.** Full-screen at `/apps/:appId/memories/new` and `/apps/:appId/memories/:memoryId` (the list stays at `/apps/:appId/memories`), with a **Settings** tab (the form) and a **Memories** tab (facts; disabled until the memory is saved). VIEWER can open it read-only. The unsaved-changes confirmation appears only on Cancel/Back, not on other navigation.

**Visibility.** A caller sees only the silo of their own internal key:

| Scope | Facts shown | Delete / edit |
|---|---|---|
| `user` | The caller's own silo, for every role (an OWNER does not see other users' facts) | Own facts, any role (VIEWER+) |
| `open` | The common silo, for any member (VIEWER+) | ADMINISTRATOR+ (else 403) |
| `external_id` silos | Never shown | Not reachable |

Listing never creates a silo (no silo yet = empty list). It needs no embedding client and keeps working with the kill switch off and with a retired embedding service.

**Behavior.**

- Pagination is keyset by fact id: stable under concurrent writes and deletes, but **not chronological**. Pages append without reordering.
- `created_at` is the date of the fact's last extraction; `agent_name` is the agent that extracted it (empty if deleted).
- A fact id outside the visible silo answers 404, as does deleting twice or editing twice (the UI treats 404 as "already gone").
- A deleted fact can be extracted again from later turns, including turns still buffered in the same conversation.
- A vector store failure or a lock timeout answers **503 + `Retry-After: 5`**; retry. Logs carry ids and counts, never fact text.

Endpoints: [Internal API](../api/internal-api.md#memories).

### "Memory updated" badge (playground)

When a playground turn schedules an extraction, its SSE `done` event carries `memory_update: {pending: true, updated_at}` (the conversation's `memory_updated_at` before scheduling). The playground then reads `GET /internal/conversations/{id}` right away and every 3 s for up to 2 minutes; once `memory_updated_at` is newer it shows a small "Memory updated" badge under that answer, linking to the facts tab of the agent's memory (`/apps/{app}/memories/{id}?tab=facts`) or, with several memories, to the memories list. Only an extraction that inserts facts moves the stamp (a replace always inserts); one that stores nothing or only finds duplicates does not. The stamp is written in its own short transaction after the facts (fail-soft: a missed stamp only hides the badge). Limits: the badge is not kept when the history is reloaded, and an extraction slower than 2 minutes shows nothing. The marker is emitted by the shared streaming service, so the public `/call/stream` `done` event carries it too (the public API has no endpoint to poll the stamp); see [Privacy and accepted risks](#privacy-and-accepted-risks).

## Exclusion, agent flag and kill switch

| Control | Effect |
|---|---|
| Playground toggle / `exclude_from_memory` form field on `/chat`, `/chat/stream`, `/call`, `/call/stream` | Conversation excluded from writes (`true`), re-included (`false`), unchanged (omitted). Reading continues. Only later turns count after re-including. The state is `memory_excluded` on the conversation |
| `Agent.memory_enabled` | Off: no tools, no writes; associations kept |
| `AICT_AGENT_MEMORY_ENABLED=false` | Global kill switch, read on every call: no tools, no buffering, no extraction, no silos. CRUD keeps working |

## Reset and delete

Both require ADMINISTRATOR, remove the memories of **every** user and key, and run under one purge deadline per request (20 s).

- `POST .../memories/{id}/reset` erases all silos; the memory and its agent links stay. It does **not** touch the turn buffer (neither pending nor context rows): context rows are never extracted, so after a reset the next extraction may receive them in `<context>` without any earlier fact coming back. Their text already exists in the checkpointer.
- `DELETE .../memories/{id}` detaches the agent links first, then purges and deletes.
- If the deadline is hit the request answers **503 + `Retry-After: 5`**. Retry until it succeeds. A failed delete leaves the memory in a "partially deleted, retry" state (agent links already detached) which the UI says explicitly.
- Many keys make a purge slow. A planning spike measured about 124 s for 5000 PGVector collections (test hardware, varies), so App or user deletes with many keys may need several retries.

Every path that can answer **503 + `Retry-After: 5`** (retry the same request):

| Request | When |
|---|---|
| Memory `DELETE` / `reset` | Purge incomplete |
| App delete, leaving an App, member removal, user deletion (admin) | Memory purge incomplete; nothing else is deleted |
| Agent create/update that attaches or detaches memories, or a link that loses write | Lock timeout during the buffer cleanup ("Memory cleanup is busy") |
| Memory update that changes `default_access` from a value with write to one without | Lock timeout during the purge of the inheriting links' rows; nothing changes |
| Conversation delete | Lock timeout ("Conversation is busy") |

## Approvals

A turn paused for human approval stores its buffer rows with no answer; on resume they are completed with the final answer and keep the original message and silo key. The resumed leg has **no memory tools** (approval routers do not carry the identity), and a paused tool call to a `recall_*` tool resumes as an invalid tool.

## Service lifecycle

- Memory services must be the App's own or system services; a retired service cannot be selected.
- A memory with a retired embedding service is inactive (no read, no write). A retired extraction LLM skips extraction without fallback.
- An embedding service used by a memory cannot be deleted (409); deleting an AI service clears the memory's `ai_service_id`. "Used by" lists memories with their role (embedding / extraction).

## Cascades

| Event | Result |
|---|---|
| Delete agent | Associations removed, silos kept |
| Delete conversation | Its buffer rows removed (context rows included) |
| Exclude a conversation / unlink an agent | Its buffer rows removed, context rows included |
| A link loses write (agent save, or `default_access` change for the inheriting links) | Its buffer rows removed, context rows included; gaining write recovers nothing |
| Delete App | All its memories and silos purged first (503 retry if incomplete) |
| Delete user | Their `user` silos in all Apps purged, their buffered turns removed; contributions to `open` and `external_id` silos are kept |
| Member removed / leaves an App | Their `user` silos in that App purged |
| Ownership transfer | The previous owner's `user` silos stay in the App |

Agent export/import does not include memories.

## Privacy and accepted risks

- The public `external_id` is stored only as a plain `sha256`; the buffer holds the user text and answer until extraction. Logs and metrics carry ids and counts, never texts, facts or hashes.
- **Public API keys.** Scope does not apply: the `external_id` is the key. Any API key of the App can read any `external_id` it knows, and guessable ids are brute-forceable from a database dump. Use opaque, non-guessable ids. A call without `external_id` on an `open` memory mixes data into the common silo.
- **Poisoning and injection.** An `open` memory is shared across users, so one user can plant text another user's agent recalls. Combined with side-effecting tools this is a cross-user prompt-injection path: add [human approval](human-approval.md) rules to sensitive tools. The write filter reduces but does not remove the risk.
- **Replacement in `open` memories.** [Consolidation](#consolidation) can delete existing facts, so a user can cause the replacement (deletion) of facts shared with everyone, not only add new ones.
- **Mitigation: give `read` to exposed agents.** Poisoning and replacement need write. Agents exposed to third parties (public API, customer chatbots) should link `open` memories with `read`, and only trusted agents (internal assistants) with `write` / `read_write`, see [Access per link](#access-per-link).
- **Inference through the public stream.** On `/call/stream` the `done.memory_update` marker carries `updated_at`, which moves only when an extraction inserts facts, not when [consolidation](#consolidation) finds a duplicate. A caller of a write-only agent that shares an `open` memory can compare the `updated_at` of consecutive markers to infer, noisily and one bit per extraction, whether a fact was already stored. Accepted; do not link sensitive `open` memories to agents exposed to untrusted callers.
- **Context rows.** After an extraction, the newest `context_turns` turns per key (default 2, at most 10) stay in the buffer until newer processed turns replace them, the conversation is deleted or excluded, the agent is unlinked, or `memory_context_retention_days` pass without activity. They are only context, never extracted, and their text already exists in the checkpointer: no new exposure. A higher `context_turns` keeps more of that text in the buffer, still bounded by retention.
- **LangSmith.** Extraction calls are not traced; agent traces of an App's LangSmith project do include recalled memory content.
- **A client can change `external_id` between turns of one conversation**: the history of the earlier id is visible to the extractor writing for the new one.
- **Quota.** Extraction with a system LLM is not quota-checked beforehand; it is counted afterwards.
- **Qdrant: one collection per memory.** Keys are isolated by a payload filter, not by separate collections (see [Vector layout](#vector-layout)). Each memory still adds one collection, so thousands of memories still weigh on Qdrant. Collections from the earlier per-silo layout (`silo_{id}` of memory silos) are not migrated.
- **Residual race.** A member removed between the access check and the write may get one last write; revoked API keys' buffered turns are still written.
- **Rename.** Renaming a memory breaks API clients that send the old name (422).

## API summary

| Area | Reference |
|---|---|
| Memories CRUD (incl. `default_access`, `context_turns`, `max_facts`, `cap_strategy`), reset, default prompt, facts list/edit/delete | [Internal API](../api/internal-api.md#memories) |
| Agent links (`memories[].access`, `available_memories[].default_access`) | [Internal API](../api/internal-api.md#agents) |
| Buffer timers (`memory_idle_flush_hours`, `memory_context_retention_days`) | System settings page, [Environment Variables](../reference/environment-variables.md#shared-agent-memory) |
| `memories`, `exclude_from_memory` | [Public API](../api/public-api.md#shared-memory-parameters) |
| Variables | [Environment Variables](../reference/environment-variables.md#shared-agent-memory) |

## See Also

- [Agent System](../ai/agent-system.md) - conversation memory and `recall_*` tools
- [RAG & Vector Stores](../ai/rag-vector-stores.md) - silos and collections
- [User Deletion and App Transfer](user-deletion-and-app-transfer.md)
