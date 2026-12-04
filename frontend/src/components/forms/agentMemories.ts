import type { MemoryAccess } from '../../core/types';
import type { AgentMemoryLink, AgentMemoryOption } from './AgentMemoriesCard';

export const MEMORY_ACCESS: readonly MemoryAccess[] = ['read', 'write', 'read_write'];
/** Lowest `context_retention_days` the backend accepts. */
export const RETENTION_MIN = 3;

/** Effective access of a link: its own, else the memory's default. Same rule as backend/tools/memory/settings.py. */
export function effectiveAccess(access: MemoryAccess | null | undefined, defaultAccess: MemoryAccess | undefined): MemoryAccess {
  return access ?? defaultAccess ?? 'read_write';
}
/** Read (R) = read / read_write, as in the backend. */
export const canRead = (access: MemoryAccess): boolean => access !== 'write';
/** Write (W) = write / read_write, as in the backend. */
export const canWrite = (access: MemoryAccess): boolean => access !== 'read';

/**
 * Save payload of the agent's memory links: the description is trimmed, and a text equal to the memory's own
 * description is stored as the inherit marker ('') — "did not change the default" behaves like no override.
 * Per-agent `recall_k` / `write_every_n_turns` / `idle_flush_hours` / `context_retention_days` overrides pass through (blank = inherit).
 */
export function buildMemoryLinksPayload(
  links: readonly AgentMemoryLink[],
  available: readonly AgentMemoryOption[] = [],
): AgentMemoryLink[] {
  const own = new Map(available.map((m) => [m.memory_id, m.description?.trim() ?? '']));
  return links.map((l) => {
    const description = l.description.trim();
    const link: AgentMemoryLink = {
      memory_id: l.memory_id,
      description: description && description === own.get(l.memory_id) ? '' : description,
    };
    if (l.recall_k != null) link.recall_k = l.recall_k;
    if (l.write_every_n_turns != null) link.write_every_n_turns = l.write_every_n_turns;
    if (l.idle_flush_hours != null) link.idle_flush_hours = l.idle_flush_hours;
    // raised here too: a 1 or 2 submitted with Enter never reaches the field's blur clamp
    if (l.context_retention_days != null) link.context_retention_days = Math.max(RETENTION_MIN, l.context_retention_days);
    if (l.access != null) link.access = l.access;
    return link;
  });
}

/**
 * Check/uncheck a memory: unchecking stashes the link in `drafts`, re-checking restores it.
 * A freshly checked link is prefilled with the memory's own description (the user edits the real text;
 * `buildMemoryLinksPayload` treats the unchanged text as inherit at save time).
 */
export function toggleMemoryLink(
  links: readonly AgentMemoryLink[],
  drafts: Readonly<Record<number, AgentMemoryLink>>,
  memoryId: number,
  available: readonly AgentMemoryOption[] = [],
): { links: AgentMemoryLink[]; drafts: Record<number, AgentMemoryLink> } {
  const existing = links.find((l) => l.memory_id === memoryId);
  if (existing) {
    return {
      links: links.filter((l) => l.memory_id !== memoryId),
      drafts: { ...drafts, [memoryId]: existing },
    };
  }
  const { [memoryId]: draft, ...rest } = drafts;
  return {
    links: [...links, draft ?? { memory_id: memoryId, description: prefilledDescription(memoryId, available) }],
    drafts: rest,
  };
}

/** The memory's current description (the prefill a new link shows; '' when the memory has none). */
export function prefilledDescription(
  memoryId: number,
  available: readonly AgentMemoryOption[],
): string {
  return available.find((m) => m.memory_id === memoryId)?.description?.trim() ?? '';
}

/**
 * A link of a listed memory is blank AND so is the memory's own description (nothing to show the model; unlisted
 * memories are ignored). Only links that can read (effective access) have a recall tool, so only they need one.
 */
export function hasBlankMemoryDescription(
  links: readonly AgentMemoryLink[],
  available: readonly AgentMemoryOption[],
): boolean {
  const byId = new Map(available.map((m) => [m.memory_id, m]));
  return links.some((l) => {
    const memory = byId.get(l.memory_id);
    return !!memory
      && canRead(effectiveAccess(l.access, memory.default_access))
      && !l.description.trim()
      && !memory.description?.trim();
  });
}

/**
 * An explicit write access of a listed memory needs conversation memory (`has_memory`) in this UI; the backend
 * allows it without. Unlisted memories are ignored (the card does not render them, so no field could show the error).
 * TODO(memory-stateless-write): allow write without conversation
 */
export function hasBlockedMemoryAccess(
  links: readonly AgentMemoryLink[],
  hasMemory: boolean,
  available: readonly AgentMemoryOption[],
): boolean {
  const listed = new Set(available.map((m) => m.memory_id));
  return !hasMemory && links.some((l) => listed.has(l.memory_id) && l.access != null && canWrite(l.access));
}

/** The agent's links whose effective access can write (they feed the turn buffer and extraction). */
export function writableMemories(agent: {
  memories?: readonly { memory_id: number; access?: MemoryAccess | null }[];
  available_memories?: readonly { memory_id: number; default_access?: MemoryAccess }[];
}): { memory_id: number }[] {
  const defaults = new Map((agent.available_memories ?? []).map((m) => [m.memory_id, m.default_access]));
  return (agent.memories ?? []).filter((l) => canWrite(effectiveAccess(l.access, defaults.get(l.memory_id))));
}

/** Where the playground's "memory updated" badge leads: the facts tab of the only writable memory, else the list. */
export function memoriesPath(appId: number, memories: readonly { memory_id: number }[] | undefined): string {
  return memories?.length === 1 ? `/apps/${appId}/memories/${memories[0].memory_id}?tab=facts` : `/apps/${appId}/memories`;
}

/** The playground "enable memory" toggle only makes sense when the agent can write memories. */
export function shouldShowMemoryToggle(agent: {
  has_memory?: boolean;
  memory_enabled?: boolean;
  memories?: readonly { memory_id: number; access?: MemoryAccess | null }[];
  available_memories?: readonly { memory_id: number; default_access?: MemoryAccess }[];
}): boolean {
  return !!agent.has_memory && !!agent.memory_enabled && writableMemories(agent).length > 0;
}
