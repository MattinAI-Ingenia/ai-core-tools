import type { AgentMemoryLink, AgentMemoryOption } from './AgentMemoriesCard';

/** Save payload of the agent's memory links: descriptions trimmed. */
export function buildMemoryLinksPayload(links: readonly AgentMemoryLink[]): AgentMemoryLink[] {
  return links.map((l) => ({ memory_id: l.memory_id, description: l.description.trim() }));
}

/** Check/uncheck a memory: unchecking stashes the link's override in `drafts`, re-checking restores it. */
export function toggleMemoryLink(
  links: readonly AgentMemoryLink[],
  drafts: Readonly<Record<number, string>>,
  memoryId: number,
): { links: AgentMemoryLink[]; drafts: Record<number, string> } {
  const existing = links.find((l) => l.memory_id === memoryId);
  if (existing) {
    return {
      links: links.filter((l) => l.memory_id !== memoryId),
      drafts: { ...drafts, [memoryId]: existing.description },
    };
  }
  const { [memoryId]: draft, ...rest } = drafts;
  return { links: [...links, { memory_id: memoryId, description: draft ?? '' }], drafts: rest };
}

/** A link of a listed memory is blank AND so is the memory's own description (nothing to show the model; unlisted memories are ignored). */
export function hasBlankMemoryDescription(
  links: readonly AgentMemoryLink[],
  available: readonly AgentMemoryOption[],
): boolean {
  const own = new Map(available.map((m) => [m.memory_id, m.description?.trim() ?? '']));
  return links.some((l) => own.has(l.memory_id) && !l.description.trim() && !own.get(l.memory_id));
}

/** The playground "exclude from memory" toggle only makes sense when the agent can recall memories. */
export function shouldShowMemoryToggle(agent: {
  has_memory?: boolean;
  memory_enabled?: boolean;
  memories?: readonly unknown[];
}): boolean {
  return !!agent.has_memory && !!agent.memory_enabled && (agent.memories?.length ?? 0) > 0;
}
