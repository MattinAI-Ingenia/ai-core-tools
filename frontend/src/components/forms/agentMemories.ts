import type { AgentMemoryLink, AgentMemoryOption } from './AgentMemoriesCard';

/** Save payload of the agent's memory links: descriptions trimmed. */
export function buildMemoryLinksPayload(links: readonly AgentMemoryLink[]): AgentMemoryLink[] {
  return links.map((l) => ({ memory_id: l.memory_id, description: l.description.trim() }));
}

/** A link whose memory is selectable in the card has a blank description (links to unlisted memories are ignored). */
export function hasBlankMemoryDescription(
  links: readonly AgentMemoryLink[],
  available: readonly AgentMemoryOption[],
): boolean {
  const ids = new Set(available.map((m) => m.memory_id));
  return links.some((l) => ids.has(l.memory_id) && !l.description.trim());
}

/** The playground "exclude from memory" toggle only makes sense when the agent can recall memories. */
export function shouldShowMemoryToggle(agent: {
  has_memory?: boolean;
  memory_enabled?: boolean;
  memories?: readonly unknown[];
}): boolean {
  return !!agent.has_memory && !!agent.memory_enabled && (agent.memories?.length ?? 0) > 0;
}
