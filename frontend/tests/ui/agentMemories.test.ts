import { describe, expect, it } from 'vitest';

import {
  buildMemoryLinksPayload,
  hasBlankMemoryDescription,
  shouldShowMemoryToggle,
} from '../../src/components/forms/agentMemories';

const AVAILABLE = [
  { memory_id: 1, name: 'A', scope: 'open' as const },
  { memory_id: 2, name: 'B', scope: 'user' as const },
];

describe('agent memory helpers', () => {
  it('builds the save payload with trimmed descriptions and only the API fields', () => {
    expect(buildMemoryLinksPayload([{ memory_id: 1, description: '  Facts  ' }])).toEqual([
      { memory_id: 1, description: 'Facts' },
    ]);
    expect(buildMemoryLinksPayload([])).toEqual([]);
  });

  it('flags a blank description of a listed memory, ignoring links to unlisted ones', () => {
    expect(hasBlankMemoryDescription([{ memory_id: 1, description: '   ' }], AVAILABLE)).toBe(true);
    expect(hasBlankMemoryDescription([{ memory_id: 1, description: 'ok' }], AVAILABLE)).toBe(false);
    expect(hasBlankMemoryDescription([{ memory_id: 9, description: '' }], AVAILABLE)).toBe(false);
  });

  it('shows the toggle only with conversation memory, memories enabled and at least one link', () => {
    const base = { has_memory: true, memory_enabled: true, memories: [{ memory_id: 1 }] };
    expect(shouldShowMemoryToggle(base)).toBe(true);
    expect(shouldShowMemoryToggle({ ...base, has_memory: false })).toBe(false);
    expect(shouldShowMemoryToggle({ ...base, memory_enabled: false })).toBe(false);
    expect(shouldShowMemoryToggle({ ...base, memories: [] })).toBe(false);
  });
});
