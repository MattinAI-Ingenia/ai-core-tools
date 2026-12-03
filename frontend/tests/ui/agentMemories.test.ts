import { describe, expect, it } from 'vitest';

import {
  buildMemoryLinksPayload,
  canRead,
  canWrite,
  effectiveAccess,
  hasBlankMemoryDescription,
  memoriesPath,
  shouldShowMemoryToggle,
  toggleMemoryLink,
} from '../../src/components/forms/agentMemories';

const AVAILABLE = [
  { memory_id: 1, name: 'A', scope: 'open' as const, description: 'Own A' },
  { memory_id: 2, name: 'B', scope: 'user' as const },
];

describe('agent memory helpers', () => {
  it('builds the save payload with trimmed descriptions and only the API fields', () => {
    expect(buildMemoryLinksPayload([{ memory_id: 1, description: '  Facts  ' }])).toEqual([
      { memory_id: 1, description: 'Facts' },
    ]);
    expect(buildMemoryLinksPayload([
      { memory_id: 1, description: 'x', recall_k: 9, write_every_n_turns: 2 },
      { memory_id: 2, description: 'y', recall_k: null, write_every_n_turns: undefined },
    ])).toEqual([
      { memory_id: 1, description: 'x', recall_k: 9, write_every_n_turns: 2 },
      { memory_id: 2, description: 'y' },
    ]);
    expect(buildMemoryLinksPayload([])).toEqual([]);
  });

  it('marks a description equal to the memory\'s own as the inherit marker', () => {
    const available = [{ memory_id: 1, name: 'A', scope: 'open' as const, description: '  Own A  ' }];
    expect(buildMemoryLinksPayload([{ memory_id: 1, description: 'Own A' }], available)).toEqual([
      { memory_id: 1, description: '' },
    ]);
    expect(buildMemoryLinksPayload([{ memory_id: 1, description: '  own a  ' }], available)).toEqual([
      { memory_id: 1, description: 'own a' },
    ]);
    expect(buildMemoryLinksPayload([{ memory_id: 1, description: 'Different' }], available)).toEqual([
      { memory_id: 1, description: 'Different' },
    ]);
    // memories without a description: nothing to normalise
    expect(buildMemoryLinksPayload([{ memory_id: 2, description: ' ' }], [
      { memory_id: 2, name: 'B', scope: 'user' as const, description: null },
    ])).toEqual([{ memory_id: 2, description: '' }]);
  });

  it('flags a blank description of a listed memory, ignoring links to unlisted ones', () => {
    expect(hasBlankMemoryDescription([{ memory_id: 2, description: '   ' }], AVAILABLE)).toBe(true);
    expect(hasBlankMemoryDescription([{ memory_id: 1, description: '   ' }], AVAILABLE)).toBe(false);
    expect(hasBlankMemoryDescription([{ memory_id: 3, description: '' }], [...AVAILABLE, { memory_id: 3, name: 'C', scope: 'open' as const, description: '  ' }])).toBe(true);
    expect(hasBlankMemoryDescription([{ memory_id: 3, description: 'x' }], [...AVAILABLE, { memory_id: 3, name: 'C', scope: 'open' as const, description: '  ' }])).toBe(false);
    expect(hasBlankMemoryDescription([{ memory_id: 1, description: 'ok' }], AVAILABLE)).toBe(false);
    expect(hasBlankMemoryDescription([{ memory_id: 9, description: '' }], AVAILABLE)).toBe(false);
  });

  it('keeps the overrides of an unchecked memory and restores them on re-check', () => {
    const link = { memory_id: 1, description: 'Mine', recall_k: 9, write_every_n_turns: 2 };
    const off = toggleMemoryLink([link], {}, 1);
    expect(off).toEqual({ links: [], drafts: { 1: link } });
    expect(toggleMemoryLink(off.links, off.drafts, 1)).toEqual({ links: [link], drafts: {} });
    // a fresh check prefills the description with the memory's own
    expect(toggleMemoryLink([], {}, 2).links).toEqual([{ memory_id: 2, description: '' }]);
    expect(toggleMemoryLink([], {}, 1, AVAILABLE).links).toEqual([{ memory_id: 1, description: 'Own A' }]);
  });

  it('shows the toggle only with conversation memory, memories enabled and at least one link', () => {
    const base = { has_memory: true, memory_enabled: true, memories: [{ memory_id: 1 }] };
    expect(shouldShowMemoryToggle(base)).toBe(true);
    expect(shouldShowMemoryToggle({ ...base, has_memory: false })).toBe(false);
    expect(shouldShowMemoryToggle({ ...base, memory_enabled: false })).toBe(false);
    expect(shouldShowMemoryToggle({ ...base, memories: [] })).toBe(false);
  });

  it('links straight to the facts tab of the only memory, else to the memories list', () => {
    expect(memoriesPath(7, [{ memory_id: 3 }])).toBe('/apps/7/memories/3?tab=facts');
    expect(memoriesPath(7, [{ memory_id: 3 }, { memory_id: 4 }])).toBe('/apps/7/memories');
    expect(memoriesPath(7, undefined)).toBe('/apps/7/memories');
  });
});

describe('memory access rule', () => {
  it.each([
    ['read', undefined, 'read'],
    [null, 'write', 'write'],
    [undefined, 'read', 'read'],
    [null, undefined, 'read_write'],
  ] as const)('effectiveAccess(%s, %s) = %s', (own, def, want) => {
    expect(effectiveAccess(own, def)).toBe(want);
  });

  it.each([
    ['read', true, false],
    ['write', false, true],
    ['read_write', true, true],
  ] as const)('%s: canRead=%s canWrite=%s', (a, r, w) => {
    expect(canRead(a)).toBe(r);
    expect(canWrite(a)).toBe(w);
  });
});
