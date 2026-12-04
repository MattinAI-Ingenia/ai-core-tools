import { describe, expect, it } from 'vitest';

import {
  buildMemoryLinksPayload,
  canRead,
  canWrite,
  effectiveAccess,
  hasBlankMemoryDescription,
  hasBlockedMemoryAccess,
  memoriesPath,
  shouldShowMemoryToggle,
  toggleMemoryLink,
  writableMemories,
} from '../../src/components/forms/agentMemories';

const AVAILABLE = [
  { memory_id: 1, name: 'A', scope: 'open' as const, description: 'Own A' },
  { memory_id: 2, name: 'B', scope: 'user' as const },
];

describe('agent memory helpers', () => {
  it('sends the idle flush / retention overrides only when set, and keeps them on a read link', () => {
    expect(buildMemoryLinksPayload([
      { memory_id: 1, description: 'x', idle_flush_hours: null, context_retention_days: undefined },
      { memory_id: 2, description: 'y', idle_flush_hours: 0, context_retention_days: 14, access: 'read' },
    ])).toEqual([
      { memory_id: 1, description: 'x' },
      { memory_id: 2, description: 'y', idle_flush_hours: 0, context_retention_days: 14, access: 'read' },
    ]);
  });

  it('raises a retention below 3 days to 3 (a value submitted with Enter skips the blur clamp)', () => {
    expect(buildMemoryLinksPayload([{ memory_id: 1, description: 'x', context_retention_days: 2 }])).toEqual([
      { memory_id: 1, description: 'x', context_retention_days: 3 },
    ]);
  });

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

describe('agent memory link access', () => {
  it('sends access only when it is set', () => {
    expect(buildMemoryLinksPayload([
      { memory_id: 1, description: 'x', access: 'write' },
      { memory_id: 2, description: 'y', access: null },
    ])).toEqual([
      { memory_id: 1, description: 'x', access: 'write' },
      { memory_id: 2, description: 'y' },
    ]);
  });

  it('ignores blank descriptions of links that cannot read', () => {
    const available = [
      { memory_id: 1, name: 'A', scope: 'open' as const },
      { memory_id: 2, name: 'B', scope: 'open' as const, default_access: 'read_write' as const },
    ];
    expect(hasBlankMemoryDescription([{ memory_id: 1, description: '', access: 'write' }], available)).toBe(false);
    expect(hasBlankMemoryDescription([{ memory_id: 1, description: '', access: 'read' }], available)).toBe(true);
    expect(hasBlankMemoryDescription([{ memory_id: 2, description: '' }], available)).toBe(true);
    expect(hasBlankMemoryDescription([{ memory_id: 1, description: '' }], [{ ...available[0], default_access: 'write' }])).toBe(false);
  });

  it('blocks an explicit write access without conversation memory', () => {
    const link = (access?: 'read' | 'write' | 'read_write') => [{ memory_id: 1, description: '', access }];
    const listed = [{ memory_id: 1, name: 'A', scope: 'open' as const }];
    expect(hasBlockedMemoryAccess(link('write'), false, listed)).toBe(true);
    expect(hasBlockedMemoryAccess(link('read_write'), false, listed)).toBe(true);
    expect(hasBlockedMemoryAccess(link('read'), false, listed)).toBe(false);
    expect(hasBlockedMemoryAccess(link(undefined), false, listed)).toBe(false);
    expect(hasBlockedMemoryAccess(link('write'), true, listed)).toBe(false);
    expect(hasBlockedMemoryAccess(link('write'), false, [])).toBe(false); // unlisted memory: no field to show it
  });

  it('shows the memory toggle only when some link can write (AC-30)', () => {
    const base = { has_memory: true, memory_enabled: true };
    const available = [
      { memory_id: 1, default_access: 'read' as const },
      { memory_id: 2, default_access: 'read_write' as const },
    ];
    expect(shouldShowMemoryToggle({ ...base, memories: [{ memory_id: 1 }, { memory_id: 2, access: 'read' }], available_memories: available })).toBe(false);
    const agent = { ...base, memories: [{ memory_id: 1 }, { memory_id: 2, access: 'write' as const }], available_memories: available };
    expect(shouldShowMemoryToggle(agent)).toBe(true);
    expect(writableMemories(agent)).toEqual([{ memory_id: 2, access: 'write' }]);
    expect(memoriesPath(7, writableMemories(agent))).toBe('/apps/7/memories/2?tab=facts');
    const both = { ...base, memories: [{ memory_id: 1, access: 'write' as const }, { memory_id: 2 }], available_memories: available };
    expect(memoriesPath(7, writableMemories(both))).toBe('/apps/7/memories');
  });
});
