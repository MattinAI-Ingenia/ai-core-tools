import { useState } from 'react';
import { screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import AgentMemoriesCard, { type AgentMemoryLink } from '../../src/components/forms/AgentMemoriesCard';
import { buildMemoryLinksPayload, toggleMemoryLink } from '../../src/components/forms/agentMemories';
import { renderWithProviders, tr } from './testUtils';

const MEMORIES = [
  { memory_id: 1, name: 'Team notes', scope: 'open' as const, description: 'Own team notes', idle_flush_hours: 2, context_retention_days: 30 },
  { memory_id: 2, name: 'Preferences', scope: 'user' as const },
];

const changes: AgentMemoryLink[][] = [];
const enabledChanges: boolean[] = [];

function Harness({ hasMemory = true, showErrors = false, initial = [] }: Readonly<{ hasMemory?: boolean; showErrors?: boolean; initial?: AgentMemoryLink[] }>) {
  const [links, setLinks] = useState<AgentMemoryLink[]>(initial);
  const [enabled, setEnabled] = useState(true);
  const [drafts, setDrafts] = useState<Record<number, AgentMemoryLink>>({});
  return (
    <AgentMemoriesCard
      memories={MEMORIES}
      links={links}
      memoryEnabled={enabled}
      hasMemory={hasMemory}
      showErrors={showErrors}
      showAccessErrors={false}
      onChange={(next) => { changes.push(next); setLinks(next); }}
      onToggle={(id) => {
        const next = toggleMemoryLink(links, drafts, id, MEMORIES);
        changes.push(next.links);
        setLinks(next.links);
        setDrafts(next.drafts);
      }}
      onEnabledChange={(next) => { enabledChanges.push(next); setEnabled(next); }}
      onManage={vi.fn()}
    />
  );
}

const labelMatcher = (name: string) => (accessible: string) => accessible.includes(tr('agentFormPage.memories.descriptionLabel', { name }));

describe('AgentMemoriesCard', () => {
  it('associates a memory with a prefilled description and disassociates it', async () => {
    changes.length = 0;
    const { user } = renderWithProviders(<Harness />);
    expect(screen.queryByRole('textbox')).not.toBeInTheDocument();

    await user.click(screen.getByRole('checkbox', { name: 'Team notes' }));
    // a new link is prefilled with the memory's own description: real, editable text
    expect(changes.at(-1)).toEqual([{ memory_id: 1, description: 'Own team notes' }]);
    const box = screen.getByRole('textbox', { name: labelMatcher('Team notes') });
    expect(box).toHaveValue('Own team notes');

    await user.clear(box);
    await user.type(box, 'Facts about the team');
    expect(changes.at(-1)).toEqual([{ memory_id: 1, description: 'Facts about the team' }]);

    await user.click(screen.getByRole('checkbox', { name: 'Team notes' }));
    expect(changes.at(-1)).toEqual([]);
    expect(screen.queryByRole('textbox')).not.toBeInTheDocument();
  });

  it('treats an unchanged default as inherit when building the payload', async () => {
    const { user } = renderWithProviders(<Harness />);
    await user.click(screen.getByRole('checkbox', { name: 'Team notes' }));
    const box = screen.getByRole('textbox', { name: labelMatcher('Team notes') });
    // the untouched prefill is the memory's own description...
    expect(changes.at(-1)).toEqual([{ memory_id: 1, description: 'Own team notes' }]);
    // ...and the save payload marks it as the inherit marker (nothing to override)
    expect(buildMemoryLinksPayload(changes.at(-1) as AgentMemoryLink[], MEMORIES)).toEqual([
      { memory_id: 1, description: '' },
    ]);
    // clearing the field stores a blank link (inherit too, saved as ''); it does not refill
    await user.clear(box);
    expect(screen.getByRole('textbox', { name: labelMatcher('Team notes') })).toHaveValue('');
    expect(buildMemoryLinksPayload(changes.at(-1) as AgentMemoryLink[], MEMORIES)).toEqual([
      { memory_id: 1, description: '' },
    ]);
  });

  it('keeps a different text as an explicit override in the payload', async () => {
    const { user } = renderWithProviders(<Harness />);
    await user.click(screen.getByRole('checkbox', { name: 'Team notes' }));
    const box = screen.getByRole('textbox', { name: labelMatcher('Team notes') });
    await user.clear(box);
    await user.type(box, 'Mine');
    expect(buildMemoryLinksPayload(changes.at(-1) as AgentMemoryLink[], MEMORIES)).toEqual([
      { memory_id: 1, description: 'Mine' },
    ]);
  });

  it('shows the default help text and restores an unchecked override', async () => {
    const { user } = renderWithProviders(<Harness showErrors />);
    await user.click(screen.getByRole('checkbox', { name: 'Team notes' }));
    expect(screen.getByText(tr('agentFormPage.memories.descriptionDefault'))).toBeInTheDocument();
    const box = screen.getByRole('textbox', { name: labelMatcher('Team notes') });
    expect(box).not.toBeRequired();
    expect(screen.queryByText(tr('agentFormPage.validation.memoryDescriptionRequired'))).not.toBeInTheDocument();
    await user.clear(box);
    await user.type(box, 'Mine');
    await user.click(screen.getByRole('checkbox', { name: 'Team notes' }));
    await user.click(screen.getByRole('checkbox', { name: 'Team notes' }));
    expect(screen.getByDisplayValue('Mine')).toBeInTheDocument();
  });

  it('flags a blank link only when the memory has no description either', async () => {
    const { user } = renderWithProviders(<Harness showErrors />);
    await user.click(screen.getByRole('checkbox', { name: 'Preferences' }));
    expect(screen.getByText(tr('agentFormPage.validation.memoryDescriptionRequired'))).toBeInTheDocument();
  });

  it('lets the per-agent recall_k and write_every_n_turns overrides be set and cleared', async () => {
    changes.length = 0;
    const { user } = renderWithProviders(<Harness />);
    await user.click(screen.getByRole('checkbox', { name: 'Team notes' }));
    expect(changes.at(-1)).toEqual([{ memory_id: 1, description: 'Own team notes' }]);

    await user.type(screen.getByLabelText('Memories recalled'), '9');
    expect(changes.at(-1)).toEqual([{ memory_id: 1, description: 'Own team notes', recall_k: 9 }]);
    await user.type(screen.getByLabelText('Extract every N turns'), '2');
    expect(changes.at(-1)).toEqual([{ memory_id: 1, description: 'Own team notes', recall_k: 9, write_every_n_turns: 2 }]);

    await user.clear(screen.getByLabelText('Memories recalled'));
    expect(changes.at(-1)).toEqual([{ memory_id: 1, description: 'Own team notes', recall_k: null, write_every_n_turns: 2 }]);
    await user.clear(screen.getByLabelText('Extract every N turns'));
    expect(changes.at(-1)).toEqual([{ memory_id: 1, description: 'Own team notes', recall_k: null, write_every_n_turns: null }]);
  });

  it('shows the idle flush and retention fields only where the link can write, with the memory values as placeholders', async () => {
    const hours = tr('memoryForm.idleFlushHours');
    const days = tr('memoryForm.contextRetentionDays');
    for (const access of ['read_write', 'write'] as const) {
      const { unmount } = renderWithProviders(<Harness initial={[{ memory_id: 1, description: 'x', access }]} />);
      expect(screen.getByLabelText(hours)).toHaveAttribute('placeholder', '2');
      expect(screen.getByLabelText(days)).toHaveAttribute('placeholder', '30');
      unmount();
    }
    renderWithProviders(<Harness initial={[{ memory_id: 1, description: 'x', access: 'read' }]} />);
    expect(screen.queryByLabelText(hours)).not.toBeInTheDocument();
    expect(screen.queryByLabelText(days)).not.toBeInTheDocument();
  });

  it('clamps the retention days only on blur and the idle hours while typing', async () => {
    changes.length = 0;
    const { user } = renderWithProviders(<Harness initial={[{ memory_id: 1, description: 'x' }]} />);
    const days = screen.getByLabelText(tr('memoryForm.contextRetentionDays'));
    await user.type(days, '1');
    expect(changes.at(-1)?.[0].context_retention_days).toBe(1);
    await user.type(days, '4');
    expect(changes.at(-1)?.[0].context_retention_days).toBe(14);
    await user.clear(days);
    await user.type(days, '2');
    await user.tab();
    expect(changes.at(-1)?.[0].context_retention_days).toBe(3);

    await user.type(screen.getByLabelText(tr('memoryForm.idleFlushHours')), '0');
    expect(changes.at(-1)?.[0].idle_flush_hours).toBe(0);
  });

  it('warns that generating memories needs conversation memory only when it is off', () => {
    const warning = tr('agentFormPage.memories.requiresConversational');
    const { unmount } = renderWithProviders(<Harness hasMemory={false} />);
    expect(screen.getByText(warning)).toBeInTheDocument();
    unmount();
    renderWithProviders(<Harness hasMemory />);
    expect(screen.queryByText(warning)).not.toBeInTheDocument();
  });

  it('toggles memory_enabled', async () => {
    enabledChanges.length = 0;
    const { user } = renderWithProviders(<Harness />);
    await user.click(screen.getByRole('checkbox', { name: tr('agentFormPage.memories.enabled') }));
    expect(enabledChanges).toEqual([false]);
  });
});
