import { useState } from 'react';
import { screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import AgentMemoriesCard, { type AgentMemoryLink } from '../../src/components/forms/AgentMemoriesCard';
import { toggleMemoryLink } from '../../src/components/forms/agentMemories';
import { renderWithProviders, tr } from './testUtils';

const MEMORIES = [
  { memory_id: 1, name: 'Team notes', scope: 'open' as const, description: 'Own team notes' },
  { memory_id: 2, name: 'Preferences', scope: 'user' as const },
];

const changes: AgentMemoryLink[][] = [];
const enabledChanges: boolean[] = [];

function Harness({ hasMemory = true, showErrors = false }: Readonly<{ hasMemory?: boolean; showErrors?: boolean }>) {
  const [links, setLinks] = useState<AgentMemoryLink[]>([]);
  const [enabled, setEnabled] = useState(true);
  const [drafts, setDrafts] = useState<Record<number, string>>({});
  return (
    <AgentMemoriesCard
      memories={MEMORIES}
      links={links}
      memoryEnabled={enabled}
      hasMemory={hasMemory}
      showErrors={showErrors}
      onChange={(next) => { changes.push(next); setLinks(next); }}
      onToggle={(id) => {
        const next = toggleMemoryLink(links, drafts, id);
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
  it('associates a memory with a description and disassociates it', async () => {
    changes.length = 0;
    const { user } = renderWithProviders(<Harness />);
    expect(screen.queryByRole('textbox')).not.toBeInTheDocument();

    await user.click(screen.getByRole('checkbox', { name: 'Team notes' }));
    expect(changes.at(-1)).toEqual([{ memory_id: 1, description: '' }]);

    await user.type(
      screen.getByRole('textbox', { name: labelMatcher('Team notes') }),
      'Facts about the team',
    );
    expect(changes.at(-1)).toEqual([{ memory_id: 1, description: 'Facts about the team' }]);

    await user.click(screen.getByRole('checkbox', { name: 'Team notes' }));
    expect(changes.at(-1)).toEqual([]);
    expect(screen.queryByRole('textbox')).not.toBeInTheDocument();
  });

  it('shows the memory description as help text (not placeholder) and restores an unchecked override', async () => {
    const { user } = renderWithProviders(<Harness showErrors />);
    await user.click(screen.getByRole('checkbox', { name: 'Team notes' }));
    const box = screen.getByRole('textbox', { name: labelMatcher('Team notes') });
    expect(box).not.toHaveAttribute('placeholder');
    expect(box).toHaveAccessibleDescription(new RegExp('Own team notes'));
    expect(box).not.toBeRequired();
    expect(screen.queryByText(tr('agentFormPage.validation.memoryDescriptionRequired'))).not.toBeInTheDocument();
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
