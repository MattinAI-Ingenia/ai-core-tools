import { useState } from 'react';
import { screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import AgentMemoriesCard, { type AgentMemoryLink, type AgentMemoryOption } from '../../src/components/forms/AgentMemoriesCard';
import { renderWithProviders, tr } from './testUtils';

const MEMORIES: AgentMemoryOption[] = [
  { memory_id: 1, name: 'Team notes', scope: 'open', description: 'Own team notes' },
  { memory_id: 3, name: 'Write only', scope: 'open', default_access: 'write' },
];

interface HarnessProps {
  readonly hasMemory?: boolean;
  readonly showAccessErrors?: boolean;
  readonly initial: AgentMemoryLink[];
}

function Harness({ hasMemory = true, showAccessErrors = false, initial }: HarnessProps) {
  const [links, setLinks] = useState<AgentMemoryLink[]>(initial);
  return (
    <AgentMemoriesCard
      memories={MEMORIES}
      links={links}
      memoryEnabled
      hasMemory={hasMemory}
      showErrors={false}
      showAccessErrors={showAccessErrors}
      onChange={setLinks}
      onToggle={vi.fn()}
      onEnabledChange={vi.fn()}
      onManage={vi.fn()}
    />
  );
}

const accessLabel = (name: string) => tr('agentFormPage.memories.accessLabel', { name });
const descriptionLabel = (accessible: string) => accessible.includes(tr('agentFormPage.memories.descriptionLabel', { name: 'Team notes' }));
const team = (extra: Partial<AgentMemoryLink> = {}): AgentMemoryLink[] => [
  { memory_id: 1, description: 'Own team notes', recall_k: 7, write_every_n_turns: 3, ...extra },
];

describe('AgentMemoriesCard access', () => {
  it('offers inherit plus the 3 options and hides the fields access does not use (AC-28)', async () => {
    const { user } = renderWithProviders(<Harness initial={team()} />);
    const select = screen.getByLabelText(accessLabel('Team notes')) as HTMLSelectElement;
    expect(Array.from(select.options).map((o) => o.textContent)).toEqual([
      tr('agentFormPage.memories.accessInherit', { access: tr('memoryForm.access.read_write') }),
      tr('memoryForm.access.read'),
      tr('memoryForm.access.write'),
      tr('memoryForm.access.read_write'),
    ]);

    await user.selectOptions(select, 'write');
    expect(screen.queryByRole('textbox', { name: descriptionLabel })).not.toBeInTheDocument();
    expect(screen.queryByLabelText('Memories recalled')).not.toBeInTheDocument();
    expect(screen.getByLabelText('Extract every N turns')).toHaveValue(3);

    await user.selectOptions(select, 'read');
    expect(screen.queryByLabelText('Extract every N turns')).not.toBeInTheDocument();
    expect(screen.getByLabelText('Memories recalled')).toHaveValue(7);

    await user.selectOptions(select, 'read_write');
    expect(screen.getByRole('textbox', { name: descriptionLabel })).toHaveValue('Own team notes');
    expect(screen.getByLabelText('Memories recalled')).toHaveValue(7);
    expect(screen.getByLabelText('Extract every N turns')).toHaveValue(3);
  });

  it('uses the memory default in the inherit label', () => {
    renderWithProviders(<Harness initial={[{ memory_id: 3, description: '' }]} />);
    const inherit = tr('agentFormPage.memories.accessInherit', { access: tr('memoryForm.access.write') });
    expect(screen.getByRole('option', { name: inherit })).toBeInTheDocument();
  });

  it('disables write options and explains why without conversation memory (AC-29)', () => {
    renderWithProviders(<Harness hasMemory={false} initial={team()} />);
    const select = screen.getByLabelText(accessLabel('Team notes'));
    expect(screen.getByRole('option', { name: tr('memoryForm.access.write') })).toBeDisabled();
    expect(screen.getByRole('option', { name: tr('memoryForm.access.read_write') })).toBeDisabled();
    expect(screen.getByRole('option', { name: tr('memoryForm.access.read') })).toBeEnabled();
    const ids = (select.getAttribute('aria-describedby') ?? '').split(' ');
    expect(ids.map((id) => document.getElementById(id)?.textContent)).toContain(tr('agentFormPage.memories.accessNeedsConversation'));
  });

  it('shows the error on an explicit write link only after a save attempt (AC-29)', () => {
    const error = tr('agentFormPage.validation.memoryAccessNeedsConversation');
    const { unmount } = renderWithProviders(<Harness hasMemory={false} initial={team({ access: 'write' })} />);
    expect(screen.queryByText(error)).not.toBeInTheDocument();
    unmount();
    renderWithProviders(<Harness hasMemory={false} showAccessErrors initial={team({ access: 'write' })} />);
    expect(screen.getByText(error)).toBeInTheDocument();
    expect(screen.getByLabelText(accessLabel('Team notes'))).toHaveAttribute('id', 'memory_access');
  });

  it('warns on a link inheriting write, not on one inheriting read_write (AC-29)', () => {
    const warning = tr('agentFormPage.memories.inheritedWriteNoEffect');
    const { unmount } = renderWithProviders(<Harness hasMemory={false} initial={[{ memory_id: 3, description: '' }]} />);
    expect(screen.getByText(warning)).toBeInTheDocument();
    unmount();
    renderWithProviders(<Harness hasMemory={false} initial={team()} />);
    expect(screen.queryByText(warning)).not.toBeInTheDocument();
  });
});
