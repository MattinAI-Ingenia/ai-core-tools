import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { I18nextProvider } from 'react-i18next';
import { Toaster } from 'sonner';
import { describe, expect, it } from 'vitest';

import i18n from '../../src/i18n';
import { ConfirmProvider } from '../../src/contexts/ConfirmContext';
import MemoryFactsTab from '../../src/components/memories/MemoryFactsTab';
import { apiError, apiMock } from './apiMock';
import { tr } from './testUtils';

function fact(id: string, text: string, score: number | null = null, recall_count: number | null = null) {
  return { id, text, created_at: '2026-03-01T10:00:00', agent_id: 5, agent_name: 'Helper', score, recall_count };
}

function page(items: ReturnType<typeof fact>[], overrides: Record<string, unknown> = {}) {
  return { scope: 'user', can_delete: true, items, next_cursor: null, ...overrides } as never;
}

function setup() {
  const user = userEvent.setup();
  render(
    <I18nextProvider i18n={i18n}>
      <ConfirmProvider>
        <Toaster />
        <MemoryFactsTab appId={7} memoryId={3} />
      </ConfirmProvider>
    </I18nextProvider>,
  );
  return { user };
}

const rowFor = (text: string) => screen.getByText(text).closest('tr') as HTMLElement;

async function confirmDelete(user: ReturnType<typeof userEvent.setup>, text: string) {
  await user.click(within(rowFor(text)).getByRole('button'));
  await user.click(within(screen.getByRole('dialog')).getByRole('button', { name: tr('delete') }));
}

describe('Memory facts tab', () => {
  it('lists the facts and loads more with the cursor, appending at the end', async () => {
    apiMock.getMemoryFacts
      .mockResolvedValueOnce(page([fact('a', 'First fact')], { next_cursor: 'cur-1' }))
      .mockResolvedValueOnce(page([fact('b', 'Second fact')]));
    const { user } = setup();

    expect(await screen.findByText('First fact')).toBeInTheDocument();
    expect(screen.getByText(tr('memoryFacts.scopeNote.user'))).toBeInTheDocument();
    expect(apiMock.getMemoryFacts).toHaveBeenCalledWith(7, 3, { limit: 50 });

    await user.click(screen.getByRole('button', { name: tr('memoryFacts.loadMore') }));
    expect(await screen.findByText('Second fact')).toBeInTheDocument();
    expect(apiMock.getMemoryFacts).toHaveBeenLastCalledWith(7, 3, { limit: 50, cursor: 'cur-1' });
    expect(screen.getByText('First fact')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: tr('memoryFacts.loadMore') })).not.toBeInTheDocument();
    expect(screen.getByRole('status')).toHaveTextContent(tr('memoryFacts.loadedMore', { count: 1 }));
  });

  it('hides delete when the caller cannot delete', async () => {
    apiMock.getMemoryFacts.mockResolvedValue(page([fact('a', 'First fact')], { scope: 'open', can_delete: false }));
    setup();
    await screen.findByText('First fact');
    expect(screen.getByText(tr('memoryFacts.scopeNote.open'))).toBeInTheDocument();
    expect(within(rowFor('First fact')).queryByRole('button')).not.toBeInTheDocument();
  });

  it('confirms, deletes and removes the row', async () => {
    apiMock.getMemoryFacts.mockResolvedValue(page([fact('a', 'First fact'), fact('b', 'Second fact')]));
    apiMock.deleteMemoryFact.mockResolvedValue(null as never);
    const { user } = setup();
    await screen.findByText('First fact');

    await user.click(within(rowFor('First fact')).getByRole('button'));
    expect(apiMock.deleteMemoryFact).not.toHaveBeenCalled();
    await user.click(within(screen.getByRole('dialog')).getByRole('button', { name: tr('delete') }));

    await waitFor(() => expect(apiMock.deleteMemoryFact).toHaveBeenCalledWith(7, 3, 'a'));
    await waitFor(() => expect(screen.queryByText('First fact')).not.toBeInTheDocument());
    expect(screen.getByText('Second fact')).toBeInTheDocument();
  });

  it('moves focus to the next delete button after a delete', async () => {
    apiMock.getMemoryFacts.mockResolvedValue(page([fact('a', 'First fact'), fact('b', 'Second fact')]));
    apiMock.deleteMemoryFact.mockResolvedValue(null as never);
    const { user } = setup();
    await screen.findByText('First fact');
    await confirmDelete(user, 'First fact');
    await waitFor(() => expect(screen.queryByText('First fact')).not.toBeInTheDocument());
    await waitFor(() => expect(within(rowFor('Second fact')).getByRole('button')).toHaveFocus());
    expect(screen.getByRole('status')).toHaveTextContent(tr('memoryFacts.deleted', { count: 1 }));
  });

  it('moves focus to the empty state after deleting the last fact', async () => {
    apiMock.getMemoryFacts.mockResolvedValue(page([fact('a', 'Only fact')]));
    apiMock.deleteMemoryFact.mockResolvedValue(null as never);
    const { user } = setup();
    await screen.findByText('Only fact');
    await confirmDelete(user, 'Only fact');
    await waitFor(() => expect(screen.getByRole('heading', { name: tr('memoryFacts.emptyTitle') })).toHaveFocus());
  });

  it('removes the row too when the fact is already gone (404)', async () => {
    apiMock.getMemoryFacts.mockResolvedValue(page([fact('a', 'First fact')]));
    apiMock.deleteMemoryFact.mockRejectedValue(apiError(404));
    const { user } = setup();
    await screen.findByText('First fact');
    await confirmDelete(user, 'First fact');
    await waitFor(() => expect(screen.queryByText('First fact')).not.toBeInTheDocument());
  });

  it('keeps the row and says to retry on 503', async () => {
    apiMock.getMemoryFacts.mockResolvedValue(page([fact('a', 'First fact')]));
    apiMock.deleteMemoryFact.mockRejectedValue(apiError(503));
    const { user } = setup();
    await screen.findByText('First fact');
    await confirmDelete(user, 'First fact');
    expect(await screen.findByText(tr('memoryFacts.deleteRetry'))).toBeInTheDocument();
    expect(screen.getByText('First fact')).toBeInTheDocument();
  });

  it('shows the empty state', async () => {
    apiMock.getMemoryFacts.mockResolvedValue(page([]));
    setup();
    expect(await screen.findByText(tr('memoryFacts.emptyTitle'))).toBeInTheDocument();
  });

  it('shows an unavailable message with retry on 503', async () => {
    apiMock.getMemoryFacts
      .mockRejectedValueOnce(apiError(503))
      .mockResolvedValueOnce(page([fact('a', 'First fact')]));
    const { user } = setup();
    expect(await screen.findByText(tr('memoryFacts.unavailable'))).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: tr('memoriesPage.retry') }));
    expect(await screen.findByText('First fact')).toBeInTheDocument();
  });

  it('hides edit when the caller cannot edit', async () => {
    apiMock.getMemoryFacts.mockResolvedValue(page([fact('a', 'First fact')], { can_edit: false }));
    setup();
    await screen.findByText('First fact');
    expect(within(rowFor('First fact')).getByRole('button', {
      name: tr('memoryFacts.deleteFact', { row: 1, text: 'First fact' }),
    })).toBeInTheDocument();
    expect(within(rowFor('First fact')).queryByRole('button', {
      name: tr('memoryFacts.editFact', { row: 1, text: 'First fact' }),
    })).not.toBeInTheDocument();
  });

  it('edits a fact inline and saves the new text', async () => {
    apiMock.getMemoryFacts.mockResolvedValue(page([fact('a', 'First fact'), fact('b', 'Second fact')], { can_edit: true }));
    apiMock.updateMemoryFact.mockResolvedValue({ id: 'a', text: 'new text' } as never);
    const { user } = setup();
    await screen.findByText('First fact');

    await user.click(within(rowFor('First fact')).getByRole('button', {
      name: tr('memoryFacts.editFact', { row: 1, text: 'First fact' }),
    }));
    const box = screen.getByRole('textbox');
    expect(box).toHaveValue('First fact');
    await user.clear(box);
    await user.type(box, 'new text');
    await user.click(screen.getByRole('button', { name: tr('save') }));

    await waitFor(() => expect(apiMock.updateMemoryFact).toHaveBeenCalledWith(7, 3, 'a', 'new text'));
    expect(await screen.findByText('new text')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: tr('save') })).not.toBeInTheDocument();
    expect(screen.getByText('Second fact')).toBeInTheDocument();
    expect(screen.getByRole('status')).toHaveTextContent(tr('memoryFacts.edited'));
  });

  it('cancels an inline edit without saving', async () => {
    apiMock.getMemoryFacts.mockResolvedValue(page([fact('a', 'First fact')], { can_edit: true }));
    const { user } = setup();
    await screen.findByText('First fact');
    await user.click(within(rowFor('First fact')).getByRole('button', {
      name: tr('memoryFacts.editFact', { row: 1, text: 'First fact' }),
    }));
    await user.clear(screen.getByRole('textbox'));
    await user.type(screen.getByRole('textbox'), 'unsaved');
    await user.click(screen.getByRole('button', { name: tr('cancel') }));
    expect(apiMock.updateMemoryFact).not.toHaveBeenCalled();
    expect(screen.getByText('First fact')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: tr('save') })).not.toBeInTheDocument();
  });

  it('blocks saving an empty edit and shows the validation message', async () => {
    apiMock.getMemoryFacts.mockResolvedValue(page([fact('a', 'First fact')], { can_edit: true }));
    const { user } = setup();
    await screen.findByText('First fact');
    await user.click(within(rowFor('First fact')).getByRole('button', {
      name: tr('memoryFacts.editFact', { row: 1, text: 'First fact' }),
    }));
    await user.clear(screen.getByRole('textbox'));
    await user.click(screen.getByRole('button', { name: tr('save') }));
    expect(apiMock.updateMemoryFact).not.toHaveBeenCalled();
    expect(screen.getByText(tr('memoryFacts.editEmpty'))).toBeInTheDocument();
  });

  it('removes the row too when saving a fact that is already gone (404)', async () => {
    apiMock.getMemoryFacts.mockResolvedValue(page([fact('a', 'First fact')], { can_edit: true }));
    apiMock.updateMemoryFact.mockRejectedValue(apiError(404));
    const { user } = setup();
    await screen.findByText('First fact');
    await user.click(within(rowFor('First fact')).getByRole('button', {
      name: tr('memoryFacts.editFact', { row: 1, text: 'First fact' }),
    }));
    await user.type(screen.getByRole('textbox'), 'new');
    await user.click(screen.getByRole('button', { name: tr('save') }));
    await waitFor(() => expect(screen.queryByText('First fact')).not.toBeInTheDocument());
  });

  it('keeps the row and says to retry when the edit hits 503', async () => {
    apiMock.getMemoryFacts.mockResolvedValue(page([fact('a', 'First fact')], { can_edit: true }));
    apiMock.updateMemoryFact.mockRejectedValue(apiError(503));
    const { user } = setup();
    await screen.findByText('First fact');
    await user.click(within(rowFor('First fact')).getByRole('button', {
      name: tr('memoryFacts.editFact', { row: 1, text: 'First fact' }),
    }));
    await user.type(screen.getByRole('textbox'), 'new');
    await user.click(screen.getByRole('button', { name: tr('save') }));
    expect(await screen.findByText(tr('memoryFacts.editRetry'))).toBeInTheDocument();
    expect(screen.getByText('First fact')).toBeInTheDocument();
  });

  it('shows the usefulness and recall columns, read-only, and keeps them after an edit (AC-29)', async () => {
    apiMock.getMemoryFacts.mockResolvedValue(
      page([fact('a', 'Scored fact', 4, 7), fact('b', 'Unscored fact')], { can_edit: true }),
    );
    apiMock.updateMemoryFact.mockResolvedValue({ id: 'a', text: 'new text' } as never);
    const { user } = setup();
    await screen.findByText('Scored fact');
    expect(screen.getByRole('columnheader', { name: tr('memoryFacts.columns.score') })).toBeInTheDocument();
    expect(screen.getByRole('columnheader', { name: tr('memoryFacts.columns.recallCount') })).toBeInTheDocument();
    const scored = within(rowFor('Scored fact')).getAllByRole('cell').map((c) => c.textContent);
    expect(scored).toEqual(expect.arrayContaining(['4', '7']));
    const unscored = within(rowFor('Unscored fact')).getAllByRole('cell').map((c) => c.textContent);
    expect(unscored.filter((c) => c === '-')).toHaveLength(2);

    await user.click(within(rowFor('Scored fact')).getByRole('button', {
      name: tr('memoryFacts.editFact', { row: 1, text: 'Scored fact' }),
    }));
    expect(screen.getAllByRole('textbox')).toHaveLength(1);
    await user.clear(screen.getByRole('textbox'));
    await user.type(screen.getByRole('textbox'), 'new text');
    await user.click(screen.getByRole('button', { name: tr('save') }));
    await screen.findByText('new text');
    const after = within(rowFor('new text')).getAllByRole('cell').map((c) => c.textContent);
    expect(after).toEqual(expect.arrayContaining(['4', '7']));
  });
});
