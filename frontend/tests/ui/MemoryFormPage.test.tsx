import { screen, waitFor, within } from '@testing-library/react';
import { Route, Routes, useLocation } from 'react-router-dom';
import { Toaster } from 'sonner';
import { describe, expect, it } from 'vitest';

import MemoryFormPage from '../../src/pages/settings/MemoryFormPage';
import { apiError, apiMock } from './apiMock';
import { renderWithProviders, tr } from './testUtils';

const MEMORY = {
  memory_id: 3,
  name: 'Team notes',
  description: 'Shared facts',
  scope: 'open',
  default_access: 'read_write',
  vector_db_type: 'QDRANT',
  embedding_service_id: 2,
  ai_service_id: null,
  recall_k: 7,
  write_every_n_turns: 4,
  context_turns: 3,
  max_facts: null,
  cap_strategy: 'oldest',
  silo_count: 1,
  agent_count: 2,
  create_date: '2026-01-01T00:00:00Z',
};
const AGENTS = [
  { agent_id: 1, name: 'Alpha', access: null, effective_access: 'read_write' },
  { agent_id: 2, name: 'Beta', access: null, effective_access: 'read_write' },
  { agent_id: 3, name: 'Gamma', access: 'read', effective_access: 'read' },
];
const DETAIL = { ...MEMORY, extraction_prompt: 'Saved prompt', agents: AGENTS };
const EMBEDDINGS = [
  { service_id: 1, name: 'Ada', provider: 'OpenAI', model_name: 'ada', created_at: '', lifecycle_status: 'active' },
  { service_id: 2, name: 'Bge', provider: 'Ollama', model_name: 'bge', created_at: '', lifecycle_status: 'active' },
];

function SearchProbe() {
  return <output data-testid="search">{useLocation().search}</output>;
}

function setup(role: string, path: string, memoryError?: Error, detail: object = DETAIL) {
  apiMock.getApp.mockResolvedValue({ app_id: 7, name: 'Demo', user_role: role } as never);
  if (memoryError) apiMock.getMemory.mockRejectedValue(memoryError);
  else apiMock.getMemory.mockResolvedValue(detail as never);
  apiMock.getMemoryDefaultPrompt.mockResolvedValue({ extraction_prompt: 'Default prompt' } as never);
  apiMock.getEmbeddingServices.mockResolvedValue(EMBEDDINGS as never);
  apiMock.getAIServices.mockResolvedValue([] as never);
  apiMock.getMemoryFacts.mockResolvedValue({ scope: 'open', can_delete: false, items: [], next_cursor: null } as never);
  return renderWithProviders(
    <>
      <Toaster />
      <SearchProbe />
      <Routes>
        <Route path="/apps/:appId/memories" element={<p>LIST PAGE</p>} />
        <Route path="/apps/:appId/memories/new" element={<MemoryFormPage />} />
        <Route path="/apps/:appId/memories/:memoryId" element={<MemoryFormPage />} />
      </Routes>
    </>,
    { path },
  );
}

const promptBox = () => screen.getByRole('textbox', { name: new RegExp(tr('memoryForm.extractionPrompt')) });
const recallBox = () => screen.findByRole('spinbutton', { name: new RegExp(tr('memoryForm.recallK')) });
const contextBox = () => screen.getByRole('spinbutton', { name: new RegExp(tr('memoryForm.contextTurns')) });

describe('Memory form page', () => {
  it('preloads the default extraction prompt when creating and disables the facts tab', async () => {
    setup('editor', '/apps/7/memories/new');
    await waitFor(() => expect(promptBox()).toHaveValue('Default prompt'));
    expect(screen.getByRole('tab', { name: tr('memoriesPage.tabs.facts') })).toHaveAttribute('aria-disabled', 'true');
    expect(apiMock.getMemoryFacts).not.toHaveBeenCalled();
  });

  it('disables the immutable fields when editing', async () => {
    setup('editor', '/apps/7/memories/3');
    expect(await screen.findByRole('combobox', { name: tr('memoryForm.scope') })).toBeDisabled();
    expect(screen.getByRole('combobox', { name: tr('memoryForm.vectorDb') })).toBeDisabled();
    expect(screen.getByRole('combobox', { name: new RegExp(tr('memoryForm.embeddingService')) })).toBeDisabled();
    expect(promptBox()).toHaveValue('Saved prompt');
    expect(screen.getByText(tr('memoryForm.descriptionHelp'))).toBeInTheDocument();
  });

  it('shows a viewer the memory read-only, with the facts tab available', async () => {
    const { user } = setup('viewer', '/apps/7/memories/3');
    expect(await recallBox()).toHaveAttribute('readonly');
    expect(promptBox()).toBeDisabled();
    expect(screen.queryByRole('button', { name: tr('formActions.update') })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: tr('memoriesPage.delete') })).not.toBeInTheDocument();
    await user.click(screen.getByRole('tab', { name: tr('memoriesPage.tabs.facts') }));
    await waitFor(() => expect(apiMock.getMemoryFacts).toHaveBeenCalledWith(7, 3, { limit: 50 }));
  });

  it('asks for confirmation before discarding changes on cancel', async () => {
    const { user } = setup('editor', '/apps/7/memories/3');
    const recall = await recallBox();
    await user.clear(recall);
    await user.type(recall, '9');
    await user.click(screen.getByRole('button', { name: tr('formActions.cancel') }));
    expect(await screen.findByText(tr('memoriesPage.discardTitle'))).toBeInTheDocument();
    expect(screen.queryByText('LIST PAGE')).not.toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: tr('memoriesPage.discardConfirm') }));
    expect(await screen.findByText('LIST PAGE')).toBeInTheDocument();
  });

  it('leaves without asking when nothing changed', async () => {
    const { user } = setup('editor', '/apps/7/memories/3');
    await recallBox();
    await user.click(screen.getByRole('button', { name: tr('formActions.cancel') }));
    expect(await screen.findByText('LIST PAGE')).toBeInTheDocument();
  });

  it('shows "not found" for a memory that does not exist (404)', async () => {
    setup('editor', '/apps/7/memories/99', apiError(404));
    expect(await screen.findByText(tr('memoriesPage.notFound'))).toBeInTheDocument();
    expect(screen.getByRole('button', { name: tr('memoriesPage.back') })).toBeInTheDocument();
  });

  it('offers a retry on other load errors', async () => {
    setup('editor', '/apps/7/memories/3', apiError(500));
    expect(await screen.findByRole('button', { name: tr('memoriesPage.retry') })).toBeInTheDocument();
  });

  it('creates with exactly the schema fields and returns to the list', async () => {
    apiMock.createMemory.mockResolvedValue(DETAIL as never);
    const { user } = setup('editor', '/apps/7/memories/new');
    await user.type(await screen.findByRole('textbox', { name: new RegExp(tr('memoryForm.name')) }), 'My mem');
    await waitFor(() => expect(promptBox()).toHaveValue('Default prompt'));
    await user.selectOptions(screen.getByRole('combobox', { name: new RegExp(tr('memoryForm.embeddingService')) }), '1');
    await user.click(screen.getByRole('button', { name: tr('formActions.create') }));
    await waitFor(() => expect(apiMock.createMemory).toHaveBeenCalledTimes(1));
    expect(apiMock.createMemory.mock.calls[0]).toEqual([7, {
      name: 'My mem',
      description: null,
      scope: 'user',
      default_access: 'read_write',
      vector_db_type: 'PGVECTOR',
      embedding_service_id: 1,
      ai_service_id: null,
      extraction_prompt: 'Default prompt',
      recall_k: 5,
      write_every_n_turns: 5,
      context_turns: 2,
      max_facts: null,
      cap_strategy: 'oldest',
    }]);
    expect(await screen.findByText('LIST PAGE')).toBeInTheDocument();
  });

  it('updates with the full payload, keeping the immutable values', async () => {
    apiMock.updateMemory.mockResolvedValue(DETAIL as never);
    const { user } = setup('editor', '/apps/7/memories/3');
    const recall = await recallBox();
    await user.clear(recall);
    await user.type(recall, '9');
    await user.clear(contextBox());
    await user.type(contextBox(), '0');
    await user.click(screen.getByRole('button', { name: tr('formActions.update') }));
    await waitFor(() => expect(apiMock.updateMemory).toHaveBeenCalledTimes(1));
    expect(apiMock.updateMemory.mock.calls[0]).toEqual([7, 3, {
      name: 'Team notes',
      description: 'Shared facts',
      scope: 'open',
      default_access: 'read_write',
      vector_db_type: 'QDRANT',
      embedding_service_id: 2,
      ai_service_id: null,
      extraction_prompt: 'Saved prompt',
      recall_k: 9,
      write_every_n_turns: 4,
      context_turns: 0,
      max_facts: null,
      cap_strategy: 'oldest',
    }]);
  });

  it('does not save a blank number of context turns (blank is not 0)', async () => {
    const { user } = setup('editor', '/apps/7/memories/3');
    await recallBox();
    await user.clear(contextBox());
    await user.click(screen.getByRole('button', { name: tr('formActions.update') }));
    expect(await screen.findByText(tr('memoryForm.validation.contextTurns'))).toBeInTheDocument();
    expect(contextBox()).toHaveFocus();
    expect(apiMock.updateMemory).not.toHaveBeenCalled();
  });

  it('hides reset and delete for an editor and shows them to an administrator', async () => {
    const editor = setup('editor', '/apps/7/memories/3');
    await recallBox();
    expect(screen.queryByRole('button', { name: tr('memoriesPage.reset') })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: tr('memoriesPage.delete') })).not.toBeInTheDocument();
    editor.unmount();

    setup('administrator', '/apps/7/memories/3');
    expect(await screen.findByRole('button', { name: tr('memoriesPage.reset') })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: tr('memoriesPage.delete') })).toBeInTheDocument();
  });

  it('returns to the list after deleting from the page', async () => {
    apiMock.deleteMemory.mockResolvedValue(null as never);
    const { user } = setup('administrator', '/apps/7/memories/3');
    await user.click(await screen.findByRole('button', { name: tr('memoriesPage.delete') }));
    await user.click(within(screen.getByRole('dialog')).getByRole('button', { name: tr('delete') }));
    await waitFor(() => expect(apiMock.deleteMemory).toHaveBeenCalledWith(7, 3));
    expect(await screen.findByText('LIST PAGE')).toBeInTheDocument();
  });

  it('keeps unsaved edits when switching tabs', async () => {
    const { user } = setup('editor', '/apps/7/memories/3');
    const recall = await recallBox();
    await user.clear(recall);
    await user.type(recall, '9');
    await user.click(screen.getByRole('tab', { name: tr('memoriesPage.tabs.facts') }));
    await user.click(screen.getByRole('tab', { name: tr('memoriesPage.tabs.config') }));
    expect(await recallBox()).toHaveValue(9);
  });

  it('shows why the facts tab is disabled while creating', async () => {
    setup('editor', '/apps/7/memories/new');
    expect(await screen.findByText(tr('memoriesPage.tabs.factsDisabled'), { selector: 'p' })).toBeInTheDocument();
  });

  it('does not ask for confirmation when a read-only viewer goes back', async () => {
    const { user } = setup('viewer', '/apps/7/memories/3');
    await recallBox();
    await user.click(screen.getByRole('button', { name: tr('memoriesPage.back') }));
    expect(await screen.findByText('LIST PAGE')).toBeInTheDocument();
  });

  it('opens the tab named in the URL, so a reload stays on the facts tab', async () => {
    setup('editor', '/apps/7/memories/3?tab=facts');
    expect(await screen.findByRole('tab', { name: tr('memoriesPage.tabs.facts') })).toHaveAttribute('aria-selected', 'true');
    await waitFor(() => expect(apiMock.getMemoryFacts).toHaveBeenCalledWith(7, 3, { limit: 50 }));
  });

  it('keeps the selected tab in the URL', async () => {
    const { user } = setup('editor', '/apps/7/memories/3');
    await recallBox();
    await user.click(screen.getByRole('tab', { name: tr('memoriesPage.tabs.facts') }));
    expect(screen.getByTestId('search')).toHaveTextContent('?tab=facts');
    await user.click(screen.getByRole('tab', { name: tr('memoriesPage.tabs.config') }));
    expect(screen.getByTestId('search')).toBeEmptyDOMElement();
  });

  describe('default access (AC-26)', () => {
    const accessSelect = () => screen.findByRole('combobox', { name: tr('memoryForm.defaultAccess') });

    it('preselects read_write on create for both scopes', async () => {
      const { user } = setup('editor', '/apps/7/memories/new');
      expect(await accessSelect()).toHaveValue('read_write');
      await user.selectOptions(screen.getByRole('combobox', { name: tr('memoryForm.scope') }), 'open');
      expect(await accessSelect()).toHaveValue('read_write');
    });

    it('warns with the inheriting count and the discard text when write is lost', async () => {
      const { user } = setup('editor', '/apps/7/memories/3');
      await user.selectOptions(await accessSelect(), 'read');
      const alert = (await screen.findByText(tr('memoryForm.defaultAccessChange', { count: 2 }), { exact: false })).closest('div');
      expect(alert).toHaveTextContent(tr('memoryForm.defaultAccessDropsTurns'));
      await user.selectOptions(await accessSelect(), 'read_write');
      expect(screen.queryByText(tr('memoryForm.defaultAccessDropsTurns'), { exact: false })).not.toBeInTheDocument();
    });

    it('warns without the discard text when write is kept', async () => {
      const { user } = setup('editor', '/apps/7/memories/3');
      await user.selectOptions(await accessSelect(), 'write');
      expect(await screen.findByText(tr('memoryForm.defaultAccessChange', { count: 2 }), { exact: false })).toBeInTheDocument();
      expect(screen.queryByText(tr('memoryForm.defaultAccessDropsTurns'), { exact: false })).not.toBeInTheDocument();
    });

    it('does not warn when no agent inherits', async () => {
      const { user } = setup('editor', '/apps/7/memories/3', undefined, { ...DETAIL, agents: [AGENTS[2]] });
      await user.selectOptions(await accessSelect(), 'read');
      expect(screen.queryByText(tr('memoryForm.defaultAccessChange', { count: 1 }), { exact: false })).not.toBeInTheDocument();
    });

    it('shows a viewer the select disabled', async () => {
      setup('viewer', '/apps/7/memories/3');
      expect(await accessSelect()).toBeDisabled();
    });
  });

  describe('agents list (AC-27)', () => {
    it('lists agents with effective access and "inherited" only on inheriting links', async () => {
      setup('editor', '/apps/7/memories/3');
      const items = await screen.findAllByRole('listitem');
      const rows = items.filter((li) => /Alpha|Beta|Gamma/.test(li.textContent ?? ''));
      expect(rows).toHaveLength(3);
      expect(rows[0]).toHaveTextContent(tr('memoryForm.access.read_write'));
      expect(rows[0]).toHaveTextContent(tr('memoriesPage.agents.inherited'));
      expect(rows[2]).toHaveTextContent(tr('memoryForm.access.read'));
      expect(rows[2]).not.toHaveTextContent(tr('memoriesPage.agents.inherited'));
    });

    it('shows the empty state', async () => {
      setup('editor', '/apps/7/memories/3', undefined, { ...DETAIL, agents: [] });
      expect(await screen.findByText(tr('memoriesPage.agents.empty'))).toBeInTheDocument();
    });

    it('shows the list to a viewer', async () => {
      setup('viewer', '/apps/7/memories/3');
      expect(await screen.findByText('Alpha')).toBeInTheDocument();
    });
  });

  describe('fact cap', () => {
    const capBox = () => screen.findByRole('checkbox', { name: tr('memoryForm.capEnabled') });
    const maxBox = () => screen.getByRole('spinbutton', { name: new RegExp(tr('memoryForm.maxFacts')) });
    const strategySelect = () => screen.getByRole('combobox', { name: tr('memoryForm.capStrategy') });
    const CAPPED = { ...DETAIL, max_facts: 50, cap_strategy: 'least_recalled' };

    it('is off on a new memory and creates with max_facts null', async () => {
      apiMock.createMemory.mockResolvedValue(DETAIL as never);
      const { user } = setup('administrator', '/apps/7/memories/new');
      expect(await capBox()).not.toBeChecked();
      expect(screen.queryByRole('spinbutton', { name: new RegExp(tr('memoryForm.maxFacts')) })).not.toBeInTheDocument();
      await user.type(screen.getByRole('textbox', { name: new RegExp(tr('memoryForm.name')) }), 'My mem');
      await waitFor(() => expect(promptBox()).toHaveValue('Default prompt'));
      await user.selectOptions(screen.getByRole('combobox', { name: new RegExp(tr('memoryForm.embeddingService')) }), '1');
      await user.click(screen.getByRole('button', { name: tr('formActions.create') }));
      await waitFor(() => expect(apiMock.createMemory).toHaveBeenCalledTimes(1));
      expect(apiMock.createMemory.mock.calls[0][1]).toMatchObject({ max_facts: null, cap_strategy: 'oldest' });
    });

    it('shows 100, the three strategies and a help that follows the selection', async () => {
      const { user } = setup('administrator', '/apps/7/memories/new');
      await user.click(await capBox());
      expect(maxBox()).toHaveValue(100);
      expect(within(strategySelect()).getAllByRole('option').map((o) => o.getAttribute('value'))).toEqual(['oldest', 'least_useful', 'least_recalled']);
      expect(screen.getByText(tr('memoryForm.capStrategyHelp.oldest'))).toBeInTheDocument();
      await user.selectOptions(strategySelect(), 'least_useful');
      expect(screen.getByText(tr('memoryForm.capStrategyHelp.least_useful'))).toBeInTheDocument();
      expect(screen.queryByText(tr('memoryForm.capStrategyHelp.oldest'))).not.toBeInTheDocument();
    });

    it('explains the limit per user or in total depending on the scope', async () => {
      const { user } = setup('administrator', '/apps/7/memories/new');
      await user.click(await capBox());
      expect(screen.getByText(tr('memoryForm.maxFactsHelp.user'))).toBeInTheDocument();
      await user.selectOptions(screen.getByRole('combobox', { name: tr('memoryForm.scope') }), 'open');
      expect(screen.getByText(tr('memoryForm.maxFactsHelp.open'))).toBeInTheDocument();
    });

    it.each(['9', '1001'])('does not save %s and focuses the field with its error', async (value) => {
      const { user } = setup('administrator', '/apps/7/memories/3');
      await user.click(await capBox());
      await user.clear(maxBox());
      await user.type(maxBox(), value);
      await user.click(screen.getByRole('button', { name: tr('formActions.update') }));
      const error = await screen.findByText(tr('memoryForm.validation.maxFacts'));
      expect(maxBox()).toHaveAttribute('aria-describedby', expect.stringContaining(error.id));
      expect(maxBox()).toHaveFocus();
      expect(apiMock.updateMemory).not.toHaveBeenCalled();
    });

    it('loads the saved values and keeps the strategy when the cap is switched off', async () => {
      apiMock.updateMemory.mockResolvedValue(CAPPED as never);
      const { user } = setup('administrator', '/apps/7/memories/3', undefined, CAPPED);
      expect(await capBox()).toBeChecked();
      expect(maxBox()).toHaveValue(50);
      expect(strategySelect()).toHaveValue('least_recalled');
      await user.click(await capBox());
      await user.click(screen.getByRole('button', { name: tr('formActions.update') }));
      await waitFor(() => expect(apiMock.updateMemory).toHaveBeenCalledTimes(1));
      expect(apiMock.updateMemory.mock.calls[0][2]).toMatchObject({ max_facts: null, cap_strategy: 'least_recalled' });
    });

    it('marks the form as modified when the number changes', async () => {
      const { user } = setup('administrator', '/apps/7/memories/3', undefined, CAPPED);
      await capBox();
      await user.clear(maxBox());
      await user.type(maxBox(), '60');
      await user.click(screen.getByRole('button', { name: tr('formActions.cancel') }));
      expect(await screen.findByText(tr('memoriesPage.discardTitle'))).toBeInTheDocument();
    });

    it('shows a viewer the checkbox and select disabled and the number read-only', async () => {
      setup('viewer', '/apps/7/memories/3', undefined, CAPPED);
      expect(await capBox()).toBeDisabled();
      expect(strategySelect()).toBeDisabled();
      expect(maxBox()).toHaveAttribute('readonly');
      expect(screen.queryByText(tr('memoryForm.capAdminOnly'))).not.toBeInTheDocument();
    });

    it('lets an administrator turn the cap on, lower it and pick a strategy', async () => {
      apiMock.updateMemory.mockResolvedValue(CAPPED as never);
      const { user } = setup('administrator', '/apps/7/memories/3', undefined, CAPPED);
      await capBox();
      await user.clear(maxBox());
      await user.type(maxBox(), '20');
      await user.selectOptions(strategySelect(), 'least_useful');
      await user.click(screen.getByRole('button', { name: tr('formActions.update') }));
      await waitFor(() => expect(apiMock.updateMemory).toHaveBeenCalledTimes(1));
      expect(apiMock.updateMemory.mock.calls[0][2]).toMatchObject({ max_facts: 20, cap_strategy: 'least_useful' });
    });

    it('lets an editor raise the cap and change the strategy, with the role help', async () => {
      apiMock.updateMemory.mockResolvedValue(CAPPED as never);
      const { user } = setup('editor', '/apps/7/memories/3', undefined, CAPPED);
      const box = await capBox();
      const help = screen.getByText(tr('memoryForm.capAdminOnly'));
      expect(box).toBeEnabled();
      expect(maxBox()).not.toHaveAttribute('readonly');
      expect(maxBox()).toHaveAttribute('min', '50');
      for (const el of [box, maxBox(), strategySelect()]) expect(el).toHaveAttribute('aria-describedby', expect.stringContaining(help.id));
      await user.clear(maxBox());
      await user.type(maxBox(), '80');
      await user.selectOptions(strategySelect(), 'least_useful');
      await user.click(screen.getByRole('button', { name: tr('formActions.update') }));
      await waitFor(() => expect(apiMock.updateMemory).toHaveBeenCalledTimes(1));
      expect(apiMock.updateMemory.mock.calls[0][2]).toMatchObject({ max_facts: 80, cap_strategy: 'least_useful' });
    });

    it('lets an editor turn the cap off', async () => {
      apiMock.updateMemory.mockResolvedValue(CAPPED as never);
      const { user } = setup('editor', '/apps/7/memories/3', undefined, CAPPED);
      await user.click(await capBox());
      await user.click(screen.getByRole('button', { name: tr('formActions.update') }));
      await waitFor(() => expect(apiMock.updateMemory).toHaveBeenCalledTimes(1));
      expect(apiMock.updateMemory.mock.calls[0][2]).toMatchObject({ max_facts: null });
    });

    it('stops an editor lowering the cap before it reaches the server', async () => {
      const { user } = setup('editor', '/apps/7/memories/3', undefined, CAPPED);
      await capBox();
      await user.clear(maxBox());
      await user.type(maxBox(), '40');
      await user.click(screen.getByRole('button', { name: tr('formActions.update') }));
      expect(await screen.findByText(tr('memoryForm.validation.maxFactsBelowSaved', { min: 50 }))).toBeInTheDocument();
      expect(maxBox()).toHaveFocus();
      expect(apiMock.updateMemory).not.toHaveBeenCalled();
    });

    it('keeps the cap off for an editor editing a memory without one', async () => {
      apiMock.updateMemory.mockResolvedValue(DETAIL as never);
      const { user } = setup('editor', '/apps/7/memories/3', undefined, DETAIL);
      expect(await capBox()).toBeDisabled();
      await user.clear(contextBox());
      await user.type(contextBox(), '5');
      await user.click(screen.getByRole('button', { name: tr('formActions.update') }));
      await waitFor(() => expect(apiMock.updateMemory).toHaveBeenCalledTimes(1));
      expect(apiMock.updateMemory.mock.calls[0][2]).toMatchObject({ max_facts: null });
    });

    it('locks the cap for an editor when creating and sends no cap', async () => {
      apiMock.createMemory.mockResolvedValue(DETAIL as never);
      const { user } = setup('editor', '/apps/7/memories/new');
      const box = await capBox();
      expect(box).toBeDisabled();
      expect(box).toHaveAttribute('aria-describedby', expect.stringContaining(screen.getByText(tr('memoryForm.capAdminOnly')).id));
      await user.type(screen.getByRole('textbox', { name: new RegExp(tr('memoryForm.name')) }), 'My mem');
      await waitFor(() => expect(promptBox()).toHaveValue('Default prompt'));
      await user.selectOptions(screen.getByRole('combobox', { name: new RegExp(tr('memoryForm.embeddingService')) }), '1');
      await user.click(screen.getByRole('button', { name: tr('formActions.create') }));
      await waitFor(() => expect(apiMock.createMemory).toHaveBeenCalledTimes(1));
      expect(apiMock.createMemory.mock.calls[0][1]).toMatchObject({ max_facts: null, cap_strategy: 'oldest' });
    });

    it('shows the server 403 in the error banner', async () => {
      apiMock.updateMemory.mockRejectedValue(new Error('Only administrators can enable or lower the fact cap'));
      const { user } = setup('administrator', '/apps/7/memories/3', undefined, CAPPED);
      await user.click(await capBox());
      await user.click(screen.getByRole('button', { name: tr('formActions.update') }));
      expect(await screen.findByRole('alert')).toHaveTextContent('Only administrators can enable or lower the fact cap');
    });
  });
});
