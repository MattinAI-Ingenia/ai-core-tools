import { screen, waitFor, within } from '@testing-library/react';
import { Route, Routes } from 'react-router-dom';
import { Toaster } from 'sonner';
import { describe, expect, it } from 'vitest';

import MemoriesPage from '../../src/pages/settings/MemoriesPage';
import { apiMock } from './apiMock';
import { renderWithProviders, tr } from './testUtils';
import { ApiError } from '../../src/services/api';

const MEMORY = {
  memory_id: 3,
  name: 'Team notes',
  description: 'Shared facts',
  scope: 'open',
  vector_db_type: 'QDRANT',
  embedding_service_id: 2,
  ai_service_id: null,
  recall_k: 7,
  write_every_n_turns: 4,
  silo_count: 1,
  agent_count: 2,
  create_date: '2026-01-01T00:00:00Z',
};
const DETAIL = { ...MEMORY, extraction_prompt: 'Saved prompt', agents: [] };
const EMBEDDINGS = [
  { service_id: 1, name: 'Ada', provider: 'OpenAI', model_name: 'ada', created_at: '', lifecycle_status: 'active' },
  { service_id: 2, name: 'Bge', provider: 'Ollama', model_name: 'bge', created_at: '', lifecycle_status: 'active' },
];

function setup(role: string) {
  apiMock.getApp.mockResolvedValue({ app_id: 7, name: 'Demo', user_role: role } as never);
  apiMock.getMemories.mockResolvedValue([MEMORY] as never);
  apiMock.getMemory.mockResolvedValue(DETAIL as never);
  apiMock.getMemoryDefaultPrompt.mockResolvedValue({ extraction_prompt: 'Default prompt' } as never);
  apiMock.getEmbeddingServices.mockResolvedValue(EMBEDDINGS as never);
  apiMock.getAIServices.mockResolvedValue([] as never);
  apiMock.resetMemory.mockResolvedValue({} as never);
  return renderWithProviders(
    <>
      <Toaster />
    <Routes>
      <Route path="/apps/:appId/memories" element={<MemoriesPage />} />
    </Routes>
    </>,
    { path: '/apps/7/memories' },
  );
}

describe('Memories page', () => {
  it('preloads the default extraction prompt when creating', async () => {
    const { user } = setup('editor');
    await user.click(await screen.findByRole('button', { name: tr('memoriesPage.add') }));
    const prompt = await screen.findByRole('textbox', { name: new RegExp(tr('memoryForm.extractionPrompt')) });
    await waitFor(() => expect(prompt).toHaveValue('Default prompt'));
  });

  it('disables the immutable fields when editing', async () => {
    const { user } = setup('editor');
    await user.click(await screen.findByRole('button', { name: MEMORY.name }));
    const scope = await screen.findByRole('combobox', { name: tr('memoryForm.scope') });
    expect(scope).toBeDisabled();
    expect(screen.getByRole('combobox', { name: tr('memoryForm.vectorDb') })).toBeDisabled();
    expect(screen.getByRole('combobox', { name: new RegExp(tr('memoryForm.embeddingService')) })).toBeDisabled();
    expect(screen.getByRole('textbox', { name: new RegExp(tr('memoryForm.extractionPrompt')) })).toHaveValue('Saved prompt');
  });

  it('hides actions by role', async () => {
    const viewer = setup('viewer');
    await screen.findByText(MEMORY.name);
    expect(screen.queryByRole('button', { name: tr('memoriesPage.add') })).not.toBeInTheDocument();
    expect(screen.getByText(tr('memoriesPage.viewOnly'))).toBeInTheDocument();
    viewer.unmount();

    const editor = setup('editor');
    await screen.findByRole('button', { name: tr('memoriesPage.add') });
    await editor.user.click(within(screen.getByRole('table')).getByRole('button', { name: /./, expanded: false }));
    expect(await screen.findByText(tr('memoriesPage.edit'))).toBeInTheDocument();
    expect(screen.queryByText(tr('memoriesPage.reset'))).not.toBeInTheDocument();
    expect(screen.queryByText(tr('memoriesPage.delete'))).not.toBeInTheDocument();
  });

  it('asks for confirmation before resetting', async () => {
    const { user } = setup('administrator');
    await screen.findByText(MEMORY.name);
    await user.click(within(screen.getByRole('table')).getByRole('button', { name: /./, expanded: false }));
    await user.click(await screen.findByText(tr('memoriesPage.reset')));
    expect(await screen.findByText(tr('memoriesPage.confirmResetTitle'))).toBeInTheDocument();
    expect(apiMock.resetMemory).not.toHaveBeenCalled();
    const dialog = screen.getByRole('dialog');
    await user.click(within(dialog).getByRole('button', { name: tr('memoriesPage.reset') }));
    await waitFor(() => expect(apiMock.resetMemory).toHaveBeenCalledWith(7, 3));
  });

  it('creates with exactly the schema fields', async () => {
    apiMock.createMemory.mockResolvedValue(DETAIL as never);
    const { user } = setup('editor');
    await user.click(await screen.findByRole('button', { name: tr('memoriesPage.add') }));
    await user.type(await screen.findByRole('textbox', { name: new RegExp(tr('memoryForm.name')) }), 'My mem');
    await waitFor(() => expect(screen.getByRole('textbox', { name: new RegExp(tr('memoryForm.extractionPrompt')) })).toHaveValue('Default prompt'));
    await user.selectOptions(screen.getByRole('combobox', { name: new RegExp(tr('memoryForm.embeddingService')) }), '1');
    await user.click(screen.getByRole('button', { name: tr('formActions.create') }));
    await waitFor(() => expect(apiMock.createMemory).toHaveBeenCalledTimes(1));
    expect(apiMock.createMemory.mock.calls[0]).toEqual([7, {
      name: 'My mem',
      description: null,
      scope: 'user',
      vector_db_type: 'PGVECTOR',
      embedding_service_id: 1,
      ai_service_id: null,
      extraction_prompt: 'Default prompt',
      recall_k: 5,
      write_every_n_turns: 5,
    }]);
  });

  it('updates with the full payload, keeping the immutable values', async () => {
    apiMock.updateMemory.mockResolvedValue(DETAIL as never);
    const { user } = setup('editor');
    await user.click(await screen.findByRole('button', { name: MEMORY.name }));
    const recall = await screen.findByRole('spinbutton', { name: new RegExp(tr('memoryForm.recallK')) });
    await user.clear(recall);
    await user.type(recall, '9');
    await user.click(screen.getByRole('button', { name: tr('formActions.update') }));
    await waitFor(() => expect(apiMock.updateMemory).toHaveBeenCalledTimes(1));
    expect(apiMock.updateMemory.mock.calls[0]).toEqual([7, 3, {
      name: 'Team notes',
      description: 'Shared facts',
      scope: 'open',
      vector_db_type: 'QDRANT',
      embedding_service_id: 2,
      ai_service_id: null,
      extraction_prompt: 'Saved prompt',
      recall_k: 9,
      write_every_n_turns: 4,
    }]);
  });

  it('explains an incomplete reset (503)', async () => {
    const { user } = setup('administrator');
    apiMock.resetMemory.mockRejectedValue(new ApiError('boom', 503));

    await screen.findByText(MEMORY.name);
    await user.click(within(screen.getByRole('table')).getByRole('button', { name: /./, expanded: false }));
    await user.click(await screen.findByText(tr('memoriesPage.reset')));
    await user.click(within(screen.getByRole('dialog')).getByRole('button', { name: tr('memoriesPage.reset') }));
    expect(await screen.findByText(tr('memoriesPage.resetIncomplete'))).toBeInTheDocument();
  });

  it('explains a partial delete (503) and refreshes the list', async () => {
    apiMock.deleteMemory.mockRejectedValue(new ApiError('boom', 503));
    const { user } = setup('administrator');
    await screen.findByText(MEMORY.name);
    await user.click(within(screen.getByRole('table')).getByRole('button', { name: /./, expanded: false }));
    await user.click(await screen.findByText(tr('memoriesPage.delete')));
    await user.click(within(screen.getByRole('dialog')).getByRole('button', { name: tr('delete') }));
    expect(await screen.findByText(tr('memoriesPage.deletePartial'))).toBeInTheDocument();
    await waitFor(() => expect(apiMock.getMemories).toHaveBeenCalledTimes(2));
  });
});
