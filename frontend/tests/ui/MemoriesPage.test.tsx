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
      <Route path="/apps/:appId/memories/new" element={<p>NEW PAGE</p>} />
      <Route path="/apps/:appId/memories/:memoryId" element={<p>MEMORY PAGE</p>} />
    </Routes>
    </>,
    { path: '/apps/7/memories' },
  );
}

describe('Memories page', () => {
  it('navigates to the new-memory page instead of opening a panel', async () => {
    const { user } = setup('editor');
    await user.click(await screen.findByRole('button', { name: tr('memoriesPage.add') }));
    expect(await screen.findByText('NEW PAGE')).toBeInTheDocument();
    expect(screen.getByTestId('location')).toHaveTextContent('/apps/7/memories/new');
  });

  it('opens the memory page from its name', async () => {
    const { user } = setup('editor');
    await user.click(await screen.findByRole('link', { name: MEMORY.name }));
    expect(await screen.findByText('MEMORY PAGE')).toBeInTheDocument();
    expect(screen.getByTestId('location')).toHaveTextContent('/apps/7/memories/3');
  });

  it('lets a viewer open a memory to see its stored facts', async () => {
    const { user } = setup('viewer');
    await user.click(await screen.findByRole('link', { name: MEMORY.name }));
    expect(await screen.findByText('MEMORY PAGE')).toBeInTheDocument();
  });

  it('hides actions by role', async () => {
    const viewer = setup('viewer');
    await screen.findByText(MEMORY.name);
    expect(screen.queryByRole('button', { name: tr('memoriesPage.add') })).not.toBeInTheDocument();
    await viewer.user.click(within(screen.getByRole('table')).getByRole('button', { name: /./, expanded: false }));
    expect(await screen.findByText(tr('memoriesPage.view'))).toBeInTheDocument();
    expect(screen.queryByText(tr('memoriesPage.reset'))).not.toBeInTheDocument();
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
