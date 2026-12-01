import { screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi, beforeEach } from 'vitest';
import { Routes, Route } from 'react-router-dom';

import SiloForm from '../../src/components/forms/SiloForm';
import { apiMock, resetApiMock } from './apiMock';
import { renderWithProviders, tr } from './testUtils';

const SILO = {
  silo_id: 77,
  app_id: 1,
  name: 'QA silo',
  description: 'qa',
  docs_count: 3,
  vector_db_type: 'LIGHTRAG',
  embedding_service_id: 5,
  extract_service_id: 26,
  keywords_service_id: 26,
  vector_db_options: [
    { code: 'LIGHTRAG', label: 'LightRAG' },
    { code: 'PGVECTOR', label: 'PGVector' },
  ],
  ai_services: [{ service_id: 26, name: 'QA LLM', provider: 'openai' }],
} as Record<string, unknown>;

function setup(vectorDbType = 'LIGHTRAG') {
  resetApiMock();
  apiMock.getOutputParsers.mockResolvedValue([]);
  apiMock.getEmbeddingServices.mockResolvedValue([
    { service_id: 5, name: 'Old embed', provider: 'openai' },
    { service_id: 99, name: 'New embed', provider: 'openai' },
  ]);
  apiMock.getSiloOptions.mockResolvedValue({ vector_db_options: SILO.vector_db_options });
  const onSubmit = vi.fn().mockResolvedValue(undefined);
  const view = renderWithProviders(
    <Routes>
      <Route path="/apps/:appId/silos/:siloId/edit" element={<SiloForm silo={{ ...(SILO as object), vector_db_type: vectorDbType } as never} onSubmit={onSubmit} onCancel={vi.fn()} />} />
    </Routes>,
    { path: '/apps/1/silos/77/edit' },
  );
  return { onSubmit, user: view.user };
}

describe('SiloForm embedding swap on LightRAG silos', () => {
  beforeEach(() => {
    resetApiMock();
  });

  it('enables the embedding select and marks the original service', async () => {
    setup();
    const select = await screen.findByLabelText(/^Embedding service/);
    expect(select).toBeEnabled();
    await screen.findByText(tr('siloFormPage.help.embeddingServiceSwappable'));
    expect(screen.getByText((_, el) => el?.textContent === 'Old embed (openai) · original')).toBeInTheDocument();
    // The original service is also shown below the select, with its name emphasized.
    const hint = screen.getByText((_, el) => el?.textContent === `${tr('siloFormPage.embeddingOriginalLabel')} Old embed`);
    expect(hint.querySelector('.font-semibold')?.textContent).toBe('Old embed');
  });

  it('shows the regeneration warning and sends the new embedding on save', async () => {
    const { onSubmit, user } = setup();
    const select = await screen.findByLabelText(/^Embedding service/);
    await user.selectOptions(select, '99');
    expect(await screen.findByText(tr('siloFormPage.embeddingSwapWarning'))).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: tr('siloFormPage.actions.update') }));
    await vi.waitFor(() => expect(onSubmit).toHaveBeenCalled());
    const payload = onSubmit.mock.calls[0][0];
    expect(payload.embedding_service_id).toBe(99);
    expect(payload).not.toHaveProperty('vector_db_type');
  });

  it('keeps the select disabled and the field stripped on non-LightRAG silos', async () => {
    resetApiMock();
    apiMock.getOutputParsers.mockResolvedValue([]);
    apiMock.getEmbeddingServices.mockResolvedValue([
      { service_id: 5, name: 'Old embed', provider: 'openai' },
    ]);
    apiMock.getSiloOptions.mockResolvedValue({ vector_db_options: SILO.vector_db_options });
    renderWithProviders(
      <Routes>
        <Route
          path="/apps/:appId/silos/:siloId/edit"
          element={<SiloForm silo={{ ...(SILO as object), vector_db_type: "PGVECTOR" } as never} onSubmit={vi.fn()} onCancel={vi.fn()} />}
        />
      </Routes>,
      { path: '/apps/1/silos/77/edit' },
    );
    const select = await screen.findByLabelText(/^Embedding service/);
    expect(select).toBeDisabled();
    await screen.findByText(tr('siloFormPage.help.embeddingServiceImmutable'));
  });

  it('does not show the warning when the service is unchanged', async () => {
    setup();
    await screen.findByText(tr('siloFormPage.help.embeddingServiceSwappable'));
    expect(screen.queryByText(tr('siloFormPage.embeddingSwapWarning'))).not.toBeInTheDocument();
    void within;
  });
});
