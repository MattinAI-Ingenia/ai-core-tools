import { screen } from '@testing-library/react';
import { Route, Routes } from 'react-router-dom';
import { describe, expect, it, beforeEach, vi } from 'vitest';

import SiloFormPage from '../../src/pages/SiloFormPage';
import { apiMock, resetApiMock } from './apiMock';
import { renderWithProviders, tr } from './testUtils';

const SILO_BASE = {
  silo_id: 37,
  app_id: 1,
  name: 'Docs',
  description: null,
  type: 'REPO',
  docs_count: 3,
  vector_db_type: 'LIGHTRAG',
  embedding_service_id: 2,
  extract_service_id: null,
  keywords_service_id: null,
  lifecycle_warnings: [],
  health: {
    status: 'warning',
    source: 'silo',
    message: 'LightRAG index inconsistent: graph has 407 entities, 2519 relations, 452 chunks; vector storage holds 0 entity, 0 relation, 0 chunk vectors.',
    since: '2026-12-02T10:00:00',
  },
  vector_state: null,
  vector_counts: null,
} as Record<string, unknown>;

function setup(silo: Record<string, unknown>) {
  resetApiMock();
  apiMock.getApp.mockResolvedValue({ app_id: 7, name: 'Demo', user_role: 'owner' } as never);
  apiMock.getSilo.mockResolvedValue(silo as never);
  apiMock.getOutputParsers.mockResolvedValue([] as never);
  apiMock.getEmbeddingServices.mockResolvedValue([
    { service_id: 2, name: 'bge-m3', provider: 'custom' },
  ] as never);
  apiMock.getSiloOptions.mockResolvedValue({
    vector_db_options: [{ code: 'LIGHTRAG', label: 'LightRAG' }],
  } as never);
  return renderWithProviders(
    <Routes>
      <Route path="/apps/:appId/silos/:siloId/edit" element={<SiloFormPage />} />
    </Routes>,
    { path: '/apps/7/silos/37/edit' },
  );
}

describe('Silo detail: vector-mismatch banner', () => {
  beforeEach(() => {
    resetApiMock();
    vi.clearAllMocks();
  });

  it('shows the localized mismatch banner with the counts', async () => {
    setup({
      ...SILO_BASE,
      vector_state: 'missing',
      vector_counts: {
        expected: { entities: 407, relations: 2519, chunks: 452 },
        actual: { entities: 0, relations: 0, chunks: 0 },
      },
    });
    expect(await screen.findByText(tr('siloFormPage.vectorStateMissingTitle'))).toBeInTheDocument();
    const body = screen.getByText((_, el) =>
      el?.textContent?.startsWith(tr('siloFormPage.vectorStateMissingBody').split('{{')[0]),
    );
    expect(body.textContent).toContain('407');
    expect(body.textContent).toContain('452');
    // The raw backend message is not duplicated: the localized banner replaces it.
    expect(screen.queryByText(SILO_BASE.health.message as string)).not.toBeInTheDocument();
  });

  it('shows no banner on a healthy silo', async () => {
    setup({ ...SILO_BASE, health: { status: 'ok' } });
    await screen.findByText(tr('siloFormPage.title.edit'));
    expect(screen.queryByText(tr('siloFormPage.vectorStateMissingTitle'))).not.toBeInTheDocument();
  });

  it('shows both warnings when the embedding service failed AND the vectors are missing', async () => {
    setup({
      ...SILO_BASE,
      health: { status: 'warning', source: 'embedding_service', message: 'insufficient_quota', since: '2026-12-02T10:00:00' },
      vector_state: 'missing',
      vector_counts: {
        expected: { entities: 407, relations: 2519, chunks: 452 },
        actual: { entities: 0, relations: 0, chunks: 0 },
      },
    });
    expect(await screen.findByText(tr('siloFormPage.vectorStateMissingTitle'))).toBeInTheDocument();
    expect(screen.getByText(tr('serviceFailure.badge'))).toBeInTheDocument();
    expect(screen.getByText('insufficient_quota')).toBeInTheDocument();
  });

  it('keeps the generic service-failure alert for non-vector silo errors', async () => {
    setup({
      ...SILO_BASE,
      health: { status: 'warning', source: 'silo', message: 'Embedding call failed: 500', since: '2026-12-02T10:00:00' },
    });
    expect(await screen.findByText(tr('serviceFailure.badge'))).toBeInTheDocument();
    expect(screen.getByText('Embedding call failed: 500')).toBeInTheDocument();
    expect(screen.queryByText(tr('siloFormPage.vectorStateMissingTitle'))).not.toBeInTheDocument();
  });
});
