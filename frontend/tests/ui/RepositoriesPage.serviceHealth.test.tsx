import { screen, waitFor } from '@testing-library/react';
import { Route, Routes } from 'react-router-dom';
import { describe, expect, it } from 'vitest';

import RepositoriesPage from '../../src/pages/RepositoriesPage';
import { apiMock } from './apiMock';
import { renderWithProviders, tr } from './testUtils';

function setup(repositories: unknown[]) {
  apiMock.getApp.mockResolvedValue({ app_id: 7, name: 'Demo', user_role: 'owner' } as never);
  apiMock.getRepositories.mockResolvedValue(repositories as never);
  return renderWithProviders(
    <Routes>
      <Route path="/apps/:appId/repositories" element={<RepositoriesPage />} />
    </Routes>,
    { path: '/apps/7/repositories' },
  );
}

const WARNING_REPO = {
  repository_id: 5,
  name: 'Broken repo',
  resource_count: 2,
  created_at: '2026-11-30T10:00:00',
  silo_health: { status: 'warning', source: 'silo', message: 'Vector rebuild failed', since: '2026-11-30T10:00:00' },
};

const HEALTHY_REPO = { repository_id: 6, name: 'Fine repo', resource_count: 1, silo_health: { status: 'ok' } };

describe('Repositories page: silo service-failure badge', () => {
  it('shows the amber badge with the failure as tooltip on a repo whose silo is unhealthy', async () => {
    setup([WARNING_REPO, HEALTHY_REPO]);
    expect(await screen.findByText('Broken repo')).toBeInTheDocument();
    expect(screen.getByTitle(/Vector rebuild failed/)).toBeInTheDocument();
    expect(screen.getByText(tr('serviceFailure.badge'))).toBeInTheDocument();
    const fineRow = screen.getByText('Fine repo').closest('tr');
    expect(fineRow).not.toBeNull();
    expect(fineRow!.textContent).not.toContain(tr('serviceFailure.badge'));
  });
});
