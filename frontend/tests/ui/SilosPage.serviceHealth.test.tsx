import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { Route, Routes } from 'react-router-dom';
import { describe, expect, it } from 'vitest';

import SilosPage from '../../src/pages/SilosPage';
import { apiMock } from './apiMock';
import { renderWithProviders, tr } from './testUtils';

function setup(silos: unknown[]) {
  apiMock.getApp.mockResolvedValue({ app_id: 7, name: 'Demo', user_role: 'owner' } as never);
  apiMock.getSilos.mockResolvedValue(silos as never);
  return renderWithProviders(
    <Routes>
      <Route path="/apps/:appId/silos" element={<SilosPage />} />
    </Routes>,
    { path: '/apps/7/silos' },
  );
}

const WARNING_SILO = {
  silo_id: 66,
  name: 'Broken docs',
  docs_count: 3,
  health: { status: 'warning', source: 'embedding_service', message: 'key rejected', since: '2026-11-30T10:00:00' },
};

const HEALTHY_SILO = { silo_id: 67, name: 'Fine docs', docs_count: 1, health: { status: 'ok' } };

describe('Silos page: service-failure badge', () => {
  it('shows the amber badge with the failure as tooltip on a warning silo', async () => {
    setup([WARNING_SILO, HEALTHY_SILO]);
    expect(await screen.findByText('Broken docs')).toBeInTheDocument();
    expect(screen.getByTitle('key rejected')).toBeInTheDocument();
    expect(screen.getByText(tr('serviceFailure.badge'))).toBeInTheDocument();
    // The healthy silo shows no badge at all.
    const fineRow = screen.getByText('Fine docs').closest('tr');
    expect(fineRow).not.toBeNull();
    expect(fineRow!.textContent).not.toContain(tr('serviceFailure.badge'));
  });
});
