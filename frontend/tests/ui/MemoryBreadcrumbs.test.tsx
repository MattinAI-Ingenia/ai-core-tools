import { screen } from '@testing-library/react';
import { Route, Routes } from 'react-router-dom';
import { describe, expect, it } from 'vitest';

import { Breadcrumbs } from '../../src/components/header/Breadcrumbs';
import { apiMock } from './apiMock';
import { renderWithProviders, tr } from './testUtils';

const NAVIGATION = {
  appNavigation: [{ path: '/apps/:appId/memories', name: 'Memories' }],
} as never;

function renderAt(path: string) {
  apiMock.getApp.mockResolvedValue({ app_id: 7, name: 'Demo' } as never);
  return renderWithProviders(
    <Routes>
      <Route path="/apps/:appId/*" element={<Breadcrumbs navigationConfig={NAVIGATION} />} />
    </Routes>,
    { path },
  );
}

describe('Memory breadcrumbs', () => {
  it('shows "New" on the new-memory page', async () => {
    renderAt('/apps/7/memories/new');
    expect(await screen.findByText(tr('breadcrumbs.action.new'))).toBeInTheDocument();
  });

  it('shows "Detail" (not "Edit") on a memory page, which a viewer can open too', async () => {
    renderAt('/apps/7/memories/3');
    expect(await screen.findByText(tr('breadcrumbs.action.detail'))).toBeInTheDocument();
    expect(screen.queryByText(tr('breadcrumbs.action.edit'))).not.toBeInTheDocument();
  });
});
