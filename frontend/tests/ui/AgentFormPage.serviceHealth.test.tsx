import { fireEvent, screen } from '@testing-library/react';
import { Route, Routes } from 'react-router-dom';
import { describe, expect, it } from 'vitest';

import AgentFormPage from '../../src/pages/AgentFormPage';
import { apiMock, resetApiMock } from './apiMock';
import { renderWithProviders, tr } from './testUtils';

const AGENT = {
  agent_id: 5,
  name: 'Fixer',
  type: 'agent',
  system_prompt: 'p',
  prompt_template: '',
  service_id: 1,
  silo_id: 9,
  temperature: 0.7,
  ai_services: [{ service_id: 1, name: 'glm', last_error: 'quota exhausted' }, { service_id: 2, name: 'ok-llm' }],
  silos: [
    { silo_id: 9, name: 'Broken', vector_db_type: 'LIGHTRAG', health: { status: 'warning', source: 'embedding_service', message: 'key revoked' } },
    { silo_id: 10, name: 'Fine', vector_db_type: 'LIGHTRAG', health: { status: 'ok' } },
  ],
  lifecycle_warnings: [],
} as Record<string, unknown>;

async function openConfiguration() {
  resetApiMock();
  apiMock.getApp.mockResolvedValue({ app_id: 7, name: 'Demo', user_role: 'owner' } as never);
  apiMock.getAgent.mockResolvedValue(AGENT as never);
  apiMock.getEmbeddingServices.mockResolvedValue([] as never);
  apiMock.getAgentMCPUsage.mockResolvedValue({ mcp_servers: [] } as never);
  apiMock.getAgentMarketplaceProfile.mockResolvedValue(null as never);
  apiMock.getSilo.mockResolvedValue({ silo_id: 9, vector_db_type: 'LIGHTRAG' } as never);
  apiMock.getScheduledTasks.mockResolvedValue({ tasks: [] } as never);
  renderWithProviders(
    <Routes>
      <Route path="/apps/:appId/agents/:agentId" element={<AgentFormPage />} />
    </Routes>,
    { path: '/apps/7/agents/5' },
  );
  fireEvent.click(await screen.findByText(tr('agentFormPage.tabs.configuration')));
}

const aiSelect = () => screen.getByLabelText(tr('agentFormPage.configuration.aiService'), { exact: false });
const siloSelect = () => screen.getByLabelText(tr('agentFormPage.configuration.knowledgeBase'), { exact: false });

describe('Agent configuration: failing services', () => {
  it('warns above and outlines the selectors of the failing services', async () => {
    await openConfiguration();
    expect(await screen.findByText('quota exhausted')).toBeInTheDocument();
    expect(screen.getByText('key revoked')).toBeInTheDocument();
    expect(screen.getByText(tr('serviceFailure.configWarningTitle', { source: tr('serviceFailure.sourceAiService') }))).toBeInTheDocument();
    expect(screen.getByText(tr('serviceFailure.configWarningTitle', { source: tr('serviceFailure.sourceEmbeddingService') }))).toBeInTheDocument();
    expect(aiSelect()).toHaveAttribute('aria-invalid', 'true');
    expect(siloSelect()).toHaveAttribute('aria-invalid', 'true');
  });

  it('marks failing options with a warning glyph', async () => {
    await openConfiguration();
    await screen.findByText('key revoked');
    expect(screen.getByRole('option', { name: 'Broken ⚠' })).toBeInTheDocument();
    expect(screen.getByRole('option', { name: 'Fine' })).toBeInTheDocument();
    expect(screen.getAllByRole('option', { name: 'glm ⚠' }).length).toBeGreaterThan(0);
  });

  it('picking a healthy silo or service clears its banner and outline', async () => {
    await openConfiguration();
    await screen.findByText('key revoked');
    fireEvent.change(siloSelect(), { target: { value: '10' } });
    fireEvent.change(aiSelect(), { target: { value: '2' } });
    expect(screen.queryByText('key revoked')).not.toBeInTheDocument();
    expect(screen.queryByText('quota exhausted')).not.toBeInTheDocument();
    expect(siloSelect()).toHaveAttribute('aria-invalid', 'false');
    expect(aiSelect()).toHaveAttribute('aria-invalid', 'false');
  });
});
