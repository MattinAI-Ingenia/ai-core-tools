import { screen, waitFor } from '@testing-library/react';
import { Route, Routes } from 'react-router-dom';
import { describe, expect, it } from 'vitest';

import AgentsPage from '../../src/pages/AgentsPage';
import { apiMock } from './apiMock';
import { renderWithProviders, tr } from './testUtils';

function setup(agents: unknown[]) {
  apiMock.getApp.mockResolvedValue({ app_id: 7, name: 'Demo', user_role: 'owner' } as never);
  apiMock.getAgents.mockResolvedValue(agents as never);
  apiMock.getScheduledTasks.mockResolvedValue({ tasks: [] } as never);
  return renderWithProviders(
    <Routes>
      <Route path="/apps/:appId/agents" element={<AgentsPage />} />
    </Routes>,
    { path: '/apps/7/agents' },
  );
}

const WARNING_AGENT = {
  agent_id: 12,
  name: 'Fixer',
  type: 'simple',
  system_prompt: 'p',
  prompt_template: '',
  is_tool: false,
  has_memory: false,
  enable_code_interpreter: false,
  memory_max_messages: 0,
  memory_max_tokens: 0,
  temperature: 0,
  skill_ids: [],
  mcp_config_ids: [],
  created_at: '2026-11-30T10:00:00',
  last_used_date: null,
  request_count: 0,
  service_health: {
    status: 'warning',
    source: 'ai_service',
    message: 'AI service "glm" failed: quota exhausted',
    since: '2026-11-30T10:00:00',
  },
};

const AI_TIP = `${tr('serviceFailure.sourceAiService')}: AI service "glm" failed: quota exhausted`;

const HEALTHY_AGENT = { agent_id: 13, name: 'Calm', type: 'simple', skill_ids: [], mcp_config_ids: [] };

const SILO_HEALTH_AGENT = {
  ...HEALTHY_AGENT,
  agent_id: 14,
  name: 'Graphy',
  silo_health: {
    status: 'warning',
    source: 'silo',
    message: 'LightRAG index inconsistent: graph has 407 entities, 2519 relations, 452 chunks; vector storage holds 0 entity, 0 relation, 0 chunk vectors.',
    since: '2026-12-02T10:00:00',
  },
};

describe('Agents page: silo-health badge', () => {
  it('shows the silo badge on an agent whose linked silo is broken', async () => {
    setup([SILO_HEALTH_AGENT, HEALTHY_AGENT]);
    expect(await screen.findByText('Graphy')).toBeInTheDocument();
    expect(screen.getAllByTitle(`${tr('serviceFailure.sourceKnowledgeBase')}: ${SILO_HEALTH_AGENT.silo_health.message}`).length).toBeGreaterThan(0);
  });

  it('no silo badge for a healthy agent', async () => {
    setup([HEALTHY_AGENT]);
    expect(await screen.findByText('Calm')).toBeInTheDocument();
    expect(screen.queryByText(tr('serviceFailure.badge'))).not.toBeInTheDocument();
  });
});

describe('Agents page: service-failure accent', () => {
  it('the warning agent row gets the red accent and the failure as tooltip', async () => {
    setup([WARNING_AGENT, HEALTHY_AGENT]);
    expect(await screen.findByText('Fixer')).toBeInTheDocument();
    const name = screen.getAllByTitle(AI_TIP)
      .find((el) => el.className.includes('bg-red-600'))!;
    expect(name).toBeInTheDocument();
    const row = name.closest('tr');
    expect(row).not.toBeNull();
    expect(row!.className).toContain('border-l-red-600');
    // The healthy agent keeps the plain row.
    const calmRow = screen.getByText('Calm').closest('tr');
    expect(calmRow!.className).not.toContain('border-l-red-600');
  });

  it('shows the service-failure badge instead of Active for a broken agent', async () => {
    setup([WARNING_AGENT, HEALTHY_AGENT]);
    expect(await screen.findByText(tr('serviceFailure.badge'))).toBeInTheDocument();
    // No green "Active" pill on the broken row (the badge column of that row).
    const row = screen.getAllByTitle(AI_TIP)[0].closest('tr')!;
    expect(row.textContent).not.toContain(tr('agentsPage.active'));
    // The healthy agent still shows Active.
    expect(screen.getByText('Calm').closest('tr')!.textContent).toContain(tr('agentsPage.active'));
  });

  it('separates the failure dot from the agent name', async () => {
    setup([WARNING_AGENT]);
    const dot = (await screen.findAllByTitle(AI_TIP))
      .find((el) => el.className.includes('bg-red-600'))!;
    expect(dot.className).toMatch(/\bml-2\b/);
  });
});
