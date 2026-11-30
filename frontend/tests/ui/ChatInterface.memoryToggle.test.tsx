import { screen, waitFor } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import ChatInterface from '../../src/components/playground/ChatInterface';
import { apiMock } from './apiMock';
import { renderWithProviders, tr } from './testUtils';

function setup(memoryExcluded = false) {
  apiMock.getAgentChatFilters.mockResolvedValue({ filters: [] } as never);
  apiMock.listAttachedFiles.mockResolvedValue({ files: [] } as never);
  apiMock.listPlaygroundMedia.mockResolvedValue([] as never);
  apiMock.getConversationHistory.mockResolvedValue({ messages: [] } as never);
  apiMock.getConversationWithHistory.mockResolvedValue({
    session_id: 's', messages: [], pending_approval: null, memory_excluded: memoryExcluded,
  } as never);
  apiMock.chatWithAgentStream.mockResolvedValue(undefined as never);
}

const toggleName = () => tr('agentPlayground.enableMemory');

async function send(user: ReturnType<typeof renderWithProviders>['user']) {
  await user.type(
    await screen.findByRole('textbox', { name: tr('agentPlayground.chat.messagePlaceholder', { agent: 'Helper' }) }),
    'hello',
  );
  await user.click(screen.getByRole('button', { name: tr('agentPlayground.chat.sendMessage') }));
  await waitFor(() => expect(apiMock.chatWithAgentStream).toHaveBeenCalled());
  return apiMock.chatWithAgentStream.mock.calls[0][3] as unknown as { excludeFromMemory?: boolean };
}

describe('Playground memory toggle', () => {
  it('is hidden and nothing is sent when the agent cannot use memories', async () => {
    setup();
    const { user } = renderWithProviders(<ChatInterface appId={7} agentId={3} agentName="Helper" />);
    expect(screen.queryByRole('checkbox', { name: toggleName() })).not.toBeInTheDocument();
    expect((await send(user)).excludeFromMemory).toBeUndefined();
  });

  it('starts on and sends exclude=true once switched off, before the first message', async () => {
    setup();
    const { user } = renderWithProviders(<ChatInterface appId={7} agentId={3} agentName="Helper" showMemoryToggle />);
    const toggle = await screen.findByRole('checkbox', { name: toggleName() });
    expect(toggle).toBeChecked();
    await user.click(toggle);
    expect(toggle).not.toBeChecked();
    expect((await send(user)).excludeFromMemory).toBe(true);
  });

  it('sends exclude=false when left on', async () => {
    setup();
    const { user } = renderWithProviders(<ChatInterface appId={7} agentId={3} agentName="Helper" showMemoryToggle />);
    expect((await send(user)).excludeFromMemory).toBe(false);
  });

  it('starts off when the loaded conversation is memory_excluded', async () => {
    setup(true);
    renderWithProviders(<ChatInterface appId={7} agentId={3} agentName="Helper" conversationId={12} showMemoryToggle />);
    await waitFor(() => expect(screen.getByRole('checkbox', { name: toggleName() })).not.toBeChecked());
  });
});
