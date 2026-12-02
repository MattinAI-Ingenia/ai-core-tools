import { screen, waitFor } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import ChatInterface from '../../src/components/playground/ChatInterface';
import type { StreamEvent } from '../../src/types/streaming';
import { apiMock } from './apiMock';
import { renderWithProviders, tr } from './testUtils';

const BEFORE = '2026-12-01T10:00:00+00:00';
const AFTER = '2026-12-01T10:00:05Z';
const MEMORY_LINK = '/apps/7/memories/3?tab=facts';

/** Conversation 12 is open; `getConversation` reports `serverStamp` as its last memory change. */
function setup(serverStamp: string | null, done: Record<string, unknown>) {
  apiMock.getAgentChatFilters.mockResolvedValue({ filters: [] } as never);
  apiMock.listAttachedFiles.mockResolvedValue({ files: [] } as never);
  apiMock.listPlaygroundMedia.mockResolvedValue([] as never);
  apiMock.getConversationWithHistory.mockResolvedValue({ session_id: 's', messages: [], pending_approval: null } as never);
  apiMock.getConversation.mockResolvedValue({ conversation_id: 12, memory_updated_at: serverStamp } as never);
  apiMock.chatWithAgentStream.mockImplementation(((
    _appId: number,
    _agentId: number,
    _message: string,
    options: { onEvent: (event: StreamEvent) => void },
  ) => {
    options.onEvent({ type: 'done', data: { response: 'the answer', conversation_id: 12, ...done } });
    return Promise.resolve();
  }) as never);
  return renderWithProviders(
    <ChatInterface appId={7} agentId={3} agentName="Helper" conversationId={12} memoryLink={MEMORY_LINK} />,
  );
}

async function send(user: ReturnType<typeof renderWithProviders>['user']) {
  await user.type(
    await screen.findByRole('textbox', { name: tr('agentPlayground.chat.messagePlaceholder', { agent: 'Helper' }) }),
    'hello',
  );
  await user.click(screen.getByRole('button', { name: tr('agentPlayground.chat.sendMessage') }));
  expect(await screen.findByText('the answer')).toBeInTheDocument();
}

const badge = () => screen.queryByRole('link', { name: tr('agentPlayground.chat.memoryUpdatedLink') });

describe('Playground "memory updated" badge', () => {
  it('appears under the answer and links to the memory once the extraction changed it', async () => {
    const { user } = setup(AFTER, { memory_update: { pending: true, updated_at: BEFORE } });
    await send(user);
    const link = await screen.findByRole('link', { name: tr('agentPlayground.chat.memoryUpdatedLink') });
    expect(link).toHaveAttribute('href', MEMORY_LINK);
    expect(link).toHaveTextContent(tr('agentPlayground.chat.memoryUpdated'));
    expect(apiMock.getConversation).toHaveBeenCalledWith(12);
  });

  it('also appears for the first change of a conversation (no previous stamp)', async () => {
    const { user } = setup(AFTER, { memory_update: { pending: true, updated_at: null } });
    await send(user);
    expect(await screen.findByRole('link', { name: tr('agentPlayground.chat.memoryUpdatedLink') })).toBeInTheDocument();
  });

  it('stays hidden while the memory did not change', async () => {
    const { user } = setup(BEFORE, { memory_update: { pending: true, updated_at: BEFORE } });
    await send(user);
    await waitFor(() => expect(apiMock.getConversation).toHaveBeenCalledWith(12));
    expect(badge()).not.toBeInTheDocument();
  });

  it('never asks when the turn scheduled no extraction', async () => {
    const { user } = setup(AFTER, {});
    await send(user);
    expect(apiMock.getConversation).not.toHaveBeenCalled();
    expect(badge()).not.toBeInTheDocument();
  });
});
