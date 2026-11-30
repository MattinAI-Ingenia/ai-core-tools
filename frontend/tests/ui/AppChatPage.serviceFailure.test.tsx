import { screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';

import i18n from '../../src/i18n';
import { setupChatApi } from './apiMock';
import { composer, renderAppChat, sendButton, tr, waitForChat } from './testUtils';

const SILO_FAILURE = {
  message: 'Embedding service "bge-m3" failed: dead key',
  code: 'SILO_SERVICE_FAILED',
  service_name: 'bge-m3',
  app_id: 7,
  target_id: 66,
};

describe('Chat: a service fails structurally', () => {
  it('the red message shows the backend cause and the contact line (owner sees the repair link)', async () => {
    const stream = setupChatApi({ role: 'owner' });
    const { user } = renderAppChat();
    await waitForChat();
    await waitFor(() => expect(composer()).toBeEnabled());
    await user.type(composer(), 'hello');
    await user.click(sendButton());
    await waitFor(() => expect(stream.turns).toHaveLength(1));

    stream.turns[0].emit({ type: 'error', data: SILO_FAILURE } as never);
    stream.turns[0].close();

    const alert = (await screen.findByRole('alert')).parentElement as HTMLElement;
    // The message renders as one composed text node: "<cause> — <contact line>".
    expect(within(alert).getByText(
      (content) => content.includes(SILO_FAILURE.message) && content.includes(tr('serviceFailure.contactIt')),
    )).toBeInTheDocument();
    // The repair link only exists for ADMINISTRATOR+ (owner is above it).
    expect(within(alert).getByRole('link', { name: tr('serviceFailure.repairLink') }))
      .toHaveAttribute('href', '/apps/7/silos/66');
  });

  it('a viewer gets the same red message without any repair link', async () => {
    const stream = setupChatApi({ role: 'viewer' });
    const { user } = renderAppChat();
    await waitForChat();
    await waitFor(() => expect(composer()).toBeEnabled());
    await user.type(composer(), 'hello');
    await user.click(sendButton());
    await waitFor(() => expect(stream.turns).toHaveLength(1));

    stream.turns[0].emit({ type: 'error', data: SILO_FAILURE } as never);
    stream.turns[0].close();

    const alert = (await screen.findByRole('alert')).parentElement as HTMLElement;
    // The message renders as one composed text node: "<cause> — <contact line>".
    expect(within(alert).getByText(
      (content) => content.includes(SILO_FAILURE.message) && content.includes(tr('serviceFailure.contactIt')),
    )).toBeInTheDocument();
    expect(within(alert).queryByRole('link')).not.toBeInTheDocument();
  });

  it('an agent failure links to the agent settings', async () => {
    const stream = setupChatApi({ role: 'owner' });
    const { user } = renderAppChat();
    await waitForChat();
    await waitFor(() => expect(composer()).toBeEnabled());
    await user.type(composer(), 'hello');
    await user.click(sendButton());
    await waitFor(() => expect(stream.turns).toHaveLength(1));

    stream.turns[0].emit({ type: 'error', data: {
      message: 'AI service "glm" failed: quota exhausted',
      code: 'AGENT_SERVICE_FAILED',
      service_name: 'glm',
      app_id: 7,
      target_id: 12,
    } } as never);
    stream.turns[0].close();

    const alert = (await screen.findByRole('alert')).parentElement as HTMLElement;
    expect(within(alert).getByRole('link', { name: tr('serviceFailure.repairLink') }))
      .toHaveAttribute('href', '/apps/7/agents/12');
  });

  it('a transient failure keeps the plain backend message (no new UI)', async () => {
    const stream = setupChatApi({ role: 'owner' });
    const { user } = renderAppChat();
    await waitForChat();
    await waitFor(() => expect(composer()).toBeEnabled());
    await user.type(composer(), 'hello');
    await user.click(sendButton());
    await waitFor(() => expect(stream.turns).toHaveLength(1));

    stream.turns[0].emit({ type: 'error', data: { message: 'connection reset by provider' } } as never);
    stream.turns[0].close();

    expect(await screen.findByText('connection reset by provider')).toBeInTheDocument();
    expect(screen.queryByText(tr('serviceFailure.contactIt'))).not.toBeInTheDocument();
    expect(screen.queryByRole('link', { name: tr('serviceFailure.repairLink') })).not.toBeInTheDocument();
  });
});

// Keep the import used even if future edits drop the direct i18n usage above.
void i18n;
