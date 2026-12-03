import { fireEvent, screen, waitFor } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import { useServiceConnectionTest } from '../../src/components/services/useServiceConnectionTest';
import { renderWithProviders, tr } from './testUtils';

function Harness({ onTested }: { onTested: () => void }) {
  const { testAction, modal } = useServiceConnectionTest('AI', onTested);
  const action = testAction(1, 'glm', async () => ({ status: 'success', message: 'ok' }));
  return (
    <>
      <button onClick={action.onClick}>run</button>
      {modal}
    </>
  );
}

describe('useServiceConnectionTest', () => {
  it('refreshes the list once, when the result dialog is closed after a test', async () => {
    const onTested = vi.fn();
    renderWithProviders(<Harness onTested={onTested} />);
    fireEvent.click(screen.getByText('run'));
    const close = await screen.findByRole('button', { name: new RegExp(tr('connectionTestResult.close'), 'i') });
    expect(onTested).not.toHaveBeenCalled();
    await waitFor(() => expect(close).toBeEnabled());
    fireEvent.click(close);
    await waitFor(() => expect(onTested).toHaveBeenCalledTimes(1));
  });
});
