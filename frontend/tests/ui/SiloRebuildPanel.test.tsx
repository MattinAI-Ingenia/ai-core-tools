import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';

vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }));

import { toast } from 'sonner';

import SiloRebuildPanel from '../../src/components/silo/SiloRebuildPanel';
import { apiMock } from './apiMock';
import { renderWithProviders, tr } from './testUtils';

const toastSuccessSpy = vi.mocked(toast.success);

const ESTIMATE = {
  entities: 12,
  relationships: 30,
  chunks: 400,
  estimated_tokens: 211_000,
  estimated_seconds: 45,
  estimated_cost_usd: 0.0042,
};

function setup(role: string, status: unknown = { running: false, progress: null, error: null }) {
  apiMock.getApp.mockResolvedValue({ app_id: 7, name: 'Demo', user_role: role } as never);
  apiMock.getLightragRebuildEstimate.mockResolvedValue(ESTIMATE as never);
  apiMock.getLightragRebuildStatus.mockResolvedValue(status as never);
  apiMock.startLightragRebuild.mockResolvedValue({ already_running: false } as never);
  const onComplete = vi.fn();
  const view = renderWithProviders(
    <SiloRebuildPanel appId={7} siloId={66} onComplete={onComplete} />,
  );
  return { onComplete, user: view.user, container: view.container };
}

describe('Silo vector rebuild panel', () => {
  it('an administrator sees the estimate and an enabled start button', async () => {
    setup('administrator');
    expect(await screen.findByText(tr('siloRebuild.title'))).toBeInTheDocument();
    expect(await screen.findByText('12')).toBeInTheDocument();
    expect(screen.getByText('400')).toBeInTheDocument();
    expect(screen.getByText('211,000')).toBeInTheDocument();
    expect(screen.getByText('~45 s')).toBeInTheDocument();
    expect(screen.getByText('$0.0042')).toBeInTheDocument();
    const button = screen.getByRole('button', { name: tr('siloRebuild.startButton') });
    expect(button).toBeEnabled();
  });

  it('reopening the panel while a rebuild runs shows the progress and does not recompute the estimate', async () => {
    setup('administrator', { running: true, progress: { stage: 'entities', done: 1, total: 12 }, error: null });
    expect(await screen.findByText(tr('siloRebuild.running'))).toBeInTheDocument();
    expect(apiMock.getLightragRebuildEstimate).not.toHaveBeenCalled();
    expect(screen.queryByText(tr('siloRebuild.tokens'))).not.toBeInTheDocument();
  });

  it('a resumed rebuild that finishes then shows the estimate', async () => {
    setup('administrator', { running: true, progress: { stage: 'entities', done: 1, total: 12 }, error: null });
    await screen.findByText(tr('siloRebuild.running'));
    apiMock.getLightragRebuildStatus.mockResolvedValue({ running: false, progress: null, error: null } as never);
    expect(await screen.findByText('211,000', {}, { timeout: 6000 })).toBeInTheDocument();
    expect(apiMock.getLightragRebuildEstimate).toHaveBeenCalledTimes(1);
  });

  it('a viewer or editor sees nothing at all', async () => {
    const { container } = setup('viewer');
    await waitFor(() => expect(apiMock.getApp).toHaveBeenCalled());
    // The panel renders nothing (the location probe of the harness stays).
    expect(screen.queryByText(tr('siloRebuild.title'))).not.toBeInTheDocument();
    expect(apiMock.getLightragRebuildEstimate).not.toHaveBeenCalled();
    expect(apiMock.getLightragRebuildStatus).not.toHaveBeenCalled();
    void container;
  });

  it('starting asks for confirmation, then shows the running progress', async () => {
    apiMock.getApp.mockResolvedValue({ app_id: 7, name: 'Demo', user_role: 'owner' } as never);
    apiMock.getLightragRebuildEstimate.mockResolvedValue(ESTIMATE as never);
    apiMock.startLightragRebuild.mockResolvedValue({ already_running: false } as never);
    apiMock.getLightragRebuildStatus
      .mockResolvedValueOnce({ running: false, progress: null, error: null } as never)
      .mockResolvedValue({ running: true, progress: { stage: 'entities', done: 1, total: 12 }, error: null } as never);
    renderWithProviders(<SiloRebuildPanel appId={7} siloId={66} onComplete={vi.fn()} />);
    await screen.findByText(tr('siloRebuild.title'));
    await userEvent.click(screen.getByRole('button', { name: tr('siloRebuild.startButton') }));

    // The confirm dialog appears before anything is sent.
    expect(screen.getByText(tr('siloRebuild.confirmTitle'))).toBeInTheDocument();
    expect(apiMock.startLightragRebuild).not.toHaveBeenCalled();

    await userEvent.click(await screen.findByRole('button', { name: tr('confirm') }));
    await waitFor(() => expect(apiMock.startLightragRebuild).toHaveBeenCalledWith(7, 66));

    // Once running, the progress shows up (an immediate status read right after the start).
    await waitFor(() => expect(apiMock.getLightragRebuildStatus).toHaveBeenCalledTimes(2));
    expect(await screen.findByText(tr('siloRebuild.running'))).toBeInTheDocument();

    // done/total are LightRAG batch numbers (batch_size=500), not item counts: the
    // label must say so, or "1/1 entities" reads as if the silo had one entity.
    // The progress arrives on the 2 s poll tick, not with the running flag.
    expect(await screen.findByText('Entities: batch 1 of 12', {}, { timeout: 3000 })).toBeInTheDocument();
  });

  it('when the rebuild finishes the panel clears the warning via onComplete', async () => {
    apiMock.getApp.mockResolvedValue({ app_id: 7, name: 'Demo', user_role: 'owner' } as never);
    apiMock.getLightragRebuildEstimate.mockResolvedValue(ESTIMATE as never);
    apiMock.startLightragRebuild.mockResolvedValue({ already_running: false } as never);
    apiMock.getLightragRebuildStatus
      .mockResolvedValueOnce({ running: false, progress: null, error: null } as never)
      .mockResolvedValueOnce({ running: true, progress: { stage: 'entities', done: 1, total: 12 }, error: null } as never)
      .mockResolvedValue({ running: false, progress: null, error: null } as never);
    const onComplete = vi.fn();
    renderWithProviders(
      <SiloRebuildPanel appId={7} siloId={66} onComplete={onComplete} />,
    );
    await screen.findByText(tr('siloRebuild.title'));
    await userEvent.click(screen.getByRole('button', { name: tr('siloRebuild.startButton') }));
    await userEvent.click(await screen.findByRole('button', { name: tr('confirm') }));

    // The settling poll ticks every 2 s.
    await waitFor(() => expect(onComplete).toHaveBeenCalled(), { timeout: 4000 });
    expect(await screen.findByText(tr('siloRebuild.done'))).toBeInTheDocument();
    // A success toast confirms the completion, top-right like the user asked.
    expect(toastSuccessSpy).toHaveBeenCalledWith(tr('siloRebuild.done'), { position: 'top-right' });
  });
});


describe('Silo vector rebuild panel: retry after a failed rebuild', () => {
  it('a second run clears the previous failure while running and shows the success note', async () => {
    apiMock.getApp.mockResolvedValue({ app_id: 7, name: 'Demo', user_role: 'owner' } as never);
    apiMock.getLightragRebuildEstimate.mockResolvedValue(ESTIMATE as never);
    apiMock.startLightragRebuild.mockResolvedValue({ already_running: false } as never);
    apiMock.getLightragRebuildStatus
      .mockResolvedValueOnce({ running: false, progress: null, error: null } as never)   // initial
      .mockResolvedValueOnce({ running: false, progress: null, error: 'Vector rebuild failed: boom' } as never) // settle 1
      .mockResolvedValueOnce({ running: true, progress: { stage: 'entities', done: 1, total: 12 }, error: null } as never) // start 2
      .mockResolvedValue({ running: false, progress: null, error: null } as never);      // settle 2

    renderWithProviders(<SiloRebuildPanel appId={7} siloId={66} onComplete={vi.fn()} />);
    await screen.findByText(tr('siloRebuild.title'));

    // First run: fails, the error is shown.
    await userEvent.click(screen.getByRole('button', { name: tr('siloRebuild.startButton') }));
    await userEvent.click(await screen.findByRole('button', { name: tr('confirm') }));
    expect(await screen.findByText('Vector rebuild failed: boom')).toBeInTheDocument();

    // Second run: the old error disappears while it runs.
    await userEvent.click(screen.getByRole('button', { name: tr('siloRebuild.startButton') }));
    await userEvent.click(await screen.findByRole('button', { name: tr('confirm') }));
    await screen.findByText(tr('siloRebuild.running'));
    expect(screen.queryByText('Vector rebuild failed: boom')).not.toBeInTheDocument();

    // The second run succeeds.
    await waitFor(() => expect(screen.getByText(tr('siloRebuild.done'))).toBeInTheDocument(), { timeout: 4000 });
  });
});

describe('Silo vector rebuild panel: polling edge cases', () => {
  const ownerMocks = () => {
    apiMock.getApp.mockResolvedValue({ app_id: 7, name: 'Demo', user_role: 'owner' } as never);
    apiMock.getLightragRebuildEstimate.mockResolvedValue(ESTIMATE as never);
    apiMock.startLightragRebuild.mockResolvedValue({ already_running: false } as never);
  };

  it('a failed status read right after the start does not claim the start failed', async () => {
    ownerMocks();
    apiMock.getLightragRebuildStatus
      .mockResolvedValueOnce({ running: false, progress: null, error: null } as never)  // initial
      .mockRejectedValueOnce(new Error('network blip'))                                  // immediate read
      .mockResolvedValue({ running: false, progress: null, error: null } as never);      // polls settle
    const onComplete = vi.fn();
    renderWithProviders(<SiloRebuildPanel appId={7} siloId={66} onComplete={onComplete} />);
    await screen.findByText(tr('siloRebuild.title'));
    await userEvent.click(screen.getByRole('button', { name: tr('siloRebuild.startButton') }));
    await userEvent.click(await screen.findByRole('button', { name: tr('confirm') }));

    await waitFor(() => expect(onComplete).toHaveBeenCalled(), { timeout: 4000 });
    expect(await screen.findByText(tr('siloRebuild.done'))).toBeInTheDocument();
    expect(screen.queryByText(tr('siloRebuild.startFailed'))).not.toBeInTheDocument();
  });

  it('two overlapping poll ticks settle only once (one toast, one onComplete)', async () => {
    ownerMocks();
    apiMock.getLightragRebuildStatus
      .mockResolvedValueOnce({ running: false, progress: null, error: null } as never)   // initial
      .mockResolvedValueOnce({ running: true, progress: null, error: null } as never)    // immediate read
      .mockImplementationOnce(() => new Promise((resolve) => setTimeout(                  // tick 1: slow
        () => resolve({ running: false, progress: null, error: null }), 4200,
      )))
      .mockResolvedValue({ running: false, progress: null, error: null } as never);       // tick 2: fast
    const onComplete = vi.fn();
    renderWithProviders(<SiloRebuildPanel appId={7} siloId={66} onComplete={onComplete} />);
    await screen.findByText(tr('siloRebuild.title'));
    await userEvent.click(screen.getByRole('button', { name: tr('siloRebuild.startButton') }));
    await userEvent.click(await screen.findByRole('button', { name: tr('confirm') }));

    // The fast tick settles; the slow tick's late response must not settle again.
    await waitFor(() => expect(onComplete).toHaveBeenCalled(), { timeout: 5000 });
    await new Promise((resolve) => setTimeout(resolve, 2200));
    expect(onComplete).toHaveBeenCalledTimes(1);
    expect(toastSuccessSpy).toHaveBeenCalledTimes(1);
  });

  it('persistent status failures say so instead of pretending the rebuild runs', async () => {
    ownerMocks();
    apiMock.getLightragRebuildStatus
      .mockResolvedValueOnce({ running: false, progress: null, error: null } as never)   // initial
      .mockResolvedValueOnce({ running: true, progress: null, error: null } as never)    // immediate read
      .mockRejectedValue(new Error('silo deleted meanwhile'));                            // every poll
    renderWithProviders(<SiloRebuildPanel appId={7} siloId={66} onComplete={vi.fn()} />);
    await screen.findByText(tr('siloRebuild.title'));
    await userEvent.click(screen.getByRole('button', { name: tr('siloRebuild.startButton') }));
    await userEvent.click(await screen.findByRole('button', { name: tr('confirm') }));

    expect(await screen.findByText(tr('siloRebuild.statusUnavailable'), {}, { timeout: 9000 })).toBeInTheDocument();
    expect(screen.getByText(tr('siloRebuild.running'))).toBeInTheDocument();
  });
});
