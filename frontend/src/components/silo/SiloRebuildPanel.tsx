import { useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { toast } from 'sonner';

import { apiService, type LightragRebuildEstimate, type LightragRebuildStatus } from '../../services/api';
import { useAppRole } from '../../hooks/useAppRole';
import { AppRole } from '../../types/roles';
import { useConfirm } from '../../contexts/ConfirmContext';
import { errorMessage } from '../../constants/messages';
import Alert from '../ui/Alert';
import ButtonApp from '../ui/ButtonApp';
import { LoadingState } from '../ui/LoadingState';

const PROGRESS_POLL_MS = 2000;

export interface SiloRebuildPanelProps {
  readonly appId: number;
  readonly siloId: number;
  /** Called when the rebuild finishes, so the page refetches the silo and its health badge. */
  readonly onComplete: () => void;
}

function formatDuration(seconds: number, t: (key: string, options?: Record<string, unknown>) => string): string {
  if (seconds >= 60) {
    const minutes = Math.max(1, Math.round(seconds / 60));
    return t('siloRebuild.minutes', { count: minutes });
  }
  return t('siloRebuild.seconds', { count: seconds });
}

function formatCost(cost: number): string {
  return cost < 0.01 ? `$${cost.toFixed(4)}` : `$${cost.toFixed(2)}`;
}

/**
 * "Regenerate vectors" panel of a LightRAG silo (service-failure warnings repair path).
 * Shows a token/time/cost estimate, starts the rebuild behind a confirmation, and tracks
 * its progress by polling. Only visible to ADMINISTRATOR+ (the endpoints behind it are too).
 */
function SiloRebuildPanel({ appId, siloId, onComplete }: SiloRebuildPanelProps) {
  const { t } = useTranslation('common');
  const { hasMinRole } = useAppRole(String(appId));
  const confirm = useConfirm();
  const canRepair = hasMinRole(AppRole.ADMINISTRATOR);

  const [estimate, setEstimate] = useState<LightragRebuildEstimate | null>(null);
  const [estimateError, setEstimateError] = useState(false);
  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState<LightragRebuildStatus['progress']>(null);
  const [starting, setStarting] = useState(false);
  const [startError, setStartError] = useState<string | null>(null);
  const [finishedError, setFinishedError] = useState<string | null>(null);
  const [finished, setFinished] = useState(false);

  const startedRef = useRef(false);
  const onCompleteRef = useRef(onComplete);
  onCompleteRef.current = onComplete;

  // Status first (a rebuild may already be running), estimate right after (cheap, cached in the panel).
  useEffect(() => {
    if (!canRepair) return;
    let cancelled = false;
    void (async () => {
      try {
        const status = await apiService.getLightragRebuildStatus(appId, siloId);
        if (cancelled) return;
        if (status.running) {
          startedRef.current = true;
          setRunning(true);
          setProgress(status.progress);
        }
      } catch {
        // The panel still renders; the start attempt surfaces the failure if the user tries.
      }
      try {
        const data = await apiService.getLightragRebuildEstimate(appId, siloId);
        if (!cancelled) setEstimate(data);
      } catch {
        if (!cancelled) setEstimateError(true);
      }
    })();
    return () => { cancelled = true; };
  }, [appId, siloId, canRepair]);

  // While a rebuild runs, poll its progress every 2 s and settle when it stops.
  useEffect(() => {
    if (!running) return;
    const id = window.setInterval(() => {
      void (async () => {
        try {
          const status = await apiService.getLightragRebuildStatus(appId, siloId);
          setProgress(status.progress);
          if (!status.running) {
            setRunning(false);
            setFinished(true);
            if (status.error) setFinishedError(status.error);
            else toast.success(t('siloRebuild.done'), { position: 'top-right' });
            onCompleteRef.current();
          }
        } catch {
          // Transient polling failure: keep waiting for the next tick.
        }
      })();
    }, PROGRESS_POLL_MS);
    return () => window.clearInterval(id);
  }, [running, appId, siloId]);

  if (!canRepair) return null;

  async function handleStart() {
    const ok = await confirm({
      title: t('siloRebuild.confirmTitle'),
      message: t('siloRebuild.confirmMessage'),
      variant: 'danger',
      confirmLabel: t('confirm'),
      cancelLabel: t('cancel'),
    });
    if (!ok) return;
    setStartError(null);
    setFinished(false);
    setFinishedError(null);
    setStarting(true);
    try {
      await apiService.startLightragRebuild(appId, siloId);
      startedRef.current = true;
      setRunning(true);
      // An immediate status read settles fast finishes without waiting for the first tick.
      const status = await apiService.getLightragRebuildStatus(appId, siloId);
      if (!status.running) {
        setRunning(false);
        setFinished(true);
        if (status.error) setFinishedError(status.error);
        else toast.success(t('siloRebuild.done'), { position: 'top-right' });
        onCompleteRef.current();
      }
    } catch (err) {
      setStartError(errorMessage(err, t('siloRebuild.startFailed')));
    } finally {
      setStarting(false);
    }
  }

  const stageLabel = (stage: string): string => t(`siloRebuild.stage_${stage}`);

  return (
    <section aria-labelledby="silo-rebuild-title" className="border border-line dark:border-line-dark rounded-lg p-4">
      <h3 id="silo-rebuild-title" className="text-base font-semibold text-fg dark:text-fg-dark">
        {t('siloRebuild.title')}
      </h3>
      <p className="text-sm text-fg-secondary dark:text-fg-secondary-dark mt-1">
        {t('siloRebuild.description')}
      </p>

      {estimateError ? (
        <Alert type="error" message={t('siloRebuild.estimateFailed')} className="mt-3" />
      ) : estimate ? (
        <dl className="mt-3 grid grid-cols-2 sm:grid-cols-3 gap-2 text-sm">
          <div>
            <dt className="text-fg-secondary dark:text-fg-secondary-dark">{t('siloRebuild.entities')}</dt>
            <dd className="font-medium text-fg dark:text-fg-dark">{estimate.entities.toLocaleString()}</dd>
          </div>
          <div>
            <dt className="text-fg-secondary dark:text-fg-secondary-dark">{t('siloRebuild.relationships')}</dt>
            <dd className="font-medium text-fg dark:text-fg-dark">{estimate.relationships.toLocaleString()}</dd>
          </div>
          <div>
            <dt className="text-fg-secondary dark:text-fg-secondary-dark">{t('siloRebuild.chunks')}</dt>
            <dd className="font-medium text-fg dark:text-fg-dark">{estimate.chunks.toLocaleString()}</dd>
          </div>
          <div>
            <dt className="text-fg-secondary dark:text-fg-secondary-dark">{t('siloRebuild.tokens')}</dt>
            <dd className="font-medium text-fg dark:text-fg-dark">{estimate.estimated_tokens.toLocaleString()}</dd>
          </div>
          <div>
            <dt className="text-fg-secondary dark:text-fg-secondary-dark">{t('siloRebuild.time')}</dt>
            <dd className="font-medium text-fg dark:text-fg-dark">
              {formatDuration(estimate.estimated_seconds, t)}
            </dd>
          </div>
          <div>
            <dt className="text-fg-secondary dark:text-fg-secondary-dark">{t('siloRebuild.cost')}</dt>
            <dd className="font-medium text-fg dark:text-fg-dark">
              {estimate.estimated_cost_usd === null ? t('siloRebuild.costUnknown') : formatCost(estimate.estimated_cost_usd)}
            </dd>
          </div>
        </dl>
      ) : (
        <LoadingState variant="section" className="mt-3" />
      )}

      {running ? (
        <div className="mt-4">
          <p className="text-sm font-medium text-fg dark:text-fg-dark">{t('siloRebuild.running')}</p>
          {progress && (
            <div className="mt-1">
              <div
                role="progressbar"
                aria-valuemin={0}
                aria-valuemax={progress.total}
                aria-valuenow={progress.done}
                className="h-2 w-full bg-surface-tint dark:bg-surface-tint-dark rounded-full overflow-hidden"
              >
                <div
                  className="h-full bg-bronze dark:bg-bronze-dark"
                  style={{ width: `${progress.total > 0 ? Math.min(100, (progress.done / progress.total) * 100) : 0}%` }}
                />
              </div>
              <p className="text-xs text-fg-secondary dark:text-fg-secondary-dark mt-1">
                {t('siloRebuild.progress', {
                  stage: stageLabel(progress.stage),
                  done: progress.done.toLocaleString(),
                  total: progress.total.toLocaleString(),
                })}
              </p>
            </div>
          )}
        </div>
      ) : (
        <div className="mt-4">
          <ButtonApp label={t('siloRebuild.startButton')} onClick={handleStart} loading={starting} />
        </div>
      )}

      {startError && <Alert type="error" message={startError} className="mt-3" />}
      {finishedError && <Alert type="error" message={finishedError} className="mt-3" />}
      {finished && !finishedError && <Alert type="success" message={t('siloRebuild.done')} className="mt-3" />}
    </section>
  );
}

export default SiloRebuildPanel;
