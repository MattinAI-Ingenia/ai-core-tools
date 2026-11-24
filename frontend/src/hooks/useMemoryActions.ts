import { useCallback } from 'react';
import { useTranslation } from 'react-i18next';
import { apiService, ApiError } from '../services/api';
import { useConfirm } from '../contexts/ConfirmContext';
import { useApiMutation } from './useApiMutation';
import { errorMessage } from '../constants/messages';

const PURGE_INCOMPLETE_STATUS = 503;

/** `done` = the backend finished; `failed` = it did not (state may have changed: refresh); `cancelled` = user said no. */
export type MemoryActionResult = 'done' | 'failed' | 'cancelled';

export interface MemoryActionTarget {
  readonly memory_id: number;
  readonly name: string;
}

export interface MemoryActions {
  readonly deleteMemory: (memory: MemoryActionTarget) => Promise<MemoryActionResult>;
  readonly resetMemory: (memory: MemoryActionTarget) => Promise<MemoryActionResult>;
}

/** Delete / reset a memory behind a confirmation. A 503 means the purge did not finish and is explained as such. */
export function useMemoryActions(appId: string | undefined): MemoryActions {
  const { t } = useTranslation('common');
  const confirm = useConfirm();
  const mutate = useApiMutation();

  const purgeAwareError = useCallback(
    (err: unknown, incompleteKey: string, fallbackKey: string): string =>
      err instanceof ApiError && err.status === PURGE_INCOMPLETE_STATUS
        ? t(incompleteKey)
        : errorMessage(err, t(fallbackKey)),
    [t],
  );

  const deleteMemory = useCallback(
    async (memory: MemoryActionTarget): Promise<MemoryActionResult> => {
      if (!appId) return 'cancelled';
      const ok = await confirm({
        title: t('memoriesPage.confirmDeleteTitle'),
        message: t('memoriesPage.confirmDeleteMessage', { name: memory.name }),
        variant: 'danger',
        confirmLabel: t('delete'),
      });
      if (!ok) return 'cancelled';

      const result = await mutate(
        // 404 = already gone: same outcome as deleting it.
        () => apiService.deleteMemory(Number.parseInt(appId), memory.memory_id).catch((err: unknown) => {
          if (err instanceof ApiError && err.status === 404) return null;
          throw err;
        }),
        {
          loading: t('memoriesPage.deleting'),
          success: t('memoriesPage.deleted'),
          error: (err) => purgeAwareError(err, 'memoriesPage.deletePartial', 'memoriesPage.deleteFailed'),
        },
      );
      return result === undefined ? 'failed' : 'done';
    },
    [appId, confirm, mutate, purgeAwareError, t],
  );

  const resetMemory = useCallback(
    async (memory: MemoryActionTarget): Promise<MemoryActionResult> => {
      if (!appId) return 'cancelled';
      const ok = await confirm({
        title: t('memoriesPage.confirmResetTitle'),
        message: t('memoriesPage.confirmResetMessage', { name: memory.name }),
        variant: 'danger',
        confirmLabel: t('memoriesPage.reset'),
      });
      if (!ok) return 'cancelled';

      const result = await mutate(
        () => apiService.resetMemory(Number.parseInt(appId), memory.memory_id),
        {
          loading: t('memoriesPage.resetting'),
          success: t('memoriesPage.resetDone'),
          error: (err) => purgeAwareError(err, 'memoriesPage.resetIncomplete', 'memoriesPage.resetFailed'),
        },
      );
      return result === undefined ? 'failed' : 'done';
    },
    [appId, confirm, mutate, purgeAwareError, t],
  );

  return { deleteMemory, resetMemory };
}
