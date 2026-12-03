import { AlertTriangle } from 'lucide-react';
import { useTranslation } from 'react-i18next';

import type { ServiceOptionLike } from '../../utils/serviceLifecycle';

/** Recorded failure of the selected service in a list (undefined when it is healthy or nothing is selected). */
export function selectedFailure(
  options: readonly ServiceOptionLike[] | null | undefined,
  selectedId: string | number | null | undefined,
): string | undefined {
  if (selectedId == null || selectedId === '') return undefined;
  return options?.find((o) => String(o.service_id) === String(selectedId))?.last_error ?? undefined;
}

/** "This service is failing ... better not use it" line under a service select. Renders nothing while healthy. */
export function ServiceFailureNote({ message }: Readonly<{ message?: string }>) {
  const { t } = useTranslation('common');
  if (!message) return null;
  return (
    <p className="mt-1 flex items-start gap-1 text-xs text-error dark:text-error-dark">
      <AlertTriangle className="w-3 h-3 mt-0.5 shrink-0" aria-hidden="true" />
      <span>{t('serviceFailure.avoidUsing', { message })}</span>
    </p>
  );
}
