import { AlertTriangle } from 'lucide-react';
import { useTranslation } from 'react-i18next';

import type { ServiceHealth } from '../../types/services';

export interface ServiceHealthBadgeProps {
  readonly health?: ServiceHealth | null;
  readonly className?: string;
}

/**
 * Amber badge for a resource whose service dependency (or its own LightRAG index) last failed.
 * Renders nothing while the resource is healthy. The failure is the tooltip; a screen-reader
 * span carries it too. Plain text only — React escapes it.
 */
function ServiceHealthBadge({ health, className = '' }: ServiceHealthBadgeProps) {
  const { t } = useTranslation('common');
  if (!health || health.status !== 'warning' || !health.message) return null;
  return (
    <span
      title={health.message}
      className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-xs font-medium bg-orange-100 text-orange-800 dark:bg-orange-900/40 dark:text-orange-200 ${className}`}
    >
      <AlertTriangle className="w-3 h-3" aria-hidden="true" />
      <span aria-hidden="true">{t('serviceFailure.badge')}</span>
      <span className="sr-only">{`. ${health.message}`}</span>
    </span>
  );
}

export default ServiceHealthBadge;
