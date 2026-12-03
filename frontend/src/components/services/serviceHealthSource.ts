import type { TFunction } from 'i18next';

/** Tooltip text: "<what failed>: <message>" (just the message for unknown sources). */
export function healthDetail(t: TFunction, health: { source?: string | null; message?: string | null }): string {
  const source = healthSourceLabel(t, health.source);
  const message = health.message ?? '';
  return source ? t('serviceFailure.badgeTooltip', { source, message }) : message;
}

/** Human name of what failed ("AI service", "Embedding service", "Knowledge base"); undefined for unknown sources. */
export function healthSourceLabel(t: TFunction, source?: string | null): string | undefined {
  switch (source) {
    case 'ai_service':
    case 'extract_service':
    case 'keywords_service':
      return t('serviceFailure.sourceAiService');
    case 'embedding_service':
      return t('serviceFailure.sourceEmbeddingService');
    case 'silo':
      return t('serviceFailure.sourceKnowledgeBase');
    default:
      return undefined;
  }
}
