import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { BookMarked, Pencil, Trash2 } from 'lucide-react';
import { toast } from 'sonner';
import { apiService, ApiError } from '../../services/api';
import { useConfirm } from '../../contexts/ConfirmContext';
import { errorMessage } from '../../constants/messages';
import type { MemoryFact, MemoryScope } from '../../core/types';
import Alert from '../ui/Alert';
import ButtonApp from '../ui/ButtonApp';
import Table from '../ui/Table';
import { BackgroundImage } from '../ui/BackgroundImage';
import { FormTextArea } from '../ui/FormField';
import { LoadingState } from '../ui/LoadingState';

const PAGE_SIZE = 50;
const ARIA_TEXT_MAX = 60;
const FACT_TEXT_MAX = 500;
const NOT_FOUND = 404;
const UNAVAILABLE = 503;
const NONE = '-';

export interface MemoryFactsTabProps {
  readonly appId: number;
  readonly memoryId: number;
}

function truncate(text: string): string {
  return text.length > ARIA_TEXT_MAX ? `${text.slice(0, ARIA_TEXT_MAX)}…` : text;
}

/** The facts the caller can see in a memory: paginated by the backend (stable id order), editable when allowed. */
function MemoryFactsTab({ appId, memoryId }: MemoryFactsTabProps) {
  const { t, i18n } = useTranslation('common');
  const confirm = useConfirm();
  const [facts, setFacts] = useState<MemoryFact[]>([]);
  const [scope, setScope] = useState<MemoryScope | null>(null);
  const [canDelete, setCanDelete] = useState(false);
  const [canEdit, setCanEdit] = useState(false);
  const [nextCursor, setNextCursor] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadingMore, setLoadingMore] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [loadMoreError, setLoadMoreError] = useState<string | null>(null);
  const [reloadToken, setReloadToken] = useState(0);
  const requestRef = useRef(0);
  // Inline edit state: the fact being edited, its draft text and the save state.
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editText, setEditText] = useState('');
  const [editError, setEditError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const editTextarea = useRef<HTMLTextAreaElement | null>(null);
  // Polite announcements (load more, save, delete) and, for a failed load more, the visible error text.
  const [liveMessage, setLiveMessage] = useState('');
  const deleteButtons = useRef(new Map<string, HTMLButtonElement | null>());
  const loadMoreButton = useRef<HTMLButtonElement | null>(null);
  const emptyHeading = useRef<HTMLHeadingElement | null>(null);
  // Where focus goes once a deleted row is gone: a fact id, or '' for the empty state / load more button.
  const pendingFocus = useRef<string | null>(null);

  useLayoutEffect(() => {
    if (editingId) {
      editTextarea.current?.focus();
      return;
    }
    const target = pendingFocus.current;
    if (target === null) return;
    pendingFocus.current = null;
    if (target === '') (emptyHeading.current ?? loadMoreButton.current)?.focus();
    else deleteButtons.current.get(target)?.focus();
  }, [facts, editingId]);

  useEffect(() => {
    const request = ++requestRef.current;
    setLoading(true);
    setError(null);
    apiService
      .getMemoryFacts(appId, memoryId, { limit: PAGE_SIZE })
      .then((page) => {
        if (request !== requestRef.current) return;
        setFacts(page.items);
        setScope(page.scope);
        setCanDelete(page.can_delete);
        setCanEdit(page.can_edit);
        setNextCursor(page.next_cursor);
        setLoadMoreError(null);
      })
      .catch((err: unknown) => {
        if (request !== requestRef.current) return;
        setError(
          err instanceof ApiError && err.status === UNAVAILABLE
            ? t('memoryFacts.unavailable')
            : errorMessage(err, t('memoryFacts.loadFailed')),
        );
      })
      .finally(() => {
        if (request === requestRef.current) setLoading(false);
      });
  }, [appId, memoryId, reloadToken, t]);

  const loadMore = useCallback(async () => {
    if (!nextCursor || loadingMore) return;
    const request = requestRef.current;
    setLoadingMore(true);
    setLoadMoreError(null);
    setLiveMessage('');
    try {
      const page = await apiService.getMemoryFacts(appId, memoryId, { limit: PAGE_SIZE, cursor: nextCursor });
      if (request !== requestRef.current) return;
      // Append without reordering; ids already shown (a concurrent re-extraction) are not repeated.
      setFacts((prev) => {
        const seen = new Set(prev.map((f) => f.id));
        return [...prev, ...page.items.filter((f) => !seen.has(f.id))];
      });
      setCanDelete(page.can_delete);
      setCanEdit(page.can_edit);
      setNextCursor(page.next_cursor);
      setLiveMessage(t('memoryFacts.loadedMore', { count: page.items.length }));
    } catch (err) {
      if (request === requestRef.current) setLoadMoreError(errorMessage(err, t('memoryFacts.loadFailed')));
    } finally {
      setLoadingMore(false);
    }
  }, [appId, memoryId, nextCursor, loadingMore, t]);

  async function handleDelete(fact: MemoryFact) {
    const ok = await confirm({
      title: t('memoryFacts.confirmDeleteTitle'),
      message: t('memoryFacts.confirmDeleteMessage', { text: truncate(fact.text) }),
      variant: 'danger',
      confirmLabel: t('delete'),
    });
    if (!ok) return;

    try {
      await apiService.deleteMemoryFact(appId, memoryId, fact.id);
    } catch (err) {
      // 404 = it is already gone: same outcome as deleting it.
      if (!(err instanceof ApiError && err.status === NOT_FOUND)) {
        toast.error(
          err instanceof ApiError && err.status === UNAVAILABLE
            ? t('memoryFacts.deleteRetry')
            : errorMessage(err, t('memoryFacts.deleteFailed')),
        );
        return;
      }
    }
    const index = facts.findIndex((f) => f.id === fact.id);
    const neighbour = facts[index + 1] ?? facts[index - 1];
    pendingFocus.current = neighbour?.id ?? '';
    setFacts((prev) => prev.filter((f) => f.id !== fact.id));
    setLiveMessage(t('memoryFacts.deleted', { count: facts.length - 1 }));
  }

  const startEdit = (fact: MemoryFact) => {
    setEditingId(fact.id);
    setEditText(fact.text);
    setEditError(null);
    setLiveMessage('');
  };

  const cancelEdit = () => {
    setEditingId(null);
    setEditError(null);
  };

  async function handleEditSave(fact: MemoryFact) {
    const text = editText.trim();
    if (!text) {
      setEditError(t('memoryFacts.editEmpty'));
      return;
    }
    setSaving(true);
    setEditError(null);
    try {
      await apiService.updateMemoryFact(appId, memoryId, fact.id, text);
    } catch (err) {
      if (err instanceof ApiError && err.status === NOT_FOUND) {
        // It is already gone: same outcome as deleting it.
        setFacts((prev) => prev.filter((f) => f.id !== fact.id));
        setLiveMessage(t('memoryFacts.deleted', { count: facts.length - 1 }));
      } else {
        toast.error(
          err instanceof ApiError && err.status === UNAVAILABLE
            ? t('memoryFacts.editRetry')
            : errorMessage(err, t('memoryFacts.editFailed')),
        );
      }
      setSaving(false);
      setEditingId(null);
      return;
    }
    setFacts((prev) => prev.map((f) => (f.id === fact.id ? { ...f, text } : f)));
    setEditingId(null);
    setSaving(false);
    setLiveMessage(t('memoryFacts.edited'));
  }

  if (loading) {
    return <LoadingState variant="section" message={t('memoryFacts.loading')} />;
  }

  if (error) {
    return (
      <div className="space-y-3">
        <Alert type="error" message={error} />
        <ButtonApp
          label={t('memoriesPage.retry')}
          onClick={() => setReloadToken((n) => n + 1)}
          variant="secondary"
          size="medium"
        />
      </div>
    );
  }

  return (
    <div className="space-y-4">
      {scope && (
        <p className="text-sm text-fg-secondary dark:text-fg-secondary-dark">{t(`memoryFacts.scopeNote.${scope}`)}</p>
      )}

      {facts.length === 0 && !nextCursor ? (
        <div className="flex flex-col items-center gap-2 py-10 text-center">
          <BackgroundImage icon={BookMarked} size={64} iconSize={32} />
          <h3 ref={emptyHeading} tabIndex={-1} className="text-base font-medium text-fg outline-none dark:text-fg-dark">
            {t('memoryFacts.emptyTitle')}
          </h3>
          <p className="text-sm text-fg-secondary dark:text-fg-secondary-dark">{t('memoryFacts.emptyDescription')}</p>
        </div>
      ) : (
        <section aria-label={t('memoryFacts.tableLabel')}>
          <Table
            data={facts}
            keyExtractor={(f) => f.id}
            emptyMessage={t('memoryFacts.nothingLeft')}
            columns={[
              {
                header: t('memoryFacts.columns.text'),
                render: (f) =>
                  editingId === f.id ? (
                    <div aria-label={t('memoryFacts.confirmEditTitle')}>
                      <FormTextArea
                        id={`edit_fact_${f.id}`}
                        label={t('memoryFacts.columns.text')}
                        value={editText}
                        onChange={(e) => setEditText(e.target.value)}
                        maxLength={FACT_TEXT_MAX}
                        rows={3}
                        ref={editTextarea}
                        ariaInvalid={!!editError}
                        error={editError ?? undefined}
                      />
                      <div className="mt-2 flex gap-2">
                        <ButtonApp
                          label={t('save')}
                          onClick={() => void handleEditSave(f)}
                          variant="primary"
                          size="compact"
                          disabled={saving}
                        />
                        <ButtonApp
                          label={t('cancel')}
                          onClick={cancelEdit}
                          variant="muted"
                          size="compact"
                          disabled={saving}
                        />
                      </div>
                    </div>
                  ) : (
                    <span className="text-sm text-fg dark:text-fg-dark [overflow-wrap:anywhere] whitespace-pre-wrap">{f.text}</span>
                  ),
              },
              {
                header: t('memoryFacts.columns.date'),
                render: (f) => (f.created_at ? new Date(f.created_at).toLocaleString(i18n.resolvedLanguage) : NONE),
                className: 'px-6 py-4 text-xs text-fg-secondary dark:text-fg-secondary-dark',
              },
              {
                header: t('memoryFacts.columns.agent'),
                render: (f) => f.agent_name ?? NONE,
                className: 'px-6 py-4 text-xs text-fg-secondary dark:text-fg-secondary-dark [overflow-wrap:anywhere]',
              },
              {
                header: t('memoryFacts.columns.score'),
                render: (f) => f.score ?? NONE,
                className: 'px-6 py-4 text-xs text-fg-secondary dark:text-fg-secondary-dark',
              },
              {
                header: t('memoryFacts.columns.recallCount'),
                render: (f) => f.recall_count ?? NONE,
                className: 'px-6 py-4 text-xs text-fg-secondary dark:text-fg-secondary-dark',
              },
              ...((canEdit || canDelete)
                ? [
                    {
                      header: t('memoryFacts.columns.actions'),
                      render: (f: MemoryFact) => (
                        <div className="flex gap-2">
                          {canEdit && editingId !== f.id && (
                            <ButtonApp
                              label={t('edit')}
                              ariaLabel={t('memoryFacts.editFact', { row: facts.indexOf(f) + 1, text: truncate(f.text) })}
                              onClick={() => startEdit(f)}
                              variant="secondary"
                              size="compact"
                              icon={<Pencil className="w-4 h-4" aria-hidden="true" />}
                            />
                          )}
                          {canDelete && (
                            <ButtonApp
                              ref={(el) => {
                                if (el) deleteButtons.current.set(f.id, el);
                                else deleteButtons.current.delete(f.id);
                              }}
                              label={t('delete')}
                              ariaLabel={t('memoryFacts.deleteFact', { row: facts.indexOf(f) + 1, text: truncate(f.text) })}
                              onClick={() => void handleDelete(f)}
                              variant="danger"
                              size="compact"
                              icon={<Trash2 className="w-4 h-4" aria-hidden="true" />}
                            />
                          )}
                        </div>
                      ),
                    },
                  ]
                : []),
            ]}
          />
        </section>
      )}

      <div
        role="status"
        aria-live="polite"
        className={loadMoreError ? 'text-sm text-error dark:text-error-dark' : 'sr-only'}
      >
        {loadMoreError ?? liveMessage}
      </div>
      {nextCursor && (
        <div className="flex justify-center">
          <ButtonApp
            ref={loadMoreButton}
            label={loadingMore ? t('memoryFacts.loadingMore') : t('memoryFacts.loadMore')}
            onClick={() => void loadMore()}
            variant="secondary"
            size="medium"
          />
        </div>
      )}
    </div>
  );
}

export default MemoryFactsTab;
