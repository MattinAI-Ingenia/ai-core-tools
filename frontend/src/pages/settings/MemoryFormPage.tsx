import { useCallback, useEffect, useRef, useState } from 'react';
import { useNavigate, useParams, useSearchParams } from 'react-router-dom';
import { useTranslation } from 'react-i18next';
import { Eraser, Trash2 } from 'lucide-react';
import MemoryForm from '../../components/forms/MemoryForm';
import MemoryFactsTab from '../../components/memories/MemoryFactsTab';
import { apiService, ApiError } from '../../services/api';
import { useAppRole } from '../../hooks/useAppRole';
import { useApiMutation } from '../../hooks/useApiMutation';
import { useMemoryActions } from '../../hooks/useMemoryActions';
import { useConfirm } from '../../contexts/ConfirmContext';
import { errorMessage } from '../../constants/messages';
import { AppRole } from '../../types/roles';
import type { MemoryDetail, MemoryPayload } from '../../core/types';
import { LoadingState } from '../../components/ui/LoadingState';
import { Badge } from '../../components/ui/Badge';
import { CardApp } from '../../components/ui/CardApp';
import Alert from '../../components/ui/Alert';
import ButtonApp from '../../components/ui/ButtonApp';
import ReadOnlyBanner from '../../components/ui/ReadOnlyBanner';
import Tabs from '../../components/ui/Tabs';
import Title from '../../components/ui/Title';

type MemoryTab = 'config' | 'facts';

/** Create / edit (or view, for a VIEWER) a memory as a full page, with its stored facts in a second tab. */
function MemoryFormPage() {
  const { appId, memoryId } = useParams();
  const navigate = useNavigate();
  const { t } = useTranslation('common');
  const { hasMinRole, userRole } = useAppRole(appId);
  const canEdit = hasMinRole(AppRole.EDITOR);
  const canAdmin = hasMinRole(AppRole.ADMINISTRATOR);
  const confirm = useConfirm();
  const mutate = useApiMutation();
  const actions = useMemoryActions(appId);

  const isEditing = memoryId !== undefined;
  const appIdNumber = Number.parseInt(appId ?? '', 10);
  const memoryIdNumber = Number.parseInt(memoryId ?? '', 10);
  const invalidId = Number.isNaN(appIdNumber) || (isEditing && Number.isNaN(memoryIdNumber));

  const [memory, setMemory] = useState<MemoryDetail | null>(null);
  const [loading, setLoading] = useState(isEditing && !invalidId);
  const [notFound, setNotFound] = useState(isEditing && invalidId);
  const [error, setError] = useState<string | null>(null);
  const [reloadToken, setReloadToken] = useState(0);
  // The tab lives in the URL (`?tab=facts`): a reload keeps it and the playground badge can link straight to it.
  const [searchParams, setSearchParams] = useSearchParams();
  const activeTab: MemoryTab = isEditing && searchParams.get('tab') === 'facts' ? 'facts' : 'config';
  const setActiveTab = (tab: MemoryTab) => setSearchParams(tab === 'facts' ? { tab } : {}, { replace: true });
  // Bumped after a reset so the facts tab refetches.
  const [factsVersion, setFactsVersion] = useState(0);
  // Page-level polite announcements (the facts tab is remounted after a reset, so it cannot announce it).
  const [liveMessage, setLiveMessage] = useState('');
  const dirtyRef = useRef(false);
  const handleDirtyChange = useCallback((dirty: boolean) => {
    dirtyRef.current = dirty;
  }, []);

  useEffect(() => {
    if (!isEditing || invalidId) return;

    let cancelled = false;
    setLoading(true);
    setError(null);
    setNotFound(false);
    apiService
      .getMemory(appIdNumber, memoryIdNumber)
      .then((detail) => {
        if (!cancelled) setMemory(detail);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        if (err instanceof ApiError && err.status === 404) {
          setNotFound(true);
          return;
        }
        setError(errorMessage(err, t('memoriesPage.loadItemFailed')));
        console.error('Error loading memory:', err);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [isEditing, invalidId, appIdNumber, memoryIdNumber, reloadToken, t]);

  function goBackToList() {
    navigate(`/apps/${appId}/memories`);
  }

  /** Cancel / Back: with unsaved changes it asks before discarding them (the app has no route blocker). */
  async function requestLeave() {
    if (dirtyRef.current) {
      const discard = await confirm({
        title: t('memoriesPage.discardTitle'),
        message: memory
          ? t('memoriesPage.discardMessage', { name: memory.name })
          : t('memoriesPage.discardMessageNew'),
        confirmLabel: t('memoriesPage.discardConfirm'),
        cancelLabel: t('memoriesPage.keepEditing'),
        variant: 'danger',
      });
      if (!discard) return;
    }
    goBackToList();
  }

  async function handleSave(data: MemoryPayload) {
    const editing = memory;
    const isUpdate = editing !== null;

    // useApiMutation shows the error toast but swallows the error; keep it for the form banner.
    let saveError: unknown = null;
    const result = await mutate<MemoryDetail>(
      async () => {
        try {
          return await (editing
            ? apiService.updateMemory(appIdNumber, editing.memory_id, data)
            : apiService.createMemory(appIdNumber, data));
        } catch (err) {
          saveError = err;
          throw err;
        }
      },
      {
        loading: isUpdate ? t('memoriesPage.updating') : t('memoriesPage.creating'),
        success: isUpdate ? t('memoriesPage.updated') : t('memoriesPage.created'),
        error: (err) => errorMessage(err, t('memoriesPage.saveFailed')),
      },
    );
    if (result === undefined) {
      throw new Error(errorMessage(saveError, t('memoriesPage.saveFailed')));
    }

    dirtyRef.current = false;
    goBackToList();
  }

  async function handleDelete() {
    if (!memory) return;
    if ((await actions.deleteMemory(memory)) === 'done') {
      dirtyRef.current = false;
      goBackToList();
    }
  }

  async function handleReset() {
    if (!memory) return;
    if ((await actions.resetMemory(memory)) === 'done') {
      setFactsVersion((v) => v + 1);
      setLiveMessage(t('memoryFacts.resetDone'));
    }
  }

  let pageTitle = t('memoriesPage.createTitle');
  if (isEditing) pageTitle = canEdit ? t('memoriesPage.editTitle') : t('memoriesPage.viewTitle');

  const header = (
    <div className="flex flex-wrap items-center justify-between gap-3">
      <Title variant="titPrincipal" titulo={pageTitle} subtitulo={memory?.name ?? t('memoriesPage.formSubtitle')} />
      {isEditing && memory && canAdmin && (
        <div className="flex items-center gap-2">
          <ButtonApp
            label={t('memoriesPage.reset')}
            onClick={() => void handleReset()}
            variant="danger"
            size="medium"
            icon={<Eraser className="w-4 h-4" aria-hidden="true" />}
          />
          <ButtonApp
            label={t('memoriesPage.delete')}
            onClick={() => void handleDelete()}
            variant="danger"
            size="medium"
            icon={<Trash2 className="w-4 h-4" aria-hidden="true" />}
          />
        </div>
      )}
    </div>
  );

  if (loading) {
    return (
      <div className="space-y-6">
        {header}
        <LoadingState variant="page" message={t('memoriesPage.loadingOne')} />
      </div>
    );
  }

  if (notFound) {
    return (
      <div className="mx-auto max-w-4xl space-y-4">
        <Alert type="error" title={t('memoriesPage.notFoundTitle')} message={t('memoriesPage.notFound')} />
        <ButtonApp label={t('memoriesPage.back')} onClick={goBackToList} variant="secondary" size="medium" />
      </div>
    );
  }

  if (error) {
    return (
      <div className="mx-auto max-w-4xl space-y-4">
        {header}
        <Alert type="error" message={error} />
        <div className="flex gap-2">
          <ButtonApp
            label={t('memoriesPage.retry')}
            onClick={() => setReloadToken((n) => n + 1)}
            variant="secondary"
            size="medium"
          />
          <ButtonApp label={t('memoriesPage.back')} onClick={goBackToList} variant="muted" size="medium" />
        </div>
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-4xl space-y-6">
      {header}

      <Tabs
        tabs={[
          { id: 'config', label: t('memoriesPage.tabs.config') },
          {
            id: 'facts',
            label: t('memoriesPage.tabs.facts'),
            disabled: !isEditing,
            disabledReason: t('memoriesPage.tabs.factsDisabled'),
          },
        ]}
        activeTab={activeTab}
        onChange={(tab) => setActiveTab(tab as MemoryTab)}
      />
      {!isEditing && (
        <p className="-mt-3 text-xs text-fg-secondary dark:text-fg-secondary-dark">{t('memoriesPage.tabs.factsDisabled')}</p>
      )}

      {/* Kept mounted while the other tab is open so unsaved edits survive a tab switch. */}
      <div role="tabpanel" id="config-panel" aria-labelledby="config" hidden={activeTab !== 'config'} className="space-y-6">
        {!canEdit && <ReadOnlyBanner userRole={userRole} minRole={AppRole.EDITOR} />}
        <MemoryForm
          memory={memory}
          appId={appIdNumber}
          onSubmit={handleSave}
          onCancel={() => void requestLeave()}
          onDirtyChange={handleDirtyChange}
          readOnly={!canEdit}
          capEditable={canAdmin}
        />
        {isEditing && memory && (
          <CardApp titulo={t('memoriesPage.agents.title')}>
            {memory.agents.length === 0 ? (
              <p className="text-sm text-fg-secondary dark:text-fg-secondary-dark">{t('memoriesPage.agents.empty')}</p>
            ) : (
              <ul className="space-y-2">
                {memory.agents.map((a) => (
                  <li key={a.agent_id} className="flex flex-wrap items-center gap-2 text-sm text-fg dark:text-fg-dark">
                    <span>{a.name ?? `#${a.agent_id}`}</span>
                    <Badge label={t(`memoryForm.access.${a.effective_access}`)} variant="info" />
                    {a.access == null && <Badge label={t('memoriesPage.agents.inherited')} variant="default" />}
                  </li>
                ))}
              </ul>
            )}
          </CardApp>
        )}
      </div>

      {/* Always rendered so the tab's aria-controls resolves; the facts load only once the tab is opened. */}
      <div role="tabpanel" id="facts-panel" aria-labelledby="facts" hidden={activeTab !== 'facts'}>
        {isEditing && activeTab === 'facts' && (
          <MemoryFactsTab key={factsVersion} appId={appIdNumber} memoryId={memoryIdNumber} />
        )}
      </div>

      <div role="status" aria-live="polite" className="sr-only">
        {liveMessage}
      </div>
    </div>
  );
}

export default MemoryFormPage;
