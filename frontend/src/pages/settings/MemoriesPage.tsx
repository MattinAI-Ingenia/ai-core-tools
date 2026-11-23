import { useState, useEffect, useRef, useCallback } from 'react';
import { useParams } from 'react-router-dom';
import { useTranslation } from 'react-i18next';
import { BookMarked, Pencil, Trash2, Eraser, Plus } from 'lucide-react';
import { toast } from 'sonner';
import { SidePanel } from '../../components/ui/SidePanel';
import MemoryForm from '../../components/forms/MemoryForm';
import { apiService, ApiError } from '../../services/api';
import ActionDropdown from '../../components/ui/ActionDropdown';
import { useAppRole } from '../../hooks/useAppRole';
import ReadOnlyBanner from '../../components/ui/ReadOnlyBanner';
import type { Memory, MemoryDetail, MemoryPayload } from '../../core/types';
import Alert from '../../components/ui/Alert';
import { Badge } from '../../components/ui/Badge';
import Table from '../../components/ui/Table';
import ButtonApp from '../../components/ui/ButtonApp';
import { AppRole } from '../../types/roles';
import { useConfirm } from '../../contexts/ConfirmContext';
import { useApiMutation } from '../../hooks/useApiMutation';
import { errorMessage } from '../../constants/messages';
import { BackgroundImage } from '../../components/ui/BackgroundImage';
import { LoadingState } from '../../components/ui/LoadingState';
import Title from '../../components/ui/Title';

const PURGE_INCOMPLETE_STATUS = 503;

function MemoriesPage() {
    const { appId } = useParams();
    const { t, i18n } = useTranslation('common');
    const { hasMinRole, userRole } = useAppRole(appId);
    // Backend: create/edit EDITOR; delete/reset ADMINISTRATOR; list VIEWER.
    const canEdit = hasMinRole(AppRole.EDITOR);
    const canAdmin = hasMinRole(AppRole.ADMINISTRATOR);
    const confirm = useConfirm();
    const mutate = useApiMutation();
    const [memories, setMemories] = useState<Memory[]>([]);
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState<string | null>(null);
    const [isModalOpen, setIsModalOpen] = useState(false);
    const [editingMemory, setEditingMemory] = useState<MemoryDetail | null>(null);
    const [isFormDirty, setIsFormDirty] = useState(false);
    const isConfirmingCloseRef = useRef(false);

    const currentAppRef = useRef(appId);
    currentAppRef.current = appId;

    // Only the initial load (or an App switch) blanks the page; later refreshes are silent.
    const loadMemories = useCallback(async (initial = false) => {
        if (!appId) return;
        try {
            if (initial) setLoading(true);
            setError(null);
            const list = await apiService.getMemories(Number.parseInt(appId));
            if (currentAppRef.current !== appId) return; // stale response after switching App
            setMemories(list);
        } catch (err) {
            if (currentAppRef.current !== appId) return;
            setError(errorMessage(err, t('memoriesPage.loadFailed')));
            console.error('Error loading memories:', err);
        } finally {
            if (currentAppRef.current === appId) setLoading(false);
        }
    }, [appId, t]);

    useEffect(() => {
        void loadMemories(true);
    }, [loadMemories]);

    /** 503 = the purge did not finish: say so, with what the backend already did. */
    function purgeAwareError(err: unknown, incompleteKey: string, fallbackKey: string): string {
        return err instanceof ApiError && err.status === PURGE_INCOMPLETE_STATUS
            ? t(incompleteKey)
            : errorMessage(err, t(fallbackKey));
    }

    async function handleDelete(memory: Memory) {
        if (!appId) return;

        const ok = await confirm({
            title: t('memoriesPage.confirmDeleteTitle'),
            message: t('memoriesPage.confirmDeleteMessage', { name: memory.name }),
            variant: 'danger',
            confirmLabel: t('delete'),
        });
        if (!ok) return;

        const result = await mutate(
            () => apiService.deleteMemory(Number.parseInt(appId), memory.memory_id),
            {
                loading: t('memoriesPage.deleting'),
                success: t('memoriesPage.deleted'),
                error: (err) => purgeAwareError(err, 'memoriesPage.deletePartial', 'memoriesPage.deleteFailed'),
            },
        );
        // On failure (e.g. partial delete) the agent links may already be gone: refresh the counts.
        if (result === undefined) {
            void loadMemories();
            return;
        }

        setMemories((prev) => prev.filter((m) => m.memory_id !== memory.memory_id));
    }

    async function handleReset(memory: Memory) {
        if (!appId) return;

        const ok = await confirm({
            title: t('memoriesPage.confirmResetTitle'),
            message: t('memoriesPage.confirmResetMessage', { name: memory.name }),
            variant: 'danger',
            confirmLabel: t('memoriesPage.reset'),
        });
        if (!ok) return;

        const result = await mutate(
            () => apiService.resetMemory(Number.parseInt(appId), memory.memory_id),
            {
                loading: t('memoriesPage.resetting'),
                success: t('memoriesPage.resetDone'),
                error: (err) => purgeAwareError(err, 'memoriesPage.resetIncomplete', 'memoriesPage.resetFailed'),
            },
        );
        if (result !== undefined) await loadMemories();
    }

    function handleCreate() {
        setEditingMemory(null);
        setIsModalOpen(true);
    }

    async function handleEdit(memoryId: number) {
        if (!appId) return;

        try {
            setEditingMemory(await apiService.getMemory(Number.parseInt(appId), memoryId));
            setIsModalOpen(true);
        } catch (err) {
            toast.error(errorMessage(err, t('memoriesPage.loadItemFailed')));
        }
    }

    async function handleSave(data: MemoryPayload) {
        if (!appId) return;

        const editing = editingMemory;
        const isUpdate = editing !== null;

        // useApiMutation shows the error toast but swallows the error; keep it for the in-panel banner.
        let saveError: unknown = null;
        const result = await mutate<MemoryDetail>(
            async () => {
                try {
                    return await (editing
                        ? apiService.updateMemory(Number.parseInt(appId), editing.memory_id, data)
                        : apiService.createMemory(Number.parseInt(appId), data));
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

        handleCloseModal();
        await loadMemories();
    }

    function handleCloseModal() {
        setIsModalOpen(false);
        setEditingMemory(null);
        setIsFormDirty(false);
    }

    /** Every way out of the panel goes through here: with unsaved changes it asks before discarding them. */
    async function requestClosePanel() {
        if (isConfirmingCloseRef.current) return;
        if (!isFormDirty) {
            handleCloseModal();
            return;
        }

        isConfirmingCloseRef.current = true;
        const discard = await confirm({
            title: t('memoriesPage.discardTitle'),
            message: editingMemory
                ? t('memoriesPage.discardMessage', { name: editingMemory.name })
                : t('memoriesPage.discardMessageNew'),
            confirmLabel: t('memoriesPage.discardConfirm'),
            cancelLabel: t('memoriesPage.keepEditing'),
            variant: 'danger',
        });
        setTimeout(() => { isConfirmingCloseRef.current = false; }, 0);
        if (discard) handleCloseModal();
    }

    if (loading) {
        return (
            <div className="space-y-6">
                <Title
                    variant="titPrincipal"
                    titulo={t('memoriesPage.title')}
                    subtitulo={t('memoriesPage.subtitle')}
                />
                <LoadingState variant="page" message={t('memoriesPage.loading')} />
            </div>
        );
    }

    return (
        <div className="p-6">
            <div className="flex justify-between items-center mb-6">
                <Title
                    variant="titPrincipal"
                    titulo={t('memoriesPage.title')}
                    subtitulo={t('memoriesPage.subtitle')}
                />
                {canEdit && (
                    <ButtonApp
                        label={t('memoriesPage.add')}
                        onClick={handleCreate}
                        variant="primary"
                        size="medium"
                        icon={<Plus className="w-4 h-4" aria-hidden="true" />}
                    />
                )}
            </div>

            {error && (
                <div className="mb-6 space-y-3">
                    <Alert type="error" message={error} />
                    <ButtonApp
                        label={t('memoriesPage.retry')}
                        onClick={() => void loadMemories(true)}
                        variant="secondary"
                        size="medium"
                    />
                </div>
            )}

            {!canEdit && <ReadOnlyBanner userRole={userRole} minRole={AppRole.EDITOR} />}

            <Table
                data={memories}
                stickyEdgeColumns
                keyExtractor={(m) => m.memory_id.toString()}
                columns={[
                    {
                        header: t('memoriesPage.columns.name'),
                        render: (m) => (
                            <div className="flex min-w-0 items-center">
                                <BackgroundImage icon={BookMarked} variant='marron' className="mr-2 shrink-0" size={34} iconSize={17} />
                                <div className="min-w-0">
                                    {canEdit ? (
                                        <button
                                            type="button"
                                            className="min-w-0 rounded text-sm font-medium text-fg dark:text-fg-dark text-left [overflow-wrap:anywhere] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus dark:focus-visible:ring-focus-dark"
                                            onClick={() => void handleEdit(m.memory_id)}
                                        >
                                            {m.name}
                                        </button>
                                    ) : (
                                        <span className="min-w-0 text-sm font-medium text-fg dark:text-fg-dark [overflow-wrap:anywhere]">
                                            {m.name}
                                        </span>
                                    )}
                                    {m.description && (
                                        <div className="text-xs text-fg-secondary dark:text-fg-secondary-dark max-w-xs truncate">
                                            {m.description}
                                        </div>
                                    )}
                                </div>
                            </div>
                        )
                    },
                    {
                        header: t('memoriesPage.columns.scope'),
                        render: (m) => (
                            <Badge label={t(`memoriesPage.scopes.${m.scope}`)} variant="info" />
                        ),
                        className: 'px-6 py-4'
                    },
                    {
                        header: t('memoriesPage.columns.vectorDb'),
                        render: (m) => m.vector_db_type,
                        className: 'px-6 py-4 whitespace-nowrap text-xs text-fg-secondary dark:text-fg-secondary-dark'
                    },
                    {
                        header: t('memoriesPage.columns.agents'),
                        render: (m) => m.agent_count,
                        className: 'px-6 py-4 text-xs text-fg-secondary dark:text-fg-secondary-dark'
                    },
                    {
                        header: t('memoriesPage.columns.silos'),
                        render: (m) => m.silo_count,
                        className: 'px-6 py-4 text-xs text-fg-secondary dark:text-fg-secondary-dark'
                    },
                    {
                        header: t('memoriesPage.columns.created'),
                        render: (m) => m.create_date
                            ? new Date(m.create_date).toLocaleDateString(i18n.resolvedLanguage)
                            : t('memoriesPage.notAvailable'),
                        className: 'px-6 py-4 whitespace-nowrap text-xs text-fg-secondary dark:text-fg-secondary-dark'
                    },
                    {
                        header: t('memoriesPage.columns.actions'),
                        sticky: 'right',
                        className: 'relative',
                        render: (m) => (
                            canEdit ? (
                                <ActionDropdown
                                    actions={[
                                        {
                                            label: t('memoriesPage.edit'),
                                            onClick: () => { void handleEdit(m.memory_id); },
                                            icon: <Pencil className="w-4 h-4" aria-hidden="true" />,
                                            variant: 'primary'
                                        },
                                        ...(canAdmin ? [
                                            {
                                                label: t('memoriesPage.reset'),
                                                onClick: () => { void handleReset(m); },
                                                icon: <Eraser className="w-4 h-4" aria-hidden="true" />,
                                                variant: 'danger' as const
                                            },
                                            {
                                                label: t('memoriesPage.delete'),
                                                onClick: () => { void handleDelete(m); },
                                                icon: <Trash2 className="w-4 h-4" aria-hidden="true" />,
                                                variant: 'danger' as const
                                            }
                                        ] : [])
                                    ]}
                                    size="sm"
                                    triggerAriaLabel={t('memoriesPage.actionsFor', { name: m.name })}
                                />
                            ) : (
                                <span className="text-sm text-fg-tertiary dark:text-fg-tertiary-dark">{t('memoriesPage.viewOnly')}</span>
                            )
                        )
                    }
                ]}
                emptyIcon={<BackgroundImage icon={BookMarked} size={64} iconSize={32} />}
                emptyMessage={t('memoriesPage.emptyTitle')}
                emptySubMessage={t('memoriesPage.emptyDescription')}
            />

            <SidePanel
                open={isModalOpen}
                onClose={() => { void requestClosePanel(); }}
                side="right"
                title={t('memoriesPage.title')}
                closeLabel={t('memoriesPage.closePanel')}
                widthClassName="w-[640px] max-w-full"
            >
                <MemoryForm
                    memory={editingMemory}
                    appId={Number.parseInt(appId ?? '0')}
                    onSubmit={handleSave}
                    onCancel={() => { void requestClosePanel(); }}
                    onDirtyChange={setIsFormDirty}
                />
            </SidePanel>
        </div>
    );
}

export default MemoriesPage;
