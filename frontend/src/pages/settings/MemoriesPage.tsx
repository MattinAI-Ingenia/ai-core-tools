import { useState, useEffect, useRef, useCallback } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { useTranslation } from 'react-i18next';
import { BookMarked, Pencil, Eye, Trash2, Eraser, Plus } from 'lucide-react';
import { apiService } from '../../services/api';
import ActionDropdown from '../../components/ui/ActionDropdown';
import { useAppRole } from '../../hooks/useAppRole';
import ReadOnlyBanner from '../../components/ui/ReadOnlyBanner';
import type { Memory } from '../../core/types';
import Alert from '../../components/ui/Alert';
import { Badge } from '../../components/ui/Badge';
import Table from '../../components/ui/Table';
import ButtonApp from '../../components/ui/ButtonApp';
import { AppRole } from '../../types/roles';
import { useMemoryActions } from '../../hooks/useMemoryActions';
import { errorMessage } from '../../constants/messages';
import { BackgroundImage } from '../../components/ui/BackgroundImage';
import { LoadingState } from '../../components/ui/LoadingState';
import Title from '../../components/ui/Title';

function MemoriesPage() {
    const { appId } = useParams();
    const { t, i18n } = useTranslation('common');
    const { hasMinRole, userRole } = useAppRole(appId);
    // Backend: create/edit EDITOR; delete/reset ADMINISTRATOR; list VIEWER.
    const canEdit = hasMinRole(AppRole.EDITOR);
    const canAdmin = hasMinRole(AppRole.ADMINISTRATOR);
    const navigate = useNavigate();
    const actions = useMemoryActions(appId);
    const [memories, setMemories] = useState<Memory[]>([]);
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState<string | null>(null);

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

    async function handleDelete(memory: Memory) {
        const result = await actions.deleteMemory(memory);
        // On failure (e.g. partial delete) the agent links may already be gone: refresh the counts.
        if (result === 'failed') void loadMemories();
        if (result === 'done') setMemories((prev) => prev.filter((m) => m.memory_id !== memory.memory_id));
    }

    async function handleReset(memory: Memory) {
        if ((await actions.resetMemory(memory)) === 'done') await loadMemories();
    }

    function openMemory(memoryId: number) {
        navigate(`/apps/${appId}/memories/${memoryId}`);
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
                        onClick={() => navigate(`/apps/${appId}/memories/new`)}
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
                                    <Link
                                        to={`/apps/${appId}/memories/${m.memory_id}`}
                                        className="min-w-0 rounded text-sm font-medium text-fg dark:text-fg-dark text-left [overflow-wrap:anywhere] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus dark:focus-visible:ring-focus-dark"
                                    >
                                        {m.name}
                                    </Link>
                                    {m.description && (
                                        <div className="text-xs text-fg-secondary dark:text-fg-secondary-dark max-w-xs line-clamp-2 [overflow-wrap:anywhere]">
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
                            <ActionDropdown
                                actions={[
                                    {
                                        label: canEdit ? t('memoriesPage.edit') : t('memoriesPage.view'),
                                        onClick: () => openMemory(m.memory_id),
                                        icon: canEdit
                                            ? <Pencil className="w-4 h-4" aria-hidden="true" />
                                            : <Eye className="w-4 h-4" aria-hidden="true" />,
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
                        )
                    }
                ]}
                emptyIcon={<BackgroundImage icon={BookMarked} size={64} iconSize={32} />}
                emptyMessage={t('memoriesPage.emptyTitle')}
                emptySubMessage={t('memoriesPage.emptyDescription')}
            />
        </div>
    );
}

export default MemoriesPage;
