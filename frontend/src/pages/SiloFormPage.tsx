import { useState, useEffect, useRef } from 'react';
import { useParams, useNavigate, Link } from 'react-router-dom';
import { useTranslation } from 'react-i18next';
import { apiService } from '../services/api';
import { useApiMutation } from '../hooks/useApiMutation';
import { errorMessage } from '../constants/messages';
import SiloForm from '../components/forms/SiloForm';
import Title from '../components/ui/Title';
import { LoadingState } from '../components/ui/LoadingState';
import Alert from '../components/ui/Alert';
import type { ServiceLifecycleWarning } from '../types/services';
import type { ServiceHealth } from '../types/services';
import ServiceLifecycleAlert from '../components/services/ServiceLifecycleAlert';
import SiloRebuildPanel from '../components/silo/SiloRebuildPanel';

// Define the Silo type
interface VectorDbOption {
  code: string;
  label: string;
}

interface Silo {
  silo_id: number;
  name: string;
  type?: string;
  created_at?: string;
  docs_count: number;
  description?: string;
  vector_db_type?: string;
  metadata_definition_id?: number;
  embedding_service_id?: number;
  output_parsers?: { parser_id: number; name: string }[];
  embedding_services?: { service_id: number; name: string }[];
  vector_db_options?: VectorDbOption[];
  transcription_service_id?: number | null;
  video_ai_service_id?: number | null;
  health?: ServiceHealth;
  vector_state?: string | null;
  vector_counts?: {
    expected: Record<string, number>;
    actual: Record<string, number>;
  } | null;
  ai_services?: { service_id: number; name: string; supports_video?: boolean }[];
  lifecycle_warnings?: ServiceLifecycleWarning[];
}

function SiloFormPage() {
  const { t } = useTranslation('common');
  const { appId, siloId } = useParams();
  const navigate = useNavigate();
  const mutate = useApiMutation();
  const [silo, setSilo] = useState<Silo | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [rebuildHighlight, setRebuildHighlight] = useState(false);
  const rebuildPanelRef = useRef<HTMLDivElement>(null);
  // The silo's own index is broken (vectors missing), as opposed to one of its services failing.
  const needsRepair = silo?.vector_state === 'missing' || (silo?.health?.status === 'warning' && silo.health.source === 'silo');

  // Scroll after the commit: the panel may have just mounted, so a ref read inside the
  // submit handler would still be null (React renders after the handler returns).
  useEffect(() => {
    if (rebuildHighlight) rebuildPanelRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }, [rebuildHighlight]);

  const isEditing = siloId !== undefined && siloId !== 'new';

  // Load silo data if editing
  useEffect(() => {
    if (!appId) {
      setLoading(false);
      return;
    }

    const currentSiloId = isEditing && siloId ? Number.parseInt(siloId, 10) : 0;
    void loadSilo(currentSiloId);
  }, [appId, siloId, isEditing]);

  async function loadSilo(targetSiloId: number) {
    if (!appId) {
      setLoading(false);
      return;
    }

    try {
      setLoading(true);
      setError(null);
      const response = await apiService.getSilo(Number.parseInt(appId, 10), targetSiloId);
      setSilo(response);
    } catch (err) {
      setError(err instanceof Error ? err.message : t('siloFormPage.loadFailed'));
      console.error('Error loading silo:', err);
    } finally {
      setLoading(false);
    }
  }

  async function handleSubmit(formData: any) {
    if (!appId) return;

    const embeddingSwapped =
      isEditing && !!siloId &&
      silo?.vector_db_type === 'LIGHTRAG' &&
      !!formData.embedding_service_id &&
      formData.embedding_service_id !== silo?.embedding_service_id;

    const result = await mutate(
      () =>
        isEditing && siloId
          ? apiService.updateSilo(Number.parseInt(appId), Number.parseInt(siloId), formData)
          : apiService.createSilo(Number.parseInt(appId), formData),
      {
        loading: isEditing ? t('siloFormPage.updating') : t('siloFormPage.creating'),
        success: isEditing ? t('siloFormPage.updated') : t('siloFormPage.created'),

        
        error: (err) => errorMessage(err, t('siloFormPage.saveFailed')),
      },
    );

    if (result !== undefined) {
      if (embeddingSwapped) {
        // The silo is now flagged for regeneration: reload it (the rebuild panel
        // moves to the top) and point the user at it, highlighted.
        setRebuildHighlight(true);
        await loadSilo(Number.parseInt(siloId, 10));
        return;
      }
      navigate(`/apps/${appId}/silos`);
    }
  }

  function handleCancel() {
    navigate(`/apps/${appId}/silos`);
  }
  
  if (loading) {
    return (
      <div className="mx-auto max-w-4xl space-y-6">
        {/* Page Header */}
        <div className="flex items-center justify-between">
          <Title variant="titSecundario" titulo={isEditing ? t('siloFormPage.title.edit') : t('siloFormPage.title.create')}
            subtitulo={isEditing 
                ? t('siloFormPage.subtitle.edit')
                : t('siloFormPage.subtitle.create')
            }
          />
        </div>

        <LoadingState variant="page" message={t('siloFormPage.loading')} />
      </div>
    );
  }

  if (error) {
    return (
      <div className="mx-auto max-w-4xl space-y-6">
        {/* Page Header */}
        <div className="flex items-center justify-between">
              <Title variant="titSecundario" titulo={isEditing ? t('siloFormPage.title.edit') : t('siloFormPage.title.create')}  subtitulo={isEditing
                ? t('siloFormPage.subtitle.edit')
                : t('siloFormPage.subtitle.create')
            }
          />
        </div>

        <Alert
          type="error"
          title={t('siloFormPage.loadErrorTitle')}
          message={(
            <>
              {error}
              <button type="button" onClick={() => navigate(`/apps/${appId}/silos`)} className="mt-2 block underline">
                {t('siloFormPage.backToSilos')}
              </button>
            </>
          )}
        />
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-4xl space-y-6">
      {/* Page Header */}
        <Title variant="titSecundario" titulo={isEditing ? t('siloFormPage.title.edit') : t('siloFormPage.title.create')}  subtitulo={isEditing
          ? t('siloFormPage.subtitle.edit')
          : t('siloFormPage.subtitle.create')
            }
          />


      {silo && <ServiceLifecycleAlert warnings={silo.lifecycle_warnings} variant="full" />}

      {/* Vector-mismatch banner: the localized replacement for the silo-sourced
          service-failure message when the cheap probe detected missing vectors. */}
      {silo?.vector_state === 'missing' && silo?.vector_counts && (
        <Alert
          type="warning"
          title={t('siloFormPage.vectorStateMissingTitle')}
          message={t('siloFormPage.vectorStateMissingBody', {
            entities: silo.vector_counts.expected.entities,
            relations: silo.vector_counts.expected.relations,
            chunks: silo.vector_counts.expected.chunks,
            vecEntities: silo.vector_counts.actual.entities,
            vecRelations: silo.vector_counts.actual.relations,
            vecChunks: silo.vector_counts.actual.chunks,
          })}
          className="mt-4"
        />
      )}

      {/* Service-failure warning: the detail page must show what the list badge shows,
          plus where to fix it (the embedding service cannot be swapped after creation).
          Only a silo-sourced health warning is superseded by the vector-mismatch banner
          above; a service failure must stay visible (it needs a config fix, not a rebuild). */}
      {silo?.health?.status === 'warning' &&
        (silo?.vector_state !== 'missing' || silo?.health?.source !== 'silo') && (
        <Alert
          type="warning"
          title={t('serviceFailure.badge')}
          message={
            <>
              {silo.health.message}
              {silo.health.source === 'embedding_service' && (
                <>
                  {' '}
                  <Link to={`/apps/${appId}/settings/embedding-services`} className="underline">
                    {t('serviceFailure.embeddingFixLink')}
                  </Link>
                </>
              )}
            </>
          }
          className="mt-4"
        />
      )}

      {/* The repair panel leads the page when the silo's own index is broken (a failing service is fixed elsewhere); on a healthy silo it
          moves to the bottom as an advanced action. */}
      {isEditing && needsRepair && appId && silo?.vector_db_type === 'LIGHTRAG' && siloId && (
        <div ref={rebuildPanelRef} className={rebuildHighlight ? 'rounded-xl ring-2 ring-red-500 ring-offset-2' : undefined}>
          <SiloRebuildPanel
            appId={Number.parseInt(appId, 10)}
            siloId={Number.parseInt(siloId, 10)}
            onComplete={() => void loadSilo(Number.parseInt(siloId, 10))}
          />
        </div>
      )}

      {/* Silo Form */}
      <SiloForm
        silo={silo || undefined}
        onSubmit={handleSubmit}
        onCancel={handleCancel}
      >
        {/* Healthy silo: the repair panel is an advanced action, right above Update/Cancel. */}
        {isEditing && !needsRepair && appId && silo?.vector_db_type === 'LIGHTRAG' && siloId && (
          <SiloRebuildPanel
            appId={Number.parseInt(appId, 10)}
            siloId={Number.parseInt(siloId, 10)}
            onComplete={() => void loadSilo(Number.parseInt(siloId, 10))}
          />
        )}
      </SiloForm>
    </div>
  );
}

export default SiloFormPage; 