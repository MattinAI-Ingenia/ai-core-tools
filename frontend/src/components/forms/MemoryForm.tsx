import { useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { apiService, type AIService, type EmbeddingService } from '../../services/api';
import type { MemoryAccess, MemoryDetail, MemoryPayload, MemoryScope, MemoryVectorDbType } from '../../core/types';
import { selectableServiceOptions, serviceOptionLabel } from '../../utils/serviceLifecycle';
import FormActions from '../ui/FormActions';
import ButtonApp from '../ui/ButtonApp';
import Alert from '../ui/Alert';
import { MEMORY_ACCESS, canWrite } from './agentMemories';
import { FormField, FormSelect, FormTextArea } from '../ui/FormField';

// Limits mirror backend/schemas/memory_schemas.py so errors show before saving.
const NAME_RE = /^[A-Za-z0-9][A-Za-z0-9 ._-]*$/;
const MAX_PROMPT = 10000;
const SCOPES: readonly MemoryScope[] = ['user', 'open'];
const VECTOR_DBS: readonly MemoryVectorDbType[] = ['PGVECTOR', 'QDRANT'];

export interface MemoryFormProps {
  /** Loaded memory when editing; null/undefined to create. */
  readonly memory?: MemoryDetail | null;
  readonly appId: number;
  readonly onSubmit: (data: MemoryPayload) => Promise<void>;
  readonly onCancel: () => void;
  /** Reports whether the form differs from what it opened with (unsaved changes). */
  readonly onDirtyChange?: (dirty: boolean) => void;
  /** Every field disabled and no save button, only a way back (VIEWER). */
  readonly readOnly?: boolean;
}

type FieldKey = 'name' | 'embedding' | 'prompt' | 'recallK' | 'writeEvery' | 'idleFlush' | 'retention';

const FIELD_IDS: Record<FieldKey, string> = {
  name: 'mem-name',
  embedding: 'mem-embedding',
  prompt: 'mem-prompt',
  recallK: 'mem-recall-k',
  writeEvery: 'mem-write-every',
  idleFlush: 'mem-idle-flush',
  retention: 'mem-retention',
};

/** A typed integer within [min, max]; blank is invalid (Number('') would be 0). */
function inRange(raw: string, min: number, max: number): boolean {
  const v = Number(raw);
  return raw.trim() !== '' && Number.isInteger(v) && v >= min && v <= max;
}

function MemoryForm({ memory, appId, onSubmit, onCancel, onDirtyChange, readOnly = false }: MemoryFormProps) {
  const { t } = useTranslation('common');
  const isEditing = !!memory;
  const [name, setName] = useState(memory?.name ?? '');
  const [description, setDescription] = useState(memory?.description ?? '');
  const [scope, setScope] = useState<MemoryScope>(memory?.scope ?? 'user');
  const [defaultAccess, setDefaultAccess] = useState<MemoryAccess>(memory?.default_access ?? 'read_write');
  const [vectorDb, setVectorDb] = useState<MemoryVectorDbType>(memory?.vector_db_type ?? 'PGVECTOR');
  const [embeddingId, setEmbeddingId] = useState(memory ? String(memory.embedding_service_id) : '');
  const [aiServiceId, setAiServiceId] = useState(memory?.ai_service_id ? String(memory.ai_service_id) : '');
  // On create the default prompt is preloaded (editable) and sent explicitly: the backend never substitutes it.
  const [prompt, setPrompt] = useState(memory?.extraction_prompt ?? '');
  const [recallK, setRecallK] = useState(String(memory?.recall_k ?? 5));
  const [writeEvery, setWriteEvery] = useState(String(memory?.write_every_n_turns ?? 5));
  const [idleFlush, setIdleFlush] = useState(String(memory?.idle_flush_hours ?? 1));
  const [retention, setRetention] = useState(String(memory?.context_retention_days ?? 7));

  const [embeddings, setEmbeddings] = useState<EmbeddingService[]>([]);
  const [aiServices, setAiServices] = useState<AIService[]>([]);
  const [submitAttempted, setSubmitAttempted] = useState(false);
  const [serverError, setServerError] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const serverErrorRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (serverError) serverErrorRef.current?.focus();
  }, [serverError]);

  useEffect(() => {
    apiService.getEmbeddingServices(appId).then(setEmbeddings).catch(() => setEmbeddings([]));
    apiService.getAIServices(appId).then(setAiServices).catch(() => setAiServices([]));
  }, [appId]);

  const [defaultPromptLoaded, setDefaultPromptLoaded] = useState(isEditing);
  useEffect(() => {
    if (isEditing) return;
    apiService.getMemoryDefaultPrompt(appId)
      // Keep what the user already typed while the default was loading.
      .then((res) => setPrompt((prev) => prev || res.extraction_prompt))
      .catch(() => undefined)
      .finally(() => setDefaultPromptLoaded(true));
  }, [appId, isEditing]);

  // Unsaved changes = values differ from the ones the form opened with (the preloaded default is not a change).
  const snapshot = JSON.stringify({ name, description, scope, defaultAccess, vectorDb, embeddingId, aiServiceId, prompt, recallK, writeEvery, idleFlush, retention });
  const [initialSnapshot, setInitialSnapshot] = useState(isEditing ? snapshot : '');
  useEffect(() => {
    if (defaultPromptLoaded) setInitialSnapshot((prev) => (prev === '' ? snapshot : prev));
  }, [defaultPromptLoaded, snapshot]);
  const isDirty = initialSnapshot !== '' && snapshot !== initialSnapshot;
  useEffect(() => {
    onDirtyChange?.(isDirty);
  }, [isDirty, onDirtyChange]);

  const errors: Partial<Record<FieldKey, string>> = {};
  const trimmedName = name.trim();
  if (!trimmedName) errors.name = t('memoryForm.validation.nameRequired');
  else if (trimmedName.length > 100 || !NAME_RE.test(trimmedName)) errors.name = t('memoryForm.validation.nameInvalid');
  if (!embeddingId) errors.embedding = t('memoryForm.validation.embeddingRequired');
  const trimmedPrompt = prompt.trim();
  if (!trimmedPrompt || trimmedPrompt.length > MAX_PROMPT) errors.prompt = t('memoryForm.validation.promptInvalid');
  if (!inRange(recallK, 1, 20)) errors.recallK = t('memoryForm.validation.recallK');
  if (!inRange(writeEvery, 1, 100)) errors.writeEvery = t('memoryForm.validation.writeEvery');
  if (!inRange(idleFlush, 0, 48)) errors.idleFlush = t('memoryForm.validation.idleFlushHours');
  if (!inRange(retention, 3, 365)) errors.retention = t('memoryForm.validation.contextRetentionDays');
  const shown = submitAttempted ? errors : {};

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (readOnly) return;
    setSubmitAttempted(true);
    const first = (Object.keys(errors) as FieldKey[])[0];
    if (first) {
      document.getElementById(FIELD_IDS[first])?.focus();
      return;
    }
    setServerError(null);
    setIsSubmitting(true);
    try {
      await onSubmit({
        name: trimmedName,
        description: description.trim() || null,
        scope,
        default_access: defaultAccess,
        vector_db_type: vectorDb,
        embedding_service_id: Number(embeddingId),
        ai_service_id: aiServiceId ? Number(aiServiceId) : null,
        extraction_prompt: trimmedPrompt,
        recall_k: Number(recallK),
        write_every_n_turns: Number(writeEvery),
        idle_flush_hours: Number(idleFlush),
        context_retention_days: Number(retention),
      });
    } catch (err) {
      setServerError(err instanceof Error && err.message ? err.message : t('memoriesPage.saveFailed'));
    } finally {
      setIsSubmitting(false);
    }
  };

  const embeddingOptions = selectableServiceOptions(embeddings, memory?.embedding_service_id ?? null);
  const aiOptions = selectableServiceOptions(aiServices, memory?.ai_service_id ?? null);
  const locked = isSubmitting || readOnly;
  const inheriting = memory ? memory.agents.filter((a) => a.access == null).length : 0;
  const showAccessWarning = isEditing && memory && defaultAccess !== memory.default_access && inheriting > 0;
  const immutableHelp = isEditing ? t('memoryForm.immutableHelp') : undefined;

  return (
    <form onSubmit={handleSubmit} className="space-y-6" noValidate>
      {serverError && (
        <div ref={serverErrorRef} tabIndex={-1} className="scroll-mt-4 rounded-lg outline-none">
          <Alert type="error" title={t('memoriesPage.saveFailed')} message={serverError} />
        </div>
      )}

      <FormField
        id="mem-name"
        label={t('memoryForm.name')}
        value={name}
        maxLength={100}
        onChange={(e) => setName(e.target.value)}
        disabled={isSubmitting}
        readOnly={readOnly}
        required
        error={shown.name}
      />
      <FormField
        id="mem-description"
        label={t('memoryForm.description')}
        helpText={t('memoryForm.descriptionHelp')}
        value={description}
        maxLength={2000}
        onChange={(e) => setDescription(e.target.value)}
        disabled={isSubmitting}
        readOnly={readOnly}
      />

      <FormSelect
        id="mem-scope"
        label={t('memoryForm.scope')}
        value={scope}
        onChange={(e) => setScope(e.target.value as MemoryScope)}
        options={SCOPES.map((s) => ({ value: s, label: t(`memoriesPage.scopes.${s}`) }))}
        disabled={locked || isEditing}
        helpText={immutableHelp ?? t(`memoryForm.scopeHelp.${scope}`)}
      />
      <FormSelect
        id="mem-default-access"
        label={t('memoryForm.defaultAccess')}
        value={defaultAccess}
        onChange={(e) => setDefaultAccess(e.target.value as MemoryAccess)}
        options={MEMORY_ACCESS.map((a) => ({ value: a, label: t(`memoryForm.access.${a}`) }))}
        disabled={locked}
        helpText={t('memoryForm.defaultAccessHelp')}
      />
      {showAccessWarning && (
        <Alert
          type="warning"
          polite
          message={
            t('memoryForm.defaultAccessChange', { count: inheriting }) +
            (canWrite(memory.default_access) && !canWrite(defaultAccess) ? ` ${t('memoryForm.defaultAccessDropsTurns')}` : '')
          }
        />
      )}
      <FormSelect
        id="mem-vector-db"
        label={t('memoryForm.vectorDb')}
        value={vectorDb}
        onChange={(e) => setVectorDb(e.target.value as MemoryVectorDbType)}
        options={VECTOR_DBS.map((v) => ({ value: v, label: v }))}
        disabled={locked || isEditing}
        helpText={immutableHelp}
      />
      <FormSelect
        id="mem-embedding"
        label={t('memoryForm.embeddingService')}
        value={embeddingId}
        onChange={(e) => setEmbeddingId(e.target.value)}
        options={[
          { value: '', label: t('memoryForm.selectEmbedding') },
          ...embeddingOptions.map((s) => ({
            value: String(s.service_id),
            label: serviceOptionLabel(s, `${s.name} (${s.provider})`),
          })),
        ]}
        disabled={locked || isEditing}
        required
        error={shown.embedding}
        helpText={immutableHelp}
      />
      <FormSelect
        id="mem-ai-service"
        label={t('memoryForm.aiService')}
        value={aiServiceId}
        onChange={(e) => setAiServiceId(e.target.value)}
        options={[
          { value: '', label: t('memoryForm.aiServiceAgent') },
          ...aiOptions.map((s) => ({
            value: String(s.service_id),
            label: serviceOptionLabel(s, `${s.name} (${s.provider} · ${s.model_name})`),
          })),
        ]}
        disabled={locked}
        helpText={t('memoryForm.aiServiceHelp')}
      />

      <FormTextArea
        id="mem-prompt"
        label={t('memoryForm.extractionPrompt')}
        rows={8}
        maxLength={MAX_PROMPT}
        value={prompt}
        onChange={(e) => setPrompt(e.target.value)}
        disabled={locked}
        required
        error={shown.prompt}
        helpText={t('memoryForm.extractionPromptHelp')}
      />

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <FormField
          id="mem-recall-k"
          type="number"
          label={t('memoryForm.recallK')}
          min={1}
          max={20}
          step={1}
          value={recallK}
          onChange={(e) => setRecallK(e.target.value)}
          disabled={isSubmitting}
        readOnly={readOnly}
          error={shown.recallK}
        />
        <FormField
          id="mem-write-every"
          type="number"
          label={t('memoryForm.writeEvery')}
          min={1}
          max={100}
          step={1}
          value={writeEvery}
          onChange={(e) => setWriteEvery(e.target.value)}
          disabled={isSubmitting}
        readOnly={readOnly}
          error={shown.writeEvery}
        />
        <FormField
          id="mem-idle-flush"
          type="number"
          label={t('memoryForm.idleFlushHours')}
          helpText={t('memoryForm.idleFlushHoursHelp')}
          min={0}
          max={48}
          step={1}
          value={idleFlush}
          onChange={(e) => setIdleFlush(e.target.value)}
          disabled={isSubmitting}
          readOnly={readOnly}
          error={shown.idleFlush}
        />
        <FormField
          id="mem-retention"
          type="number"
          label={t('memoryForm.contextRetentionDays')}
          helpText={t('memoryForm.contextRetentionDaysHelp')}
          min={3}
          max={365}
          step={1}
          value={retention}
          onChange={(e) => setRetention(e.target.value)}
          disabled={isSubmitting}
          readOnly={readOnly}
          error={shown.retention}
        />
      </div>

      {readOnly ? (
        <div className="flex justify-end border-t border-line pt-4 dark:border-line-dark">
          <ButtonApp label={t('memoriesPage.back')} type="button" onClick={onCancel} variant="secondary" size="medium" />
        </div>
      ) : (
        <FormActions
          onCancel={onCancel}
          isSubmitting={isSubmitting}
          isEditing={isEditing}
          submitDisabled={isEditing && !isDirty}
        />
      )}
    </form>
  );
}

export default MemoryForm;
