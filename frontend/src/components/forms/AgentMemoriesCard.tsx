import { Brain } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import type { MemoryAccess, MemoryScope } from '../../core/types';
import Alert from '../ui/Alert';
import { ButtonApp } from '../ui/ButtonApp';
import { ButtonCard } from '../ui/ButtonCard';
import { CardApp } from '../ui/CardApp';
import { FormCheckbox, FormField, FormSelect, FormTextArea } from '../ui/FormField';
import { MEMORY_ACCESS, canRead, canWrite, effectiveAccess } from './agentMemories';

export interface AgentMemoryOption {
  memory_id: number;
  name: string;
  scope: MemoryScope;
  description?: string | null;
  recall_k?: number;
  write_every_n_turns?: number;
  idle_flush_hours?: number;
  context_retention_days?: number;
  default_access?: MemoryAccess;
}

export interface AgentMemoryLink {
  memory_id: number;
  /** Override of the recall tool description; '' = inherit the memory's own description. */
  description: string;
  /** Per-agent overrides; null/undefined = inherit the memory's value. */
  recall_k?: number | null;
  write_every_n_turns?: number | null;
  idle_flush_hours?: number | null;
  context_retention_days?: number | null;
  /** null/undefined = inherit the memory's default access. */
  access?: MemoryAccess | null;
}

/** Same limit as the backend (`description` 1..1000 after stripping). */
export const MEMORY_LINK_DESCRIPTION_MAX = 1000;
const RECALL_K_MAX = 20;
const WRITE_EVERY_MAX = 100;
const IDLE_FLUSH_MAX = 48;
const RETENTION_MIN = 3;
const RETENTION_MAX = 365;

/** DOM id of the textarea the form focuses when a description is missing (the first blank one). */
export const FIRST_BLANK_MEMORY_DESCRIPTION_ID = 'memory_description';

/** DOM id of the access select the form focuses when a link needs conversation memory (the first blocked one). */
export const FIRST_BLOCKED_MEMORY_ACCESS_ID = 'memory_access';

/** Clamp a typed integer to the backend's range; blank -> null (inherit). */
export function parseOverride(value: string, max: number, min = 1): number | null {
  const n = Number.parseInt(value, 10);
  if (Number.isNaN(n)) return null;
  return Math.max(min, Math.min(max, n));
}

interface AgentMemoriesCardProps {
  readonly memories: readonly AgentMemoryOption[];
  readonly links: readonly AgentMemoryLink[];
  readonly memoryEnabled: boolean;
  /** Conversation memory (`has_memory`): memories can only be written from conversations. */
  readonly hasMemory: boolean;
  /** Shows the "description required" error on blank descriptions (after a save attempt). */
  readonly showErrors: boolean;
  /** Shows the "needs conversation memory" error on explicit write links (after a save attempt). */
  readonly showAccessErrors: boolean;
  readonly onChange: (links: AgentMemoryLink[]) => void;
  /** Check/uncheck a memory (the parent keeps the unchecked override so re-checking restores it). */
  readonly onToggle: (memoryId: number) => void;
  readonly onEnabledChange: (enabled: boolean) => void;
  readonly onManage: () => void;
}

/** Pick the shared memories an agent can recall, each with the description its recall tool shows the model. */
function AgentMemoriesCard({
  memories, links, memoryEnabled, hasMemory, showErrors, showAccessErrors, onChange, onToggle, onEnabledChange, onManage,
}: AgentMemoriesCardProps) {
  const { t } = useTranslation('common');
  const byId = new Map(links.map((l) => [l.memory_id, l]));
  const selected = memories.filter((m) => byId.has(m.memory_id));
  const accessOf = (m: AgentMemoryOption) => effectiveAccess(byId.get(m.memory_id)?.access, m.default_access);
  // A blank description only matters where the recall tool exists (effective read).
  const isMissing = (m: AgentMemoryOption) =>
    canRead(accessOf(m)) && !byId.get(m.memory_id)?.description.trim() && !m.description?.trim();
  const firstBlankId = selected.find(isMissing)?.memory_id;
  // TODO(memory-stateless-write): allow write without conversation
  const isBlocked = (m: AgentMemoryOption) => {
    const access = byId.get(m.memory_id)?.access;
    return !hasMemory && access != null && canWrite(access);
  };
  const firstBlockedId = selected.find(isBlocked)?.memory_id;

  const setLink = (memoryId: number, patch: Partial<AgentMemoryLink>) =>
    onChange(links.map((l) => (l.memory_id === memoryId ? { ...l, ...patch } : l)));

  return (
    <CardApp
      titulo={t('agentFormPage.memories.title')}
      icon={Brain}
      subtitulo={t('agentFormPage.memories.subtitle')}
    >
      {memories.length === 0 ? (
        <div className="text-center py-8">
          <div className="w-16 h-16 rounded-full bg-bronze-bg-soft dark:bg-bronze-bg-soft-dark flex items-center justify-center mx-auto mb-4">
            <Brain className="w-8 h-8 text-bronze dark:text-bronze-dark" aria-hidden="true" />
          </div>
          <h4 className="text-lg font-medium text-fg dark:text-fg-dark mb-2">
            {t('agentFormPage.memories.emptyTitle')}
          </h4>
          <p className="text-fg-tertiary dark:text-fg-tertiary-dark mb-4">
            {t('agentFormPage.memories.emptyDescription')}
          </p>
          <ButtonApp
            label={t('agentFormPage.memories.manage')}
            onClick={onManage}
            variant="primary"
            size="medium"
            icon={<Brain className="w-4 h-4" aria-hidden="true" />}
            className="mx-auto mb-4"
          />
        </div>
      ) : (
        <>
          <FormCheckbox
            id="memory_enabled"
            variant="toggle"
            label={t('agentFormPage.memories.enabled')}
            helpText={t('agentFormPage.memories.enabledHelp')}
            checked={memoryEnabled}
            onChange={(e) => onEnabledChange(e.target.checked)}
            className="mb-4"
            ariaDescribedBy={hasMemory ? undefined : 'memory_requires_conversational'}
          />

          {!hasMemory && (
            <div id="memory_requires_conversational" className="mb-4">
              <Alert type="warning" polite message={t('agentFormPage.memories.requiresConversational')} />
            </div>
          )}

          <div role="group" aria-label={t('agentFormPage.memories.title')} className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
            {memories.map((memory) => (
              <ButtonCard
                key={memory.memory_id}
                onClick={() => onToggle(memory.memory_id)}
                ariaLabel={t('agentFormPage.memories.selectMemory', { name: memory.name })}
                variant="selectable-check"
                selected={byId.has(memory.memory_id)}
                checkboxLabel={memory.name}
                checkboxHelpText={t(`memoriesPage.scopes.${memory.scope}`)}
                className="min-w-0 [overflow-wrap:anywhere]"
              />
            ))}
          </div>

          {selected.length > 0 && (
            <div className="mt-6 space-y-4">
              <p id="memory_description_help" className="text-xs text-fg-secondary dark:text-fg-secondary-dark">
                {t('agentFormPage.memories.descriptionHelp')}
              </p>
              {selected.map((memory) => {
                const link = byId.get(memory.memory_id);
                const blank = isMissing(memory);
                const eff = accessOf(memory);
                const blocked = showAccessErrors && isBlocked(memory);
                const inheritsWrite = !hasMemory && link?.access == null && memory.default_access === 'write';
                return (
                  <div key={memory.memory_id} className="border border-line dark:border-line-dark rounded-lg p-4 space-y-3">
                    <FormSelect
                      id={blocked && memory.memory_id === firstBlockedId ? FIRST_BLOCKED_MEMORY_ACCESS_ID : `memory_access_${memory.memory_id}`}
                      label={t('agentFormPage.memories.accessLabel', { name: memory.name })}
                      value={link?.access ?? ''}
                      onChange={(e) => setLink(memory.memory_id, { access: e.target.value ? (e.target.value as MemoryAccess) : null })}
                      options={[
                        {
                          value: '',
                          label: t('agentFormPage.memories.accessInherit', {
                            access: t(`memoryForm.access.${memory.default_access ?? 'read_write'}`),
                          }),
                        },
                        ...MEMORY_ACCESS.map((value) => ({
                          value,
                          label: t(`memoryForm.access.${value}`),
                          // TODO(memory-stateless-write): allow write without conversation
                          disabled: !hasMemory && canWrite(value),
                        })),
                      ]}
                      helpText={hasMemory ? undefined : t('agentFormPage.memories.accessNeedsConversation')}
                      error={blocked ? t('agentFormPage.validation.memoryAccessNeedsConversation') : undefined}
                    />
                    {inheritsWrite && (
                      <Alert type="warning" polite message={t('agentFormPage.memories.inheritedWriteNoEffect')} />
                    )}
                    {canRead(eff) && (
                    <FormTextArea
                      id={showErrors && memory.memory_id === firstBlankId ? FIRST_BLANK_MEMORY_DESCRIPTION_ID : `memory_description_${memory.memory_id}`}
                      label={t('agentFormPage.memories.descriptionLabel', { name: memory.name })}
                      value={link?.description ?? ''}
                      placeholder={memory.description?.trim() || t('agentFormPage.memories.descriptionPlaceholderEmpty')}
                      onChange={(e) => setLink(memory.memory_id, { description: e.target.value })}
                      maxLength={MEMORY_LINK_DESCRIPTION_MAX}
                      ariaDescribedBy="memory_description_help"
                      helpText={memory.description?.trim()
                        ? t('agentFormPage.memories.descriptionDefault', { description: memory.description.trim() })
                        : t('agentFormPage.memories.descriptionPlaceholderEmpty')}
                      rows={2}
                      ariaInvalid={showErrors && blank}
                      error={showErrors && blank ? t('agentFormPage.validation.memoryDescriptionRequired') : undefined}
                    />
                    )}
                    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                      {canRead(eff) && (
                      <FormField
                        id={`memory_recall_k_${memory.memory_id}`}
                        type="number"
                        label={t('memoryForm.recallK')}
                        min={1}
                        max={RECALL_K_MAX}
                        step={1}
                        value={link?.recall_k ?? ''}
                        placeholder={String(memory.recall_k ?? 5)}
                        onChange={(e) => setLink(memory.memory_id, {
                          recall_k: parseOverride(e.target.value, RECALL_K_MAX),
                        })}
                        helpText={t('agentFormPage.memories.recallKHelp', { value: memory.recall_k ?? 5 })}
                      />
                      )}
                      {canWrite(eff) && (
                      <FormField
                        id={`memory_write_every_${memory.memory_id}`}
                        type="number"
                        label={t('memoryForm.writeEvery')}
                        min={1}
                        max={WRITE_EVERY_MAX}
                        step={1}
                        value={link?.write_every_n_turns ?? ''}
                        placeholder={String(memory.write_every_n_turns ?? 5)}
                        onChange={(e) => setLink(memory.memory_id, {
                          write_every_n_turns: parseOverride(e.target.value, WRITE_EVERY_MAX),
                        })}
                        helpText={t('agentFormPage.memories.writeEveryHelp', { value: memory.write_every_n_turns ?? 5 })}
                      />
                      )}
                      {canWrite(eff) && (
                      <FormField
                        id={`memory_idle_flush_${memory.memory_id}`}
                        type="number"
                        label={t('memoryForm.idleFlushHours')}
                        min={0}
                        max={IDLE_FLUSH_MAX}
                        step={1}
                        value={link?.idle_flush_hours ?? ''}
                        placeholder={String(memory.idle_flush_hours ?? 1)}
                        onChange={(e) => setLink(memory.memory_id, {
                          idle_flush_hours: parseOverride(e.target.value, IDLE_FLUSH_MAX, 0),
                        })}
                        helpText={t('agentFormPage.memories.idleFlushHelp', { value: memory.idle_flush_hours ?? 1 })}
                      />
                      )}
                      {canWrite(eff) && (
                      <FormField
                        id={`memory_retention_${memory.memory_id}`}
                        type="number"
                        label={t('memoryForm.contextRetentionDays')}
                        min={RETENTION_MIN}
                        max={RETENTION_MAX}
                        step={1}
                        value={link?.context_retention_days ?? ''}
                        placeholder={String(memory.context_retention_days ?? 7)}
                        onChange={(e) => setLink(memory.memory_id, {
                          context_retention_days: parseOverride(e.target.value, RETENTION_MAX),
                        })}
                        onBlur={() => {
                          const v = link?.context_retention_days;
                          if (v != null) setLink(memory.memory_id, { context_retention_days: Math.max(RETENTION_MIN, v) });
                        }}
                        helpText={t('agentFormPage.memories.retentionHelp', { value: memory.context_retention_days ?? 7 })}
                      />
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </>
      )}
    </CardApp>
  );
}

export default AgentMemoriesCard;
