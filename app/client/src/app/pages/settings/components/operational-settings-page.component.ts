// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { CommonModule } from '@angular/common';
import { Component, OnDestroy, OnInit, computed, inject, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { FormsModule } from '@angular/forms';
import { ActivatedRoute } from '@angular/router';

import {
  AdvancedRuntimeSettings,
  DataRuntimeSettings,
  GeneralRuntimeSettings,
  IntegrationRuntimeSettings,
  MatchingRuntimeSettings,
  RuntimeSettingsCategory,
  RuntimeSettingsUpdateRequest,
  RuntimeSettingsValues,
} from '../../../core/models/settings';
import { NotificationService } from '../../../core/services/notification.service';
import { RuntimeSettingsStateService } from '../../../core/state/settings-state.service';
import {
  StatusMessageComponent,
  resolveStatusTone,
} from '../../../components/status-message/status-message.component';
import { formatUnknownError } from '../../../core/utils';
import { formatAppDateTime } from '../../../core/utils/date-formatting';

type RuntimeCategorySettings =
  | GeneralRuntimeSettings
  | DataRuntimeSettings
  | IntegrationRuntimeSettings
  | MatchingRuntimeSettings
  | AdvancedRuntimeSettings;

type SettingFieldKind = 'number' | 'boolean' | 'email' | 'text' | 'select';

type SettingOption = {
  value: string;
  label: string;
};

type SettingFieldDescriptor = {
  key: string;
  label: string;
  help: string;
  scope: string;
  kind: SettingFieldKind;
  min?: number;
  max?: number;
  step?: number;
  unit?: string;
  options?: readonly SettingOption[];
};

type SettingsSectionDefinition = {
  title: string;
  description: string;
  fields: readonly SettingFieldDescriptor[];
};

export const SETTINGS_SECTION_DEFINITIONS: Record<
  RuntimeSettingsCategory,
  SettingsSectionDefinition
> = {
  general: {
    title: 'General',
    description: 'Application-wide runtime behavior.',
    fields: [
      {
        key: 'polling_interval',
        label: 'Job polling interval',
        help: 'How often newly started background jobs ask clients to poll for status.',
        scope: 'Jobs',
        kind: 'number',
        min: 0.25,
        max: 60,
        step: 0.25,
        unit: 'seconds',
      },
      {
        key: 'llm_output_token_limit',
        label: 'LLM output token limit',
        help: 'Maximum tokens a model may generate per request, including reasoning. Raise it if a model returns empty or truncated output. A smaller maximum reported by the model still applies.',
        scope: 'LLM runtime',
        kind: 'number',
        min: 256,
        max: 1000000,
        step: 256,
        unit: 'tokens',
      },
      {
        key: 'max_concurrent_clinical_jobs',
        label: 'Maximum concurrent DILI analyses',
        help: 'Additional analyses wait in a queue. Local Ollama processes requests one at a time, so higher values mainly help cloud providers.',
        scope: 'Jobs',
        kind: 'number',
        min: 1,
        max: 8,
        step: 1,
        unit: 'analyses',
      },
    ],
  },
  data: {
    title: 'Data Processing',
    description: 'Ingestion, concurrency, and language detection.',
    fields: [
      { key: 'drug_name_min_length', label: 'Minimum drug-name length', help: 'Shortest normalized drug name accepted during ingestion.', scope: 'Ingestion', kind: 'number', min: 1, max: 200, step: 1, unit: 'characters' },
      { key: 'drug_name_max_length', label: 'Maximum drug-name length', help: 'Longest normalized drug name accepted during ingestion.', scope: 'Ingestion', kind: 'number', min: 1, max: 1000, step: 1, unit: 'characters' },
      { key: 'drug_name_max_tokens', label: 'Maximum drug-name tokens', help: 'Maximum whitespace-delimited tokens in a drug-name candidate.', scope: 'Ingestion', kind: 'number', min: 1, max: 64, step: 1, unit: 'tokens' },
      { key: 'text_extraction_batch_size', label: 'Text extraction batch size', help: 'Number of extraction items processed together.', scope: 'Session pipeline', kind: 'number', min: 1, max: 128, step: 1, unit: 'items' },
      { key: 'text_extraction_max_concurrency', label: 'Text extraction concurrency', help: 'Maximum extraction tasks running at the same time.', scope: 'Session pipeline', kind: 'number', min: 1, max: 64, step: 1, unit: 'tasks' },
      { key: 'retrieval_batch_size', label: 'Retrieval batch size', help: 'Number of retrieval items processed together.', scope: 'Session pipeline', kind: 'number', min: 1, max: 128, step: 1, unit: 'items' },
      { key: 'retrieval_max_concurrency', label: 'Retrieval concurrency', help: 'Maximum retrieval tasks running at the same time.', scope: 'Session pipeline', kind: 'number', min: 1, max: 64, step: 1, unit: 'tasks' },
      { key: 'clinical_assessment_batch_size', label: 'Clinical assessment batch size', help: 'Number of clinical assessment items processed together.', scope: 'Session pipeline', kind: 'number', min: 1, max: 128, step: 1, unit: 'items' },
      { key: 'clinical_assessment_max_concurrency', label: 'Clinical assessment concurrency', help: 'Maximum clinical assessment tasks running at the same time.', scope: 'Session pipeline', kind: 'number', min: 1, max: 64, step: 1, unit: 'tasks' },
      { key: 'min_best_score', label: 'Minimum language score', help: 'Minimum score required before a language candidate is considered.', scope: 'Language detection', kind: 'number', min: 0, max: 100, step: 0.1, unit: 'score' },
      { key: 'high_confidence_min_score', label: 'High-confidence score', help: 'Minimum score for a high-confidence language result.', scope: 'Language detection', kind: 'number', min: 0, max: 100, step: 0.1, unit: 'score' },
      { key: 'high_confidence_min_margin', label: 'High-confidence margin', help: 'Minimum lead over the second-ranked language for high confidence.', scope: 'Language detection', kind: 'number', min: 0, max: 100, step: 0.1, unit: 'score' },
      { key: 'moderate_confidence_min_score', label: 'Moderate-confidence score', help: 'Minimum score for a moderate-confidence language result.', scope: 'Language detection', kind: 'number', min: 0, max: 100, step: 0.1, unit: 'score' },
      { key: 'moderate_confidence_min_margin', label: 'Moderate-confidence margin', help: 'Minimum lead over the second-ranked language for moderate confidence.', scope: 'Language detection', kind: 'number', min: 0, max: 100, step: 0.1, unit: 'score' },
    ],
  },
  integrations: {
    title: 'Integrations',
    description: 'LiverTox, RxNav, and terminology sources.',
    fields: [
      { key: 'ncbi_contact_email', label: 'NCBI developer contact email', help: 'Optional. When set to a real address, it is sent to NCBI as contact identity for LiverTox and combined source updates; otherwise requests identify the application by tool name only.', scope: 'NCBI / LiverTox', kind: 'email' },
      { key: 'livertox_download_timeout', label: 'LiverTox download timeout', help: 'Maximum wait for a LiverTox download request.', scope: 'LiverTox', kind: 'number', min: 1, max: 3600, step: 1, unit: 'seconds' },
      { key: 'livertox_archive', label: 'LiverTox archive name', help: 'Archive filename used for the LiverTox source bundle.', scope: 'LiverTox', kind: 'text' },
      { key: 'livertox_yield_interval', label: 'LiverTox yield interval', help: 'Progress interval used while processing LiverTox records.', scope: 'LiverTox', kind: 'number', min: 1, max: 10000, step: 1, unit: 'records' },
      { key: 'livertox_skip_deterministic_ratio', label: 'Deterministic-skip ratio', help: 'Share of records allowed to skip model-assisted processing.', scope: 'LiverTox', kind: 'number', min: 0, max: 1, step: 0.01, unit: 'ratio' },
      { key: 'livertox_monograph_max_workers', label: 'LiverTox worker count', help: 'Maximum workers used for monograph processing.', scope: 'LiverTox', kind: 'number', min: 1, max: 64, step: 1, unit: 'workers' },
      { key: 'rxnav_request_timeout', label: 'RxNav request timeout', help: 'Maximum wait for an individual RxNav request.', scope: 'RxNav', kind: 'number', min: 1, max: 120, step: 1, unit: 'seconds' },
      { key: 'terminology_download_timeout', label: 'Terminology download timeout', help: 'Maximum wait for RxNorm, ChEMBL, and Swissmedic downloads.', scope: 'Terminology sources', kind: 'number', min: 10, max: 3600, step: 1, unit: 'seconds' },
      { key: 'drugcentral_enabled', label: 'DrugCentral', help: 'International names and identifiers (CC BY-SA 4.0). Imported locally, never bundled.', scope: 'Terminology sources', kind: 'boolean' },
      { key: 'drugcentral_host', label: 'DrugCentral host', help: 'Read-only DrugCentral PostgreSQL server. The default is the public instance.', scope: 'Terminology sources', kind: 'text' },
      { key: 'drugcentral_port', label: 'DrugCentral port', help: 'DrugCentral PostgreSQL port.', scope: 'Terminology sources', kind: 'number', min: 1, max: 65535, step: 1, unit: 'port' },
      { key: 'drugcentral_database', label: 'DrugCentral database', help: 'DrugCentral database name.', scope: 'Terminology sources', kind: 'text' },
      { key: 'drugcentral_user', label: 'DrugCentral user', help: 'Read-only DrugCentral user.', scope: 'Terminology sources', kind: 'text' },
      { key: 'chembl_enabled', label: 'ChEMBL', help: 'INN, BAN, JAN, and trade-name synonyms with salt hierarchy (CC BY-SA 3.0).', scope: 'Terminology sources', kind: 'boolean' },
      { key: 'chembl_max_phase', label: 'ChEMBL clinical phase', help: 'Import molecules whose highest clinical phase equals this value; 4 means approved drugs.', scope: 'Terminology sources', kind: 'number', min: 1, max: 4, step: 1, unit: 'phase' },
      { key: 'swissmedic_enabled', label: 'Swissmedic', help: 'Swiss authorised products and Latin ingredient names (open use with attribution).', scope: 'Terminology sources', kind: 'boolean' },
    ],
  },
  matching: {
    title: 'Drug Matching',
    description: 'Spelling correction and RxNav fallback.',
    fields: [
      { key: 'fuzzy_min_query_length', label: 'Minimum spelling-correction length', help: 'Shorter inputs are matched exactly only; abbreviations and research codes never use spelling correction.', scope: 'Spelling correction', kind: 'number', min: 3, max: 32, step: 1, unit: 'characters' },
      { key: 'fuzzy_short_name_length', label: 'Short-name threshold', help: 'Inputs shorter than this use the short-name edit bound.', scope: 'Spelling correction', kind: 'number', min: 3, max: 64, step: 1, unit: 'characters' },
      { key: 'fuzzy_short_max_distance', label: 'Short-name edit bound', help: 'Maximum edits accepted for short names.', scope: 'Spelling correction', kind: 'number', min: 0, max: 4, step: 1, unit: 'edits' },
      { key: 'fuzzy_long_max_distance', label: 'Long-name edit bound', help: 'Maximum edits accepted for longer names.', scope: 'Spelling correction', kind: 'number', min: 0, max: 4, step: 1, unit: 'edits' },
      { key: 'fuzzy_min_margin', label: 'Runner-up margin', help: 'Extra edits the next-closest drug must need. Closer look-alikes leave the name ambiguous for review.', scope: 'Spelling correction', kind: 'number', min: 1, max: 4, step: 1, unit: 'edits' },
      { key: 'fuzzy_shortlist_size', label: 'Candidate shortlist size', help: 'Aliases scored per input after the trigram prefilter.', scope: 'Spelling correction', kind: 'number', min: 5, max: 500, step: 1, unit: 'aliases' },
      { key: 'resolution_cache_limit', label: 'Resolution cache size', help: 'Resolved names kept in memory per terminology revision.', scope: 'Resolver', kind: 'number', min: 1, max: 2000000, step: 1, unit: 'entries' },
      { key: 'external_fallback_enabled', label: 'RxNav fallback', help: 'Ask RxNav when the local terminology cannot resolve a name. Only verified RxNav relations are stored.', scope: 'RxNav fallback', kind: 'boolean' },
      { key: 'external_max_requests_per_name', label: 'RxNav requests per name', help: 'Request budget for one unresolved name.', scope: 'RxNav fallback', kind: 'number', min: 1, max: 10, step: 1, unit: 'requests' },
      { key: 'external_negative_cache_days', label: 'Negative result lifetime', help: 'Days before a name RxNav could not resolve is asked again.', scope: 'RxNav fallback', kind: 'number', min: 1, max: 365, step: 1, unit: 'days' },
    ],
  },
  advanced: {
    title: 'Advanced',
    description: 'Timeouts and evidence limits.',
    fields: [
      { key: 'default_llm_timeout', label: 'Default LLM timeout', help: 'Base timeout used when a more specific budget does not apply.', scope: 'LLM runtime', kind: 'number', min: 1, max: 86400, step: 1, unit: 'seconds' },
      { key: 'parser_llm_timeout', label: 'Parser LLM timeout', help: 'Timeout budget used by new parser work.', scope: 'LLM runtime', kind: 'number', min: 1, max: 86400, step: 1, unit: 'seconds' },
      { key: 'disease_llm_timeout', label: 'Disease LLM timeout', help: 'Timeout budget used by new disease extraction work.', scope: 'LLM runtime', kind: 'number', min: 1, max: 86400, step: 1, unit: 'seconds' },
      { key: 'clinical_llm_timeout', label: 'Clinical LLM timeout', help: 'Timeout budget used by new clinical reasoning work.', scope: 'LLM runtime', kind: 'number', min: 1, max: 86400, step: 1, unit: 'seconds' },
      { key: 'livertox_llm_timeout', label: 'LiverTox LLM timeout', help: 'Timeout budget used by new LiverTox-assisted extraction work.', scope: 'LLM runtime', kind: 'number', min: 1, max: 86400, step: 1, unit: 'seconds' },
      { key: 'minimum_llm_timeout', label: 'Minimum LLM timeout', help: 'Lower bound applied when runtime timeout budgets are resolved.', scope: 'LLM runtime', kind: 'number', min: 1, max: 3600, step: 1, unit: 'seconds' },
      { key: 'cloud_llm_timeout_cap', label: 'Cloud LLM timeout cap', help: 'Upper timeout budget applied to new cloud-model operations.', scope: 'LLM runtime', kind: 'number', min: 1, max: 86400, step: 1, unit: 'seconds' },
      { key: 'local_llm_timeout_cap', label: 'Local LLM timeout cap', help: 'Upper timeout budget applied to new local-model operations.', scope: 'LLM runtime', kind: 'number', min: 1, max: 86400, step: 1, unit: 'seconds' },
      { key: 'ollama_server_start_timeout', label: 'Ollama startup timeout', help: 'Maximum wait for a newly started Ollama server.', scope: 'Ollama runtime', kind: 'number', min: 1, max: 3600, step: 1, unit: 'seconds' },
      { key: 'max_excerpt_length', label: 'Maximum evidence excerpt length', help: 'Maximum excerpt size used by runtime evidence processing.', scope: 'Evidence', kind: 'number', min: 500, max: 100000, step: 100, unit: 'characters' },
    ],
  },
};

function isRuntimeSettingsCategory(value: unknown): value is RuntimeSettingsCategory {
  return value === 'general'
    || value === 'data'
    || value === 'integrations'
    || value === 'matching'
    || value === 'advanced';
}

function categoryRecord(
  values: RuntimeSettingsValues,
  category: RuntimeSettingsCategory,
): Record<string, number | string | boolean> {
  return values[category] as unknown as Record<string, number | string | boolean>;
}

function isValidContactEmail(value: unknown): boolean {
  if (typeof value !== 'string') return false;
  const normalized = value.trim();
  if (normalized.length === 0) return true;
  if (normalized.length > 254 || /\s/.test(normalized)) return false;
  if (normalized.indexOf('@') !== normalized.lastIndexOf('@')) return false;
  const separator = normalized.indexOf('@');
  return separator > 0 && separator < normalized.length - 1;
}

function cloneValues(values: RuntimeSettingsValues): RuntimeSettingsValues {
  return {
    general: { ...values.general },
    data: { ...values.data },
    integrations: { ...values.integrations },
    matching: { ...values.matching },
    advanced: { ...values.advanced },
  };
}

export function validateRuntimeSettingsSection(
  category: RuntimeSettingsCategory,
  values: RuntimeSettingsValues,
): string {
  const record = categoryRecord(values, category);
  for (const field of SETTINGS_SECTION_DEFINITIONS[category].fields) {
    const value = record[field.key];
    if (field.kind === 'number') {
      if (typeof value !== 'number' || !Number.isFinite(value)) return `${field.label} must be a number.`;
      if ((field.min !== undefined && value < field.min) || (field.max !== undefined && value > field.max)) {
        return `${field.label} is outside its allowed range.`;
      }
    } else if (field.kind === 'email' && !isValidContactEmail(value)) {
      return `${field.label} must be a valid email address.`;
    } else if (field.kind === 'text' && (typeof value !== 'string' || !value.trim())) {
      return `${field.label} cannot be empty.`;
    }
  }

  if (category === 'data' && values.data.drug_name_max_length < values.data.drug_name_min_length) {
    return 'Maximum drug-name length cannot be smaller than minimum drug-name length.';
  }
  if (category === 'data' && values.data.high_confidence_min_score < values.data.moderate_confidence_min_score) {
    return 'High-confidence score cannot be smaller than moderate-confidence score.';
  }
  if (category === 'data' && values.data.high_confidence_min_margin < values.data.moderate_confidence_min_margin) {
    return 'High-confidence margin cannot be smaller than moderate-confidence margin.';
  }
  if (category === 'advanced' && values.advanced.cloud_llm_timeout_cap < values.advanced.minimum_llm_timeout) {
    return 'Cloud LLM timeout cap cannot be smaller than the minimum timeout.';
  }
  if (category === 'advanced' && values.advanced.local_llm_timeout_cap < values.advanced.minimum_llm_timeout) {
    return 'Local LLM timeout cap cannot be smaller than the minimum timeout.';
  }
  return '';
}

const SETTINGS_AUTOSAVE_DELAY_MS = 400;

@Component({
  selector: 'app-operational-settings-page',
  standalone: true,
  imports: [CommonModule, FormsModule, StatusMessageComponent],
  templateUrl: './operational-settings-page.component.html',
  styleUrl: './operational-settings-page.component.scss',
})
export class OperationalSettingsPageComponent implements OnInit, OnDestroy {
  readonly settingsState = inject(RuntimeSettingsStateService);
  private readonly route = inject(ActivatedRoute);
  private readonly notifications = inject(NotificationService);

  readonly section = signal<RuntimeSettingsCategory>('general');
  readonly draft = signal<RuntimeSettingsValues | null>(null);
  readonly isSaving = signal(false);
  readonly isResetting = signal(false);
  readonly statusMessage = signal('');
  readonly statusTone = computed(() => resolveStatusTone(this.statusMessage()));
  readonly definition = computed(() => SETTINGS_SECTION_DEFINITIONS[this.section()]);
  readonly fields = computed(() => this.definition().fields);
  readonly validationMessage = computed(() => {
    const values = this.draft();
    return values ? validateRuntimeSettingsSection(this.section(), values) : '';
  });
  readonly isDirty = computed(() => {
    const saved = this.settingsState.data()?.values;
    const draft = this.draft();
    if (!saved || !draft) return false;
    return JSON.stringify(saved[this.section()]) !== JSON.stringify(draft[this.section()]);
  });
  readonly canPersist = computed(
    () => this.isDirty() && !this.isSaving() && !this.isResetting() && !this.validationMessage(),
  );
  readonly autoSaveStatus = computed(() => {
    if (!this.isDirty()) return '';
    if (this.validationMessage()) return 'Changes need attention before they can be saved.';
    return this.isSaving() ? 'Saving changes...' : 'Changes save automatically.';
  });
  readonly updatedAtLabel = computed(() => {
    const updatedAt = this.settingsState.data()?.updated_at;
    return updatedAt ? formatAppDateTime(updatedAt, updatedAt) : 'Not available';
  });
  private saveTimer: ReturnType<typeof setTimeout> | null = null;
  private leaving = false;

  constructor() {
    this.route.data
      .pipe(takeUntilDestroyed())
      .subscribe((data) => {
        const nextSection = data['settingsSection'];
        if (!isRuntimeSettingsCategory(nextSection)) return;
        const shouldPersistCurrentSection = this.canPersist();
        this.clearSaveTimer();
        if (shouldPersistCurrentSection) void this.persistChanges();
        this.section.set(nextSection);
        this.statusMessage.set('');
        this.syncDraft();
      });
  }

  async ngOnInit(): Promise<void> {
    await this.loadSettings(false);
  }

  ngOnDestroy(): void {
    this.leaving = true;
    const shouldPersistCurrentSection = this.canPersist();
    this.clearSaveTimer();
    if (shouldPersistCurrentSection) void this.persistChanges();
  }

  fieldValue(field: SettingFieldDescriptor): number | string | boolean | null {
    const values = this.draft();
    if (!values) return null;
    return categoryRecord(values, this.section())[field.key] ?? null;
  }

  updateField(field: SettingFieldDescriptor, rawValue: number | string | boolean | null): void {
    if (this.isSaving() || this.isResetting()) return;
    const current = this.draft();
    if (!current) return;
    let value: number | string | boolean;
    if (field.kind === 'number') {
      value = rawValue === null || rawValue === '' ? Number.NaN : Number(rawValue);
    } else if (field.kind === 'boolean') {
      value = Boolean(rawValue);
    } else {
      value = String(rawValue ?? '');
    }
    const category = this.section();
    const nextCategory = {
      ...categoryRecord(current, category),
      [field.key]: value,
    } as unknown as RuntimeCategorySettings;
    this.draft.set({ ...current, [category]: nextCategory } as RuntimeSettingsValues);
    this.statusMessage.set('');
    this.scheduleSave();
  }

  async retryLoad(): Promise<void> {
    await this.loadSettings(true);
  }

  async persistChanges(): Promise<void> {
    const values = this.draft();
    if (!values || !this.canPersist()) return;
    this.clearSaveTimer();
    const category = this.section();
    const payload = { [category]: { ...values[category] } } as RuntimeSettingsUpdateRequest;

    this.isSaving.set(true);
    try {
      await this.settingsState.update(payload);
      this.syncDraft();
      if (this.section() === category) {
        this.statusMessage.set('Settings saved and applied to new runtime work.');
      }
    } catch (error) {
      const message = formatUnknownError(error, 'Unable to save settings.');
      // A save started when leaving the page or switching section has no status line left to show it.
      if (this.leaving || this.section() !== category) {
        this.notifications.notify(`Settings were not saved: ${message}`, 'error');
      } else {
        this.statusMessage.set(message);
      }
    } finally {
      this.isSaving.set(false);
    }
  }

  async resetToDefaults(): Promise<void> {
    this.clearSaveTimer();
    if (this.isSaving() || this.isResetting()) return;
    this.isResetting.set(true);
    try {
      await this.settingsState.reset(this.section());
      this.syncDraft();
      this.statusMessage.set('Section reset to application defaults.');
    } catch (error) {
      this.statusMessage.set(formatUnknownError(error, 'Unable to reset settings.'));
    } finally {
      this.isResetting.set(false);
    }
  }

  private async loadSettings(force: boolean): Promise<void> {
    try {
      await this.settingsState.load(force);
      this.syncDraft();
      this.statusMessage.set('');
    } catch (error) {
      this.statusMessage.set(formatUnknownError(error, 'Unable to load settings.'));
    }
  }

  private syncDraft(): void {
    const values = this.settingsState.data()?.values;
    if (values) this.draft.set(cloneValues(values));
  }

  private scheduleSave(): void {
    this.clearSaveTimer();
    if (!this.isDirty() || this.validationMessage()) return;
    this.saveTimer = setTimeout(() => {
      this.saveTimer = null;
      void this.persistChanges();
    }, SETTINGS_AUTOSAVE_DELAY_MS);
  }

  private clearSaveTimer(): void {
    if (this.saveTimer === null) return;
    clearTimeout(this.saveTimer);
    this.saveTimer = null;
  }
}
