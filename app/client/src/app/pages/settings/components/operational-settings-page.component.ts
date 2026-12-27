// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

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
import { TranslatePipe } from '../../../core/i18n/translate.pipe';
import { MessageKey, t } from '../../../core/i18n/i18n';

type RuntimeCategorySettings =
  | GeneralRuntimeSettings
  | DataRuntimeSettings
  | IntegrationRuntimeSettings
  | MatchingRuntimeSettings
  | AdvancedRuntimeSettings;

type SettingFieldKind = 'number' | 'boolean' | 'email' | 'text';

type SettingFieldDescriptor = {
  key: string;
  label: MessageKey;
  help: MessageKey;
  scope: MessageKey;
  kind: SettingFieldKind;
  min?: number;
  max?: number;
  step?: number;
  unit?: MessageKey;
};

type SettingsSectionDefinition = {
  title: MessageKey;
  description: MessageKey;
  fields: readonly SettingFieldDescriptor[];
};

export const SETTINGS_SECTION_DEFINITIONS: Record<
  RuntimeSettingsCategory,
  SettingsSectionDefinition
> = {
  general: {
    title: 'settings.general',
    description: 'settings.applicationWideRuntimeBehavior',
    fields: [
      {
        key: 'polling_interval',
        label: 'settings.jobPollingInterval',
        help: 'settings.howOftenNewlyStartedBackgroundJobs',
        scope: 'settings.jobs',
        kind: 'number',
        min: 0.25,
        max: 60,
        step: 0.25,
        unit: 'settings.unit.seconds',
      },
      {
        key: 'llm_output_token_limit',
        label: 'settings.llmOutputTokenLimit',
        help: 'settings.maximumTokensAModelMayGenerate',
        scope: 'settings.llmRuntime',
        kind: 'number',
        min: 256,
        max: 1000000,
        step: 256,
        unit: 'settings.unit.tokens',
      },
      {
        key: 'max_concurrent_clinical_jobs',
        label: 'settings.maximumConcurrentDiliAnalyses',
        help: 'settings.additionalAnalysesWaitInAQueue',
        scope: 'settings.jobs',
        kind: 'number',
        min: 1,
        max: 8,
        step: 1,
        unit: 'settings.unit.analyses',
      },
    ],
  },
  data: {
    title: 'settings.dataProcessing',
    description: 'settings.ingestionConcurrencyAndLanguageDetection',
    fields: [
      { key: 'drug_name_min_length', label: 'settings.minimumDrugNameLength', help: 'settings.shortestNormalizedDrugNameAcceptedDuring', scope: 'settings.ingestion', kind: 'number', min: 1, max: 200, step: 1, unit: 'settings.unit.characters' },
      { key: 'drug_name_max_length', label: 'settings.maximumDrugNameLength', help: 'settings.longestNormalizedDrugNameAcceptedDuring', scope: 'settings.ingestion', kind: 'number', min: 1, max: 1000, step: 1, unit: 'settings.unit.characters' },
      { key: 'drug_name_max_tokens', label: 'settings.maximumDrugNameTokens', help: 'settings.maximumWhitespaceDelimitedTokensInA', scope: 'settings.ingestion', kind: 'number', min: 1, max: 64, step: 1, unit: 'settings.unit.tokens' },
      { key: 'text_extraction_batch_size', label: 'settings.textExtractionBatchSize', help: 'settings.numberOfExtractionItemsProcessedTogether', scope: 'settings.sessionPipeline', kind: 'number', min: 1, max: 128, step: 1, unit: 'settings.unit.items' },
      { key: 'text_extraction_max_concurrency', label: 'settings.textExtractionConcurrency', help: 'settings.maximumExtractionTasksRunningAtThe', scope: 'settings.sessionPipeline', kind: 'number', min: 1, max: 64, step: 1, unit: 'settings.unit.tasks' },
      { key: 'retrieval_batch_size', label: 'settings.retrievalBatchSize', help: 'settings.numberOfRetrievalItemsProcessedTogether', scope: 'settings.sessionPipeline', kind: 'number', min: 1, max: 128, step: 1, unit: 'settings.unit.items' },
      { key: 'retrieval_max_concurrency', label: 'settings.retrievalConcurrency', help: 'settings.maximumRetrievalTasksRunningAtThe', scope: 'settings.sessionPipeline', kind: 'number', min: 1, max: 64, step: 1, unit: 'settings.unit.tasks' },
      { key: 'clinical_assessment_batch_size', label: 'settings.clinicalAssessmentBatchSize', help: 'settings.numberOfClinicalAssessmentItemsProcessed', scope: 'settings.sessionPipeline', kind: 'number', min: 1, max: 128, step: 1, unit: 'settings.unit.items' },
      { key: 'clinical_assessment_max_concurrency', label: 'settings.clinicalAssessmentConcurrency', help: 'settings.maximumClinicalAssessmentTasksRunningAt', scope: 'settings.sessionPipeline', kind: 'number', min: 1, max: 64, step: 1, unit: 'settings.unit.tasks' },
      { key: 'min_best_score', label: 'settings.minimumLanguageScore', help: 'settings.minimumScoreRequiredBeforeALanguage', scope: 'settings.languageDetection', kind: 'number', min: 0, max: 100, step: 0.1, unit: 'settings.unit.score' },
      { key: 'high_confidence_min_score', label: 'settings.highConfidenceScore', help: 'settings.minimumScoreForAHighConfidence', scope: 'settings.languageDetection', kind: 'number', min: 0, max: 100, step: 0.1, unit: 'settings.unit.score' },
      { key: 'high_confidence_min_margin', label: 'settings.highConfidenceMargin', help: 'settings.minimumLeadOverTheSecondRanked', scope: 'settings.languageDetection', kind: 'number', min: 0, max: 100, step: 0.1, unit: 'settings.unit.score' },
      { key: 'moderate_confidence_min_score', label: 'settings.moderateConfidenceScore', help: 'settings.minimumScoreForAModerateConfidence', scope: 'settings.languageDetection', kind: 'number', min: 0, max: 100, step: 0.1, unit: 'settings.unit.score' },
      { key: 'moderate_confidence_min_margin', label: 'settings.moderateConfidenceMargin', help: 'settings.minimumLeadOverTheSecondRanked2', scope: 'settings.languageDetection', kind: 'number', min: 0, max: 100, step: 0.1, unit: 'settings.unit.score' },
    ],
  },
  integrations: {
    title: 'settings.integrations',
    description: 'settings.livertoxRxnavAndTerminologySources',
    fields: [
      { key: 'ncbi_contact_email', label: 'settings.ncbiDeveloperContactEmail', help: 'settings.optionalWhenSetToAReal', scope: 'settings.ncbiLivertox', kind: 'email' },
      { key: 'livertox_download_timeout', label: 'settings.livertoxDownloadTimeout', help: 'settings.maximumWaitForALivertoxDownload', scope: 'settings.source.livertox', kind: 'number', min: 1, max: 3600, step: 1, unit: 'settings.unit.seconds' },
      { key: 'livertox_archive', label: 'settings.livertoxArchiveName', help: 'settings.archiveFilenameUsedForTheLivertox', scope: 'settings.source.livertox', kind: 'text' },
      { key: 'livertox_yield_interval', label: 'settings.livertoxYieldInterval', help: 'settings.progressIntervalUsedWhileProcessingLivertox', scope: 'settings.source.livertox', kind: 'number', min: 1, max: 10000, step: 1, unit: 'settings.unit.records' },
      { key: 'livertox_skip_deterministic_ratio', label: 'settings.deterministicSkipRatio', help: 'settings.shareOfRecordsAllowedToSkip', scope: 'settings.source.livertox', kind: 'number', min: 0, max: 1, step: 0.01, unit: 'settings.unit.ratio' },
      { key: 'livertox_monograph_max_workers', label: 'settings.livertoxWorkerCount', help: 'settings.maximumWorkersUsedForMonographProcessing', scope: 'settings.source.livertox', kind: 'number', min: 1, max: 64, step: 1, unit: 'settings.unit.workers' },
      { key: 'rxnav_request_timeout', label: 'settings.rxnavRequestTimeout', help: 'settings.maximumWaitForAnIndividualRxnav', scope: 'settings.source.rxnav', kind: 'number', min: 1, max: 120, step: 1, unit: 'settings.unit.seconds' },
      { key: 'terminology_download_timeout', label: 'settings.terminologyDownloadTimeout', help: 'settings.maximumWaitForRxnormChemblAnd', scope: 'settings.terminologySources', kind: 'number', min: 10, max: 3600, step: 1, unit: 'settings.unit.seconds' },
      { key: 'drugcentral_enabled', label: 'settings.source.drugcentral', help: 'settings.internationalNamesAndIdentifiersCcBy', scope: 'settings.terminologySources', kind: 'boolean' },
      { key: 'drugcentral_host', label: 'settings.drugcentralHost', help: 'settings.readOnlyDrugcentralPostgresqlServerThe', scope: 'settings.terminologySources', kind: 'text' },
      { key: 'drugcentral_port', label: 'settings.drugcentralPort', help: 'settings.drugcentralPostgresqlPort', scope: 'settings.terminologySources', kind: 'number', min: 1, max: 65535, step: 1, unit: 'settings.unit.port' },
      { key: 'drugcentral_database', label: 'settings.drugcentralDatabase', help: 'settings.drugcentralDatabaseName', scope: 'settings.terminologySources', kind: 'text' },
      { key: 'drugcentral_user', label: 'settings.drugcentralUser', help: 'settings.readOnlyDrugcentralUser', scope: 'settings.terminologySources', kind: 'text' },
      { key: 'chembl_enabled', label: 'settings.source.chembl', help: 'settings.innBanJanAndTradeName', scope: 'settings.terminologySources', kind: 'boolean' },
      { key: 'chembl_max_phase', label: 'settings.chemblClinicalPhase', help: 'settings.importMoleculesWhoseHighestClinicalPhase', scope: 'settings.terminologySources', kind: 'number', min: 1, max: 4, step: 1, unit: 'settings.unit.phase' },
      { key: 'swissmedic_enabled', label: 'settings.source.swissmedic', help: 'settings.swissAuthorisedProductsAndLatinIngredient', scope: 'settings.terminologySources', kind: 'boolean' },
    ],
  },
  matching: {
    title: 'settings.drugMatching',
    description: 'settings.spellingCorrectionAndRxnavFallback',
    fields: [
      { key: 'fuzzy_min_query_length', label: 'settings.minimumSpellingCorrectionLength', help: 'settings.shorterInputsAreMatchedExactlyOnly', scope: 'settings.spellingCorrection', kind: 'number', min: 3, max: 32, step: 1, unit: 'settings.unit.characters' },
      { key: 'fuzzy_short_name_length', label: 'settings.shortNameThreshold', help: 'settings.inputsShorterThanThisUseThe', scope: 'settings.spellingCorrection', kind: 'number', min: 3, max: 64, step: 1, unit: 'settings.unit.characters' },
      { key: 'fuzzy_short_max_distance', label: 'settings.shortNameEditBound', help: 'settings.maximumEditsAcceptedForShortNames', scope: 'settings.spellingCorrection', kind: 'number', min: 0, max: 4, step: 1, unit: 'settings.unit.edits' },
      { key: 'fuzzy_long_max_distance', label: 'settings.longNameEditBound', help: 'settings.maximumEditsAcceptedForLongerNames', scope: 'settings.spellingCorrection', kind: 'number', min: 0, max: 4, step: 1, unit: 'settings.unit.edits' },
      { key: 'fuzzy_min_margin', label: 'settings.runnerUpMargin', help: 'settings.extraEditsTheNextClosestDrug', scope: 'settings.spellingCorrection', kind: 'number', min: 1, max: 4, step: 1, unit: 'settings.unit.edits' },
      { key: 'fuzzy_shortlist_size', label: 'settings.candidateShortlistSize', help: 'settings.aliasesScoredPerInputAfterThe', scope: 'settings.spellingCorrection', kind: 'number', min: 5, max: 500, step: 1, unit: 'settings.unit.aliases' },
      { key: 'resolution_cache_limit', label: 'settings.resolutionCacheSize', help: 'settings.resolvedNamesKeptInMemoryPer', scope: 'settings.resolver', kind: 'number', min: 1, max: 2000000, step: 1, unit: 'settings.unit.entries' },
      { key: 'external_fallback_enabled', label: 'settings.rxnavFallback', help: 'settings.askRxnavWhenTheLocalTerminology', scope: 'settings.rxnavFallback', kind: 'boolean' },
      { key: 'external_max_requests_per_name', label: 'settings.rxnavRequestsPerName', help: 'settings.requestBudgetForOneUnresolvedName', scope: 'settings.rxnavFallback', kind: 'number', min: 1, max: 10, step: 1, unit: 'settings.unit.requests' },
      { key: 'external_negative_cache_days', label: 'settings.negativeResultLifetime', help: 'settings.daysBeforeANameRxnavCould', scope: 'settings.rxnavFallback', kind: 'number', min: 1, max: 365, step: 1, unit: 'settings.unit.days' },
    ],
  },
  advanced: {
    title: 'settings.advanced',
    description: 'settings.timeoutsAndEvidenceLimits',
    fields: [
      { key: 'default_llm_timeout', label: 'settings.defaultLlmTimeout', help: 'settings.baseTimeoutUsedWhenAMore', scope: 'settings.llmRuntime', kind: 'number', min: 1, max: 86400, step: 1, unit: 'settings.unit.seconds' },
      { key: 'parser_llm_timeout', label: 'settings.parserLlmTimeout', help: 'settings.timeoutBudgetUsedByNewParser', scope: 'settings.llmRuntime', kind: 'number', min: 1, max: 86400, step: 1, unit: 'settings.unit.seconds' },
      { key: 'disease_llm_timeout', label: 'settings.diseaseLlmTimeout', help: 'settings.timeoutBudgetUsedByNewDisease', scope: 'settings.llmRuntime', kind: 'number', min: 1, max: 86400, step: 1, unit: 'settings.unit.seconds' },
      { key: 'clinical_llm_timeout', label: 'settings.clinicalLlmTimeout', help: 'settings.timeoutBudgetUsedByNewClinical', scope: 'settings.llmRuntime', kind: 'number', min: 1, max: 86400, step: 1, unit: 'settings.unit.seconds' },
      { key: 'livertox_llm_timeout', label: 'settings.livertoxLlmTimeout', help: 'settings.timeoutBudgetUsedByNewLivertox', scope: 'settings.llmRuntime', kind: 'number', min: 1, max: 86400, step: 1, unit: 'settings.unit.seconds' },
      { key: 'minimum_llm_timeout', label: 'settings.minimumLlmTimeout', help: 'settings.lowerBoundAppliedWhenRuntimeTimeout', scope: 'settings.llmRuntime', kind: 'number', min: 1, max: 3600, step: 1, unit: 'settings.unit.seconds' },
      { key: 'cloud_llm_timeout_cap', label: 'settings.cloudLlmTimeoutCap', help: 'settings.upperTimeoutBudgetAppliedToNew', scope: 'settings.llmRuntime', kind: 'number', min: 1, max: 86400, step: 1, unit: 'settings.unit.seconds' },
      { key: 'local_llm_timeout_cap', label: 'settings.localLlmTimeoutCap', help: 'settings.upperTimeoutBudgetAppliedToNew2', scope: 'settings.llmRuntime', kind: 'number', min: 1, max: 86400, step: 1, unit: 'settings.unit.seconds' },
      { key: 'ollama_server_start_timeout', label: 'settings.ollamaStartupTimeout', help: 'settings.maximumWaitForANewlyStarted', scope: 'settings.ollamaRuntime', kind: 'number', min: 1, max: 3600, step: 1, unit: 'settings.unit.seconds' },
      { key: 'max_excerpt_length', label: 'settings.maximumEvidenceExcerptLength', help: 'settings.maximumExcerptSizeUsedByRuntime', scope: 'settings.evidence', kind: 'number', min: 500, max: 100000, step: 100, unit: 'settings.unit.characters' },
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
      if (typeof value !== 'number' || !Number.isFinite(value)) return t('settings.mustBeANumber', { field: t(field.label) });
      if ((field.min !== undefined && value < field.min) || (field.max !== undefined && value > field.max)) {
        return t('settings.isOutsideItsAllowedRange', { field: t(field.label) });
      }
    } else if (field.kind === 'email' && !isValidContactEmail(value)) {
      return t('settings.mustBeAValidEmailAddress', { field: t(field.label) });
    } else if (field.kind === 'text' && (typeof value !== 'string' || !value.trim())) {
      return t('settings.cannotBeEmpty', { field: t(field.label) });
    }
  }

  if (category === 'data' && values.data.drug_name_max_length < values.data.drug_name_min_length) {
    return t('settings.maximumDrugNameLengthCannotBe');
  }
  if (category === 'data' && values.data.high_confidence_min_score < values.data.moderate_confidence_min_score) {
    return t('settings.highConfidenceScoreCannotBeSmaller');
  }
  if (category === 'data' && values.data.high_confidence_min_margin < values.data.moderate_confidence_min_margin) {
    return t('settings.highConfidenceMarginCannotBeSmaller');
  }
  if (category === 'advanced' && values.advanced.cloud_llm_timeout_cap < values.advanced.minimum_llm_timeout) {
    return t('settings.cloudLlmTimeoutCapCannotBe');
  }
  if (category === 'advanced' && values.advanced.local_llm_timeout_cap < values.advanced.minimum_llm_timeout) {
    return t('settings.localLlmTimeoutCapCannotBe');
  }
  return '';
}

const SETTINGS_AUTOSAVE_DELAY_MS = 400;

@Component({
  selector: 'app-operational-settings-page',
  standalone: true,
  imports: [FormsModule, StatusMessageComponent, TranslatePipe],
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
    if (this.validationMessage()) return t('settings.changesNeedAttentionBeforeTheyCan');
    return this.isSaving() ? t('settings.savingChanges') : t('settings.changesSaveAutomatically');
  });
  readonly updatedAtLabel = computed(() => {
    const updatedAt = this.settingsState.data()?.updated_at;
    return updatedAt ? formatAppDateTime(updatedAt, updatedAt) : t('settings.notAvailable');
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
        this.statusMessage.set(t('settings.settingsSavedAndAppliedToNew'));
      }
    } catch (error) {
      const message = formatUnknownError(error, t('settings.unableToSaveSettings'));
      // A save started when leaving the page or switching section has no status line left to show it.
      if (this.leaving || this.section() !== category) {
        this.notifications.notify(t('settings.settingsWereNotSaved', { message }), 'error');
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
      this.statusMessage.set(t('settings.sectionResetToApplicationDefaults'));
    } catch (error) {
      this.statusMessage.set(formatUnknownError(error, t('settings.unableToResetSettings')));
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
      this.statusMessage.set(formatUnknownError(error, t('settings.unableToLoadSettings')));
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
