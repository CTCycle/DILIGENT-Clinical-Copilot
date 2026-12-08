// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { Signal, computed, signal } from '@angular/core';

import {
  INSPECTION_UPDATE_ALL_TARGETS,
  InspectionUpdateAllConfigErrorMap,
  InspectionUpdateAllConfigLoadingMap,
  InspectionUpdateAllConfigMap,
  InspectionUpdateAllStartRequestMap,
  InspectionUpdateAllState,
  InspectionUpdateAllTarget,
  InspectionUpdateConfigResponse,
  InspectionUpdateOverridesByTarget,
  InspectionUpdateStartRequest,
  InspectionUpdateTarget,
} from '../models/inspection-types';
import { isRecord } from '../utils';
import {
  InspectionUpdateJobTrackerService,
  InspectionUpdateTargetState,
  InspectionUpdateTargetStateMap,
} from './inspection-update-job-tracker.service';

export type InspectionUpdateConfigLoaders = Record<
  InspectionUpdateTarget,
  () => Promise<InspectionUpdateConfigResponse>
>;

type TargetConfig = {
  config: Record<string, unknown> | null;
  configError: string | null;
  loading: boolean;
};

const EMPTY_CONFIG: TargetConfig = { config: null, configError: null, loading: false };

function errorText(error: unknown, fallback: string): string {
  return error instanceof Error && error.message ? error.message : fallback;
}

/**
 * The update dialogs of one page: which source is open and the options typed
 * for it. Job progress comes from the shared tracker and is never copied here.
 */
export class InspectionUpdateJobResource {
  private readonly configs = signal<Partial<Record<InspectionUpdateTarget, TargetConfig>>>({});
  private readonly cancelError = signal<string | null>(null);

  readonly activeTarget = signal<InspectionUpdateTarget | null>(null);
  readonly updateAllValidationError = signal<string | null>(null);
  readonly includeTerminology = signal(true);

  readonly targetState: Signal<InspectionUpdateTargetStateMap>;
  readonly updateAllState: Signal<InspectionUpdateAllState>;
  readonly updateAllRunning: Signal<boolean>;

  private readonly activeState: Signal<InspectionUpdateTargetState | null> = computed(() => {
    const target = this.activeTarget();
    return target ? this.tracker.targetState()[target] : null;
  });
  private readonly activeConfig = computed(() => this.configOf(this.activeTarget()));

  readonly updateConfig = computed(() => this.activeConfig().config);
  readonly updateLoading = computed(() => this.activeConfig().loading);
  readonly updateRunning = computed(() => this.activeState()?.running ?? false);
  readonly updateJobStatus = computed(() => this.activeState()?.status ?? null);
  readonly updateJobId = computed(() => this.activeState()?.jobId ?? null);
  readonly updateProgress = computed(() => this.activeState()?.progress ?? 0);
  readonly updateMessage = computed(() => this.activeState()?.message ?? '');
  readonly updateError = computed(
    () => this.cancelError() || this.activeState()?.error || this.activeConfig().configError,
  );

  readonly updateAllConfigs = computed(() => this.structured((entry) => entry.config) as InspectionUpdateAllConfigMap);
  readonly updateAllConfigLoading = computed(
    () => this.structured((entry) => entry.loading) as InspectionUpdateAllConfigLoadingMap,
  );
  readonly updateAllConfigErrors = computed(
    () => this.structured((entry) => entry.configError) as InspectionUpdateAllConfigErrorMap,
  );
  readonly selectedUpdateAllTargets = computed(() =>
    INSPECTION_UPDATE_ALL_TARGETS.filter((target) => target !== 'terminology' || this.includeTerminology()),
  );
  readonly updateAllCanStart = computed(() =>
    this.selectedUpdateAllTargets().every((target) => {
      const entry = this.configOf(target);
      return entry.config !== null && !entry.loading && !entry.configError;
    }) && !this.updateAllRunning() && !this.anyStructuredRunning(),
  );

  constructor(
    private readonly loaders: InspectionUpdateConfigLoaders,
    private readonly tracker: InspectionUpdateJobTrackerService,
    private readonly getRagDocumentsPath: () => string = () => '',
  ) {
    this.targetState = tracker.targetState;
    this.updateAllState = tracker.updateAllState;
    this.updateAllRunning = computed(() => {
      const { phase } = tracker.updateAllState();
      return phase === 'starting' || phase === 'running';
    });
  }

  async open(target: InspectionUpdateTarget): Promise<void> {
    this.cancelError.set(null);
    this.activeTarget.set(target);
    await this.loadConfig(target, { emptyOnFailure: true });
  }

  async openAll(): Promise<void> {
    this.updateAllValidationError.set(null);
    await Promise.all(
      INSPECTION_UPDATE_ALL_TARGETS.map((target) =>
        this.loadConfig(target, {
          force: this.configOf(target).configError !== null,
          emptyOnFailure: false,
        }),
      ),
    );
  }

  close(): void {
    this.activeTarget.set(null);
  }

  closeAll(): void {
    this.updateAllValidationError.set(null);
  }

  setConfigValue(key: string, value: unknown): void {
    const target = this.activeTarget();
    if (target) this.setValue(target, key, value);
  }

  setConfigValueForTarget(target: InspectionUpdateAllTarget, key: string, value: unknown): void {
    this.setValue(target, key, value);
    this.updateAllValidationError.set(null);
  }

  setIncludeTerminology(value: boolean): void {
    this.includeTerminology.set(value);
    this.updateAllValidationError.set(null);
  }

  async start(): Promise<void> {
    const target = this.activeTarget();
    if (!target) return;
    this.cancelError.set(null);
    try {
      await this.tracker.start(this.buildStartRequest(target));
    } catch {
      // The tracker records and announces the failure.
    }
  }

  async cancel(): Promise<void> {
    const target = this.activeTarget();
    if (!target) return;
    this.cancelError.set(null);
    try {
      await this.tracker.cancel(target);
    } catch (error) {
      this.cancelError.set(errorText(error, 'Failed to cancel update job.'));
    }
  }

  async startAll(): Promise<void> {
    const validationError = this.validateUpdateAllConfiguration();
    this.updateAllValidationError.set(validationError);
    if (validationError) return;
    try {
      await this.tracker.startAll(this.buildUpdateAllStartRequests(), this.includeTerminology());
    } catch (error) {
      this.updateAllValidationError.set(errorText(error, 'Failed to start the source updates.'));
    }
  }

  async cancelAll(): Promise<void> {
    this.updateAllValidationError.set(null);
    try {
      await this.tracker.cancelAll();
    } catch (error) {
      this.updateAllValidationError.set(errorText(error, 'Failed to request source update cancellation.'));
    }
  }

  private anyStructuredRunning(): boolean {
    const states = this.tracker.targetState();
    return INSPECTION_UPDATE_ALL_TARGETS.some((target) => states[target].running);
  }

  private validateUpdateAllConfiguration(): string | null {
    const selected = this.selectedUpdateAllTargets();
    if (selected.some((target) => this.configOf(target).loading)) {
      return 'Wait for all source configurations to finish loading.';
    }
    if (selected.some((target) => this.configOf(target).configError)) {
      return 'Resolve the source configuration errors before starting the combined update.';
    }
    if (selected.some((target) => this.configOf(target).config === null)) {
      return 'Load configuration for all three sources before starting the combined update.';
    }
    if (this.anyStructuredRunning()) {
      return 'An update is already running for one of the selected sources.';
    }
    return null;
  }

  private async loadConfig(
    target: InspectionUpdateTarget,
    options: { force?: boolean; emptyOnFailure: boolean },
  ): Promise<void> {
    if (!options.force && this.configOf(target).config !== null) return;
    this.patchConfig(target, { loading: true, configError: null });
    try {
      const payload = await this.loaders[target]();
      const defaults = { ...(payload.defaults ?? undefined) };
      const summary = isRecord(payload.summary) ? { ...payload.summary } : {};
      this.patchConfig(target, { config: payload.read_only ? summary : defaults, loading: false });
    } catch (error) {
      this.patchConfig(target, {
        config: options.emptyOnFailure ? {} : null,
        configError: errorText(error, 'Failed to load update configuration.'),
        loading: false,
      });
    }
  }

  private setValue(target: InspectionUpdateTarget, key: string, value: unknown): void {
    this.patchConfig(target, {
      config: { ...(this.configOf(target).config ?? {}), [key]: value },
      configError: null,
    });
  }

  private configOf(target: InspectionUpdateTarget | null): TargetConfig {
    return (target && this.configs()[target]) || EMPTY_CONFIG;
  }

  private patchConfig(target: InspectionUpdateTarget, patch: Partial<TargetConfig>): void {
    this.configs.update((all) => ({ ...all, [target]: { ...(all[target] ?? EMPTY_CONFIG), ...patch } }));
  }

  private structured<T>(pick: (entry: TargetConfig) => T): Record<InspectionUpdateAllTarget, T> {
    return Object.fromEntries(
      INSPECTION_UPDATE_ALL_TARGETS.map((target) => [target, pick(this.configOf(target))]),
    ) as Record<InspectionUpdateAllTarget, T>;
  }

  private buildStartPayload<TTarget extends InspectionUpdateTarget>(
    target: TTarget,
  ): InspectionUpdateOverridesByTarget[TTarget] {
    if (target === 'rag') {
      const requestedPath = this.getRagDocumentsPath().trim();
      return { documents_path: requestedPath || undefined } as InspectionUpdateOverridesByTarget[TTarget];
    }
    return { ...(this.configOf(target).config ?? {}) } as InspectionUpdateOverridesByTarget[TTarget];
  }

  private buildStartRequest(target: InspectionUpdateTarget): InspectionUpdateStartRequest {
    return { target, payload: this.buildStartPayload(target) } as InspectionUpdateStartRequest;
  }

  private buildUpdateAllStartRequests(): InspectionUpdateAllStartRequestMap {
    return Object.fromEntries(
      INSPECTION_UPDATE_ALL_TARGETS.map((target) => [target, this.buildStartRequest(target)]),
    ) as InspectionUpdateAllStartRequestMap;
  }
}
