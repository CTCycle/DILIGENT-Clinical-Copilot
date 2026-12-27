// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { Injectable, computed, inject, signal } from '@angular/core';

import {
  INSPECTION_UPDATE_ALL_TARGETS,
  InspectionStructuredSourceJobState,
  InspectionUpdateAllStartRequestMap,
  InspectionUpdateAllState,
  InspectionUpdateAllTarget,
  InspectionUpdateAllTargetState,
  InspectionUpdateStartRequest,
  InspectionUpdateTarget,
} from '../models/inspection-types';
import { JobStartResponse } from '../models/types';
import {
  startInspectionDiliRankUpdateJob,
  startInspectionLiverToxUpdateJob,
  startInspectionRagUpdateJob,
  startInspectionRxNavUpdateJob,
  startInspectionStructuredSourcesUpdateJob,
  startInspectionTerminologyUpdateJob,
} from '../services/inspection-jobs-api';
import { JobMonitorService, isActiveJob } from '../services/job-monitor.service';
import { JobSummary, TrackedJobStatus } from '../services/jobs-api';
import { NotificationService } from '../services/notification.service';
import { t } from '../i18n/i18n';

export type InspectionUpdateTargetState = {
  jobId: string | null;
  status: TrackedJobStatus | null;
  running: boolean;
  progress: number;
  message: string;
  error: string | null;
};

export type InspectionUpdateTargetStateMap = Record<InspectionUpdateTarget, InspectionUpdateTargetState>;

export const INSPECTION_UPDATE_JOB_TYPES: Record<InspectionUpdateTarget, string> = {
  rxnav: 'rxnav_update',
  livertox: 'livertox_update',
  terminology: 'terminology_update',
  dilirank: 'dilirank_update',
  rag: 'rag_update',
};
export const STRUCTURED_SOURCES_JOB_TYPE = 'structured_sources_update';

const TARGETS = Object.keys(INSPECTION_UPDATE_JOB_TYPES) as InspectionUpdateTarget[];

function idleState(): InspectionUpdateTargetState {
  return { jobId: null, status: null, running: false, progress: 0, message: '', error: null };
}

function waitingState(): InspectionUpdateAllTargetState {
  return { started: false, jobId: null, status: null, progress: 0, message: t('core.waitingToStart'), error: null };
}

function skippedState(jobId: string | null): InspectionUpdateAllTargetState {
  return {
    started: true,
    skipped: true,
    jobId,
    status: 'completed',
    progress: 0,
    message: t('core.excludedFromThisRun'),
    error: null,
  };
}

function allTargets(
  build: (target: InspectionUpdateAllTarget) => InspectionUpdateAllTargetState,
): InspectionUpdateAllState['targets'] {
  return Object.fromEntries(
    INSPECTION_UPDATE_ALL_TARGETS.map((target) => [target, build(target)]),
  ) as InspectionUpdateAllState['targets'];
}

function clampProgress(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.min(100, Math.max(0, value));
}

function jobMessage(job: JobSummary): string {
  if (job.status === 'cancelled') return t('core.updateCancelled');
  if (job.status === 'interrupted') return t('core.theUpdateWasInterruptedBeforeIt');
  if (job.stop_requested && isActiveJob(job)) return t('core.cancellationRequestedTheUpdateStopsAt');
  const warning = job.result?.['warning'];
  if (job.status === 'completed' && typeof warning === 'string' && warning) return warning;
  if (job.message) return job.message;
  if (job.error) return job.error;
  if (job.status === 'completed') return t('core.updateCompleted');
  if (job.status === 'failed') return t('core.updateFailed');
  return t('core.updateRunning');
}

function sourceOf(
  job: JobSummary,
  target: InspectionUpdateAllTarget,
): InspectionStructuredSourceJobState | undefined {
  const sources = job.result?.['sources'] as
    | Partial<Record<InspectionUpdateAllTarget, InspectionStructuredSourceJobState>>
    | undefined;
  return sources?.[target];
}

/** The state of a job that updates exactly one source. */
function ownState(job: JobSummary): InspectionUpdateTargetState {
  return {
    jobId: job.job_id,
    status: job.status,
    running: isActiveJob(job),
    progress: job.status === 'completed' ? 100 : clampProgress(job.progress ?? 0),
    message: jobMessage(job),
    error: job.error,
  };
}

/** One source's share of the combined structured-sources job. */
function combinedState(job: JobSummary, target: InspectionUpdateAllTarget): InspectionUpdateTargetState {
  const source = sourceOf(job, target);
  let status = (source?.status ?? (isActiveJob(job) ? 'pending' : job.status)) as TrackedJobStatus;
  // A source can only still be waiting or running while its job is.
  const abandoned = !isActiveJob(job) && (status === 'pending' || status === 'running');
  if (abandoned) status = job.status;
  const running = status === 'pending' || status === 'running';
  return {
    jobId: job.job_id,
    status,
    running,
    progress: status === 'completed'
      ? 100
      : clampProgress(source?.progress ?? (status === 'pending' ? 0 : job.progress ?? 0)),
    message: (!abandoned && source?.message) || jobMessage(job),
    error: source && !abandoned ? source.error : job.error,
  };
}

/**
 * Knowledge-source updates as the pages see them: derived from the application
 * job store, plus the requests that are still on their way to the backend. It
 * holds no page state, so it is the same before and after navigation.
 */
@Injectable({ providedIn: 'root' })
export class InspectionUpdateJobTrackerService {
  private readonly jobs = inject(JobMonitorService);
  private readonly notifications = inject(NotificationService);

  private readonly starting = signal<ReadonlySet<InspectionUpdateTarget>>(new Set());
  private readonly startErrors = signal<Partial<Record<InspectionUpdateTarget, string>>>({});
  private readonly startingAll = signal<{ includeTerminology: boolean } | null>(null);
  /** Job started without terminology, until its first snapshot says so itself. */
  private readonly jobWithoutTerminology = signal<string | null>(null);

  readonly targetState = computed<InspectionUpdateTargetStateMap>(() =>
    Object.fromEntries(
      TARGETS.map((target) => [target, this.describeTarget(target)]),
    ) as InspectionUpdateTargetStateMap,
  );

  readonly updateAllState = computed<InspectionUpdateAllState>(() => this.describeAll());

  async start(request: InspectionUpdateStartRequest): Promise<void> {
    const { target } = request;
    if (this.targetState()[target].running) return;
    this.setStarting(target, true);
    this.setStartError(target, null);
    try {
      this.jobs.track(await this.startRequest(request));
    } catch (error) {
      // A refused start usually means the update already runs: show that one.
      await this.jobs.refresh();
      this.setStarting(target, false);
      if (this.targetState()[target].running) return;
      const message = error instanceof Error ? error.message : t('core.failedToStartUpdateJob');
      this.setStartError(target, message);
      this.notifications.notify(message, 'error');
      throw error;
    } finally {
      this.setStarting(target, false);
    }
  }

  async startAll(requests: InspectionUpdateAllStartRequestMap, includeTerminology = true): Promise<void> {
    if (this.startingAll()) return;
    if (this.structuredRunning()) throw new Error(t('core.aStructuredSourceUpdateIsAlready'));
    this.startingAll.set({ includeTerminology });
    INSPECTION_UPDATE_ALL_TARGETS.forEach((target) => this.setStartError(target, null));
    try {
      const started = await startInspectionStructuredSourcesUpdateJob({
        rxnav: requests.rxnav.payload,
        livertox: requests.livertox.payload,
        terminology: requests.terminology.payload,
        dilirank: requests.dilirank.payload,
        ...(includeTerminology ? {} : { include_terminology: false }),
      });
      this.jobWithoutTerminology.set(includeTerminology ? null : started.job_id);
      this.jobs.track(started);
    } catch (error) {
      await this.jobs.refresh();
      this.startingAll.set(null);
      if (this.structuredRunning()) return;
      this.notifications.notify(
        error instanceof Error ? error.message : t('core.failedToStartTheSourceUpdates'),
        'error',
      );
      throw error;
    } finally {
      this.startingAll.set(null);
    }
  }

  async cancel(target: InspectionUpdateTarget): Promise<void> {
    const { jobId, running } = this.targetState()[target];
    const job = running ? this.jobs.jobs().find((item) => item.job_id === jobId) : undefined;
    if (job) await this.jobs.cancel(job);
  }

  async cancelAll(): Promise<void> {
    const job = this.jobs.find(STRUCTURED_SOURCES_JOB_TYPE);
    if (job && isActiveJob(job)) await this.jobs.cancel(job);
  }

  private structuredRunning(): boolean {
    return INSPECTION_UPDATE_ALL_TARGETS.some((target) => {
      const { running, jobId } = this.targetState()[target];
      return running && jobId !== null;
    });
  }

  private isSkipped(job: JobSummary, target: InspectionUpdateAllTarget): boolean {
    const source = sourceOf(job, target);
    if (source) return source.status === 'skipped';
    return target === 'terminology' && job.job_id === this.jobWithoutTerminology();
  }

  /** The active job for a source, else whichever finished job started last. */
  private describeTarget(target: InspectionUpdateTarget): InspectionUpdateTargetState {
    const own = this.jobs.find(INSPECTION_UPDATE_JOB_TYPES[target]);
    let combined = target === 'rag' ? null : this.jobs.find(STRUCTURED_SOURCES_JOB_TYPE);
    if (combined && target !== 'rag' && this.isSkipped(combined, target)) combined = null;

    const startingThis = this.starting().has(target)
      || (target !== 'rag' && this.startingAll() !== null
        && (target !== 'terminology' || this.startingAll()!.includeTerminology));
    const active = [own, combined].find((job) => job && isActiveJob(job));
    if (startingThis && !active) {
      return { ...idleState(), status: 'pending', running: true, message: t('core.startingUpdateJob') };
    }

    const useCombined = !!combined && (
      !own || (!isActiveJob(own) && (isActiveJob(combined) || combined.started_at > own.started_at))
    );
    const state = useCombined && target !== 'rag'
      ? combinedState(combined!, target)
      : own ? ownState(own) : idleState();
    const startError = this.startErrors()[target];
    return startError && !state.running
      ? { ...state, status: 'failed', message: startError, error: startError }
      : state;
  }

  private describeAll(): InspectionUpdateAllState {
    const job = this.jobs.find(STRUCTURED_SOURCES_JOB_TYPE);
    const starting = this.startingAll();
    if (starting && !(job && isActiveJob(job))) {
      return {
        phase: 'starting',
        progress: 0,
        message: t('core.startingSourceUpdates'),
        cancelRequested: false,
        targets: allTargets((target) =>
          target === 'terminology' && !starting.includeTerminology ? skippedState(null) : waitingState(),
        ),
      };
    }
    if (!job) {
      return { phase: 'idle', progress: 0, message: '', cancelRequested: false, targets: allTargets(waitingState) };
    }

    const targets = allTargets((target) => {
      if (this.isSkipped(job, target)) return skippedState(job.job_id);
      const { jobId, status, progress, message, error } = combinedState(job, target);
      return { started: true, jobId, status, progress, message, error };
    });

    const included = INSPECTION_UPDATE_ALL_TARGETS
      .map((target) => targets[target])
      .filter((target) => !target.skipped);
    const completed = included.filter((target) => target.status === 'completed').length;
    const progress = Math.round(
      included.reduce((total, target) => total + clampProgress(target.progress), 0) / included.length,
    );
    const count = t('core.ofSourceUpdatesCompleted', { completed, count: included.length });
    const cancelRequested = job.stop_requested || job.status === 'cancelled';

    if (isActiveJob(job)) {
      return {
        phase: 'running',
        progress,
        message: cancelRequested ? t('core.cancellationRequestedForTheSourceUpdates') : count,
        cancelRequested,
        targets,
      };
    }
    const failed = job.status === 'failed' || job.status === 'interrupted'
      || included.some((target) => target.status === 'failed' || !!target.error);
    if (failed) {
      const reason = job.status === 'interrupted' ? t('core.theRunWasInterrupted') : t('core.oneOrMoreSourcesFailed');
      return { phase: 'partial_failure', progress, message: `${count} ${reason}`, cancelRequested, targets };
    }
    if (job.status === 'cancelled' || included.some((target) => target.status === 'cancelled')) {
      return { phase: 'cancelled', progress, message: t('core.theOperationWasCancelled', { count }), cancelRequested, targets };
    }
    return { phase: 'completed', progress, message: t('core.allSourceUpdatesCompleted'), cancelRequested, targets };
  }

  private startRequest(request: InspectionUpdateStartRequest): Promise<JobStartResponse> {
    if (request.target === 'rxnav') return startInspectionRxNavUpdateJob(request.payload);
    if (request.target === 'livertox') return startInspectionLiverToxUpdateJob(request.payload);
    if (request.target === 'terminology') return startInspectionTerminologyUpdateJob(request.payload);
    if (request.target === 'dilirank') return startInspectionDiliRankUpdateJob(request.payload);
    return startInspectionRagUpdateJob(request.payload);
  }

  private setStarting(target: InspectionUpdateTarget, value: boolean): void {
    this.starting.update((current) => {
      const next = new Set(current);
      if (value) next.add(target);
      else next.delete(target);
      return next;
    });
  }

  private setStartError(target: InspectionUpdateTarget, message: string | null): void {
    this.startErrors.update((current) => ({ ...current, [target]: message ?? undefined }));
  }
}
