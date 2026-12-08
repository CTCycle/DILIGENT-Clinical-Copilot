// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { DestroyRef, Injectable, computed, inject, signal } from '@angular/core';
import { NavigationEnd, Router } from '@angular/router';
import { Subject, filter } from 'rxjs';

import { JobStartResponse } from '../models/types';
import { isActiveSessionStatus } from '../utils/session-status';
import { cancelClinicalSession, fetchClinicalSessionStatus } from './clinical-session-lifecycle-api';
import { isNotFoundError } from './http-api';
import { JobSummary, TrackedJobStatus, cancelJob, fetchJob, fetchJobs } from './jobs-api';
import { cancelSessionRevisionJob } from './session-revision-api';
import { cancelInspectionSessionTimelineJob } from './session-timeline-api';

const ACTIVE_POLL_MS = 1000;
const IDLE_POLL_MS = 10000;
const MAX_BACKOFF_MS = 30000;
const MAX_INTERRUPTED = 20;
/** Identifiers only, so a refresh across a backend restart is still reported. */
export const TRACKED_JOBS_STORAGE_KEY = 'diligent.jobs.active';
const INTERRUPTED_MESSAGE = 'Interrupted: the application stopped before this job finished.';

export interface JobMatch {
  jobId?: string | null;
  sessionId?: number | null;
  resourceKey?: string | null;
}

export type StartedJob = Pick<JobStartResponse, 'job_id' | 'job_type' | 'status'> & {
  message?: string;
};

export function isActiveJob(job: Pick<JobSummary, 'status'>): boolean {
  return job.status === 'pending' || job.status === 'running';
}

/** A queued analysis and its later worker share the session, not the job id. */
function trackingKey(job: JobSummary): string {
  return job.job_type === 'clinical' && job.session_id !== null
    ? `session:${job.session_id}`
    : job.job_id;
}

function emptyJob(): Omit<JobSummary, 'job_id' | 'job_type' | 'status' | 'started_at'> {
  return {
    session_id: null,
    resource_key: null,
    progress: null,
    phase: null,
    message: null,
    error: null,
    finished_at: null,
    stop_requested: false,
    cancellable: false,
    version: 0,
    result: null,
  };
}

/**
 * The single owner of background-job state. It polls GET /api/jobs (fast while
 * jobs run or the monitor is open, slowly otherwise, not while the tab is
 * hidden), so pages only read from it and never poll jobs themselves.
 */
@Injectable({ providedIn: 'root' })
export class JobMonitorService {
  private readonly listed = signal<JobSummary[]>([]);
  private readonly interrupted = signal<JobSummary[]>([]);
  readonly jobs = computed(() => [...this.listed(), ...this.interrupted()]);
  readonly unavailable = signal(false);
  /** True once the backend has been read, so "no job" is a real answer. */
  readonly loaded = signal(false);
  readonly activeJobs = computed(() => this.jobs().filter(isActiveJob));
  readonly recentJobs = computed(() => this.jobs().filter((job) => !isActiveJob(job)));

  private readonly settled = new Subject<JobSummary>();
  /** Emits once for every job seen active that then reached a final state. */
  readonly settled$ = this.settled.asObservable();

  private readonly router = inject(Router);
  private readonly watched = new Map<string, JobSummary>();
  private instanceId: string | null = null;
  private timer: ReturnType<typeof setTimeout> | null = null;
  private inFlight = false;
  private refreshQueued = false;
  private waiting: Array<() => void> = [];
  private failures = 0;
  private started = false;
  private panelOpen = false;

  constructor() {
    const destroyRef = inject(DestroyRef);
    const onVisibility = (): void => {
      if (!document.hidden) this.requestPoll();
    };
    const onOnline = (): void => {
      this.failures = 0;
      this.requestPoll();
    };
    document.addEventListener('visibilitychange', onVisibility);
    window.addEventListener('online', onOnline);
    const navigation = this.router.events
      .pipe(filter((event) => event instanceof NavigationEnd))
      .subscribe(() => this.requestPoll());
    destroyRef.onDestroy(() => {
      this.started = false;
      document.removeEventListener('visibilitychange', onVisibility);
      window.removeEventListener('online', onOnline);
      navigation.unsubscribe();
      this.stopTimer();
      this.releaseWaiting();
    });
  }

  start(): void {
    if (this.started) return;
    this.started = true;
    this.restore();
    this.requestPoll();
  }

  setPanelOpen(open: boolean): void {
    this.panelOpen = open;
    if (open) this.requestPoll();
  }

  /** The active job of these types matching the filter, else the newest one. */
  find(types: string | readonly string[], match: JobMatch = {}): JobSummary | null {
    const wanted = typeof types === 'string' ? [types] : types;
    let best: JobSummary | null = null;
    for (const job of this.jobs()) {
      if (!wanted.includes(job.job_type)) continue;
      if (match.jobId != null && job.job_id !== match.jobId) continue;
      if (match.sessionId != null && job.session_id !== match.sessionId) continue;
      if (match.resourceKey != null && job.resource_key !== match.resourceKey) continue;
      const better = !best
        || (isActiveJob(job) && !isActiveJob(best))
        || (isActiveJob(job) === isActiveJob(best) && job.started_at > best.started_at);
      if (better) best = job;
    }
    return best;
  }

  /** Registers a just-started job so every view sees it before the next poll. */
  track(job: StartedJob, subject: { sessionId?: number; resourceKey?: string } = {}): void {
    const summary: JobSummary = {
      ...emptyJob(),
      job_id: job.job_id,
      job_type: job.job_type,
      status: job.status,
      message: job.message ?? null,
      session_id: subject.sessionId ?? null,
      resource_key: subject.resourceKey ?? null,
      started_at: Date.now() / 1000,
    };
    const key = trackingKey(summary);
    this.watched.set(key, summary);
    this.listed.update((jobs) => [summary, ...jobs.filter((item) => trackingKey(item) !== key)]);
    this.persist();
    this.requestPoll();
  }

  async cancel(job: JobSummary): Promise<void> {
    if (job.job_type === 'clinical' && job.session_id !== null) {
      await cancelClinicalSession(job.session_id);
    } else if (job.job_type === 'session_timeline' && job.session_id !== null) {
      await cancelInspectionSessionTimelineJob(job.session_id, job.job_id);
    } else if (job.job_type === 'session_revision') {
      await cancelSessionRevisionJob(job.job_id);
    } else {
      await cancelJob(job.job_id);
    }
    await this.refresh();
  }

  /** Drops job state that belongs to a database that is being replaced. */
  forgetAll(): void {
    this.watched.clear();
    this.listed.set([]);
    this.interrupted.set([]);
    this.persist();
  }

  /** Resolves once the backend has been read again. */
  refresh(): Promise<void> {
    if (!this.started) return Promise.resolve();
    const read = new Promise<void>((resolve) => this.waiting.push(resolve));
    this.requestPoll();
    return read;
  }

  private requestPoll(): void {
    if (!this.started) return;
    if (this.inFlight) {
      this.refreshQueued = true;
      return;
    }
    this.stopTimer();
    void this.poll();
  }

  private async poll(): Promise<void> {
    this.inFlight = true;
    this.refreshQueued = false;
    try {
      const response = await fetchJobs();
      await this.apply(response.instance_id, response.jobs);
      this.loaded.set(true);
      this.unavailable.set(false);
      this.failures = 0;
    } catch {
      this.failures += 1;
      this.unavailable.set(true);
    } finally {
      this.inFlight = false;
      if (this.refreshQueued) {
        this.requestPoll();
      } else {
        this.releaseWaiting();
        this.scheduleNext();
      }
    }
  }

  private releaseWaiting(): void {
    this.waiting.splice(0).forEach((resolve) => resolve());
  }

  private async apply(instanceId: string, jobs: JobSummary[]): Promise<void> {
    const restarted = this.instanceId !== null && this.instanceId !== instanceId;
    this.instanceId = instanceId;
    const active = new Map<string, JobSummary>();
    const finished = new Map<string, JobSummary>();
    for (const job of jobs) {
      const target = isActiveJob(job) ? active : finished;
      if (!target.has(trackingKey(job))) target.set(trackingKey(job), job);
    }

    const settledNow: JobSummary[] = [];
    for (const [key, previous] of [...this.watched]) {
      if (active.has(key)) continue;
      const outcome = finished.get(key) ?? (await this.resolveMissing(previous, restarted));
      if (outcome === null) {
        this.watched.delete(key);
      } else if (isActiveJob(outcome)) {
        this.watched.set(key, outcome);
      } else {
        this.watched.delete(key);
        settledNow.push(outcome);
      }
    }
    for (const [key, job] of active) this.watched.set(key, job);

    // Jobs still tracked but not listed (just started, or unconfirmed) stay visible.
    const listedKeys = new Set(jobs.map(trackingKey));
    const unlisted = [...this.watched].filter(([key]) => !listedKeys.has(key)).map(([, job]) => job);
    const lost = settledNow.filter((job) => job.status === 'interrupted' || !listedKeys.has(trackingKey(job)));
    this.listed.set([...unlisted, ...jobs]);
    // A job the backend lists again was not interrupted after all.
    this.interrupted.update((items) =>
      [...lost, ...items.filter((item) => !listedKeys.has(trackingKey(item)))].slice(0, MAX_INTERRUPTED),
    );
    this.persist();
    for (const job of settledNow) this.settled.next(job);
  }

  /** What became of a tracked job that is no longer listed. Null: nothing to report. */
  private async resolveMissing(previous: JobSummary, restarted: boolean): Promise<JobSummary | null> {
    if (previous.job_type === 'clinical' && previous.session_id !== null) {
      // The persisted session, not the job record, is authoritative.
      try {
        const state = await fetchClinicalSessionStatus(previous.session_id);
        if (isActiveSessionStatus(state.status)) return previous;
        if (state.status === 'draft') return null;
        return {
          ...previous,
          status: state.status as TrackedJobStatus,
          error: state.error?.message ?? null,
          finished_at: Date.now() / 1000,
          cancellable: false,
        };
      } catch (error) {
        return isNotFoundError(error) ? null : previous;
      }
    }
    if (!restarted) {
      try {
        return await fetchJob(previous.job_id);
      } catch (error) {
        if (!isNotFoundError(error)) return previous;
      }
    }
    return {
      ...previous,
      status: 'interrupted',
      error: INTERRUPTED_MESSAGE,
      finished_at: Date.now() / 1000,
      stop_requested: false,
      cancellable: false,
    };
  }

  private persist(): void {
    const jobs = [...this.watched.values()].map(
      ({ job_id, job_type, session_id, resource_key, status, started_at }) =>
        ({ job_id, job_type, session_id, resource_key, status, started_at }),
    );
    try {
      sessionStorage.setItem(
        TRACKED_JOBS_STORAGE_KEY,
        JSON.stringify({ instanceId: this.instanceId, jobs }),
      );
    } catch {
      // Storage can be unavailable; only refresh-across-restart reporting is lost.
    }
  }

  private restore(): void {
    try {
      const raw = sessionStorage.getItem(TRACKED_JOBS_STORAGE_KEY);
      if (!raw) return;
      const saved = JSON.parse(raw) as { instanceId: string | null; jobs: JobSummary[] };
      this.instanceId = saved.instanceId;
      for (const item of saved.jobs) {
        const job = { ...emptyJob(), ...item };
        this.watched.set(trackingKey(job), job);
      }
    } catch {
      // A corrupt entry only means there is nothing to restore.
    }
  }

  private scheduleNext(): void {
    this.stopTimer();
    if (!this.started || document.hidden) return;
    const base = this.activeJobs().length > 0 || this.panelOpen ? ACTIVE_POLL_MS : IDLE_POLL_MS;
    const delay = this.failures > 0
      ? Math.min(MAX_BACKOFF_MS, base * 2 ** this.failures)
      : base;
    this.timer = setTimeout(() => this.requestPoll(), delay);
  }

  private stopTimer(): void {
    if (this.timer !== null) {
      clearTimeout(this.timer);
      this.timer = null;
    }
  }
}
