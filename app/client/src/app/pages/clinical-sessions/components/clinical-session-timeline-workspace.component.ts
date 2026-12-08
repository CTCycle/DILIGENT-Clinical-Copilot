// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { CommonModule } from '@angular/common';
import { Component, DestroyRef, Input, OnChanges, OnInit, SimpleChanges, computed, effect, inject, signal, untracked } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { Router, RouterLink } from '@angular/router';

import { ModalShellComponent } from '../../../components/modal-shell/modal-shell.component';
import { ClinicalSessionDetail, InspectionSessionTimelinePreview } from '../../../core/models/inspection-types';
import { cancelInspectionSessionTimelineJob, deleteInspectionSessionTimeline, fetchInspectionSessionTimelineList, startInspectionSessionTimelineJob } from '../../../core/services/session-timeline-api';
import { JobMonitorService, isActiveJob } from '../../../core/services/job-monitor.service';
import { JobSummary } from '../../../core/services/jobs-api';
import { AgentsStateService, mayReflectAgentChange } from '../../../core/state/agents-state.service';
import { formatUnknownError } from '../../../core/utils';

@Component({
  selector: 'app-clinical-session-timeline-workspace',
  standalone: true,
  imports: [CommonModule, ModalShellComponent, RouterLink],
  templateUrl: './clinical-session-timeline-workspace.component.html',
  styleUrl: './clinical-session-timeline-workspace.component.scss',
})
export class ClinicalSessionTimelineWorkspaceComponent implements OnInit, OnChanges {
  private readonly router = inject(Router);
  private readonly jobs = inject(JobMonitorService);
  private readonly destroyRef = inject(DestroyRef);
  protected readonly agents = inject(AgentsStateService);
  @Input({ required: true }) session!: ClinicalSessionDetail;

  readonly timelinePreviews = signal<InspectionSessionTimelinePreview[]>([]);
  readonly timelineListLoading = signal(false);
  readonly timelineListError = signal<string | null>(null);
  readonly agentLoading = computed(() => this.agents.status() === 'loading');
  readonly agentError = computed(() => {
    const error = this.agents.error();
    return error ? formatUnknownError(error, 'Unable to load agents.') : null;
  });
  readonly timelineAgentId = signal<string | null>(null);
  readonly selectableAgents = computed(() => this.agents.selectableFor('timeline'));
  readonly agent = computed(() => {
    const selected = this.timelineAgentId();
    return (
      this.selectableAgents().find((item) => item.id === selected)
      ?? this.agents.preferredFor('timeline')
    );
  });
  readonly agentNotice = computed(() => this.agents.fallbackNotice('timeline', this.timelineAgentId()));
  readonly modelName = computed(() => {
    const ref = this.agent()?.revision.configuration.timeline.model;
    return ref?.model ? `${ref.provider} / ${ref.model}` : '';
  });
  readonly generationRunning = signal(false);
  readonly generationStatus = signal<string | null>(null);
  readonly generationError = signal<string | null>(null);
  readonly generationJobId = signal<string | null>(null);
  readonly generationProgress = signal(0);
  readonly generationProgressMessage = signal<string | null>(null);
  readonly generationCancellationState = signal<'idle' | 'requesting' | 'requested'>('idle');
  readonly timelinePendingDeletion = signal<InspectionSessionTimelinePreview | null>(null);
  readonly deletingTimelineId = signal<number | null>(null);
  readonly deleteError = signal<string | null>(null);
  private timelineLoadGeneration = 0;
  private readonly sessionId = signal<number | null>(null);
  /** The running timeline of the open session, as the shared job store sees it. */
  private readonly activeJob = computed(() => {
    const sessionId = this.sessionId();
    const job = sessionId === null ? null : this.jobs.find('session_timeline', { sessionId });
    return job && isActiveJob(job) ? job : null;
  });

  constructor() {
    effect(() => {
      const job = this.activeJob();
      if (job) untracked(() => this.showRunning(job));
    });
    this.jobs.settled$.pipe(takeUntilDestroyed(this.destroyRef)).subscribe((job) => {
      if (job.job_type === 'session_timeline' && job.session_id === this.session?.session_id) {
        this.showSettled(job);
      }
    });
  }

  readonly selectedConfigurationLabel = computed(() => this.modelName() || 'No Timeline model configured');
  readonly canGenerate = computed(() => Boolean(this.modelName()) && !this.generationRunning() && !this.agentLoading() && !this.agentError());
  readonly sortedTimelinePreviews = computed(() => [...this.timelinePreviews()].sort((a, b) => Date.parse(b.generated_at) - Date.parse(a.generated_at)));

  ngOnInit(): void { this.resetAndLoad(); }
  ngOnChanges(changes: SimpleChanges): void { if (changes['session'] && !changes['session'].firstChange) this.resetAndLoad(); }

  private resetAndLoad(): void {
    const loadGeneration = ++this.timelineLoadGeneration;
    const sessionId = this.session?.session_id;
    this.sessionId.set(sessionId ?? null);
    this.timelinePreviews.set([]); this.timelineListError.set(null); this.generationError.set(null); this.generationStatus.set(null);
    this.generationJobId.set(null); this.generationProgress.set(0); this.generationProgressMessage.set(null); this.generationRunning.set(false); this.generationCancellationState.set('idle');
    void this.loadDefaultAgent();
    void this.loadTimelineHistory(sessionId, loadGeneration);
    const running = this.activeJob();
    if (running) this.showRunning(running);
  }

  async loadDefaultAgent(): Promise<void> {
    try {
      await this.agents.load();
    } catch {
      // The shared agents resource exposes the visible error state.
    }
  }

  async loadTimelineHistory(
    sessionId = this.session?.session_id,
    loadGeneration = this.timelineLoadGeneration,
  ): Promise<void> {
    const isCurrentLoad = (): boolean => (
      loadGeneration === this.timelineLoadGeneration
      && this.session?.session_id === sessionId
    );
    if (!sessionId || !isCurrentLoad()) return;
    this.timelineListLoading.set(true); this.timelineListError.set(null);
    try {
      const payload = await fetchInspectionSessionTimelineList(sessionId);
      if (isCurrentLoad()) this.timelinePreviews.set(payload.items);
    } catch (error) {
      if (isCurrentLoad()) {
        this.timelineListError.set(formatUnknownError(error, 'Unable to load timeline history.'));
      }
    } finally {
      if (isCurrentLoad()) this.timelineListLoading.set(false);
    }
  }

  async generateTimeline(): Promise<void> {
    if (!this.canGenerate()) return;
    const sessionId = this.session.session_id;
    const loadGeneration = this.timelineLoadGeneration;
    const isCurrentGeneration = (): boolean => (
      loadGeneration === this.timelineLoadGeneration
      && this.session?.session_id === sessionId
    );
    this.generationRunning.set(true); this.generationError.set(null); this.generationStatus.set('Starting timeline generation…'); this.generationProgress.set(0); this.generationProgressMessage.set('Preparing timeline generation');
    try {
      const agent = this.agent();
      const response = await startInspectionSessionTimelineJob(sessionId, {
        force_regenerate: true,
        agent_id: agent?.id,
        agent_revision: agent?.current_revision,
      });
      // The store keeps following the job even after the user moves to another session.
      this.jobs.track(response, { sessionId, resourceKey: `session_timeline:${sessionId}` });
      if (isCurrentGeneration()) {
        this.generationJobId.set(response.job_id); this.generationCancellationState.set('idle'); this.generationStatus.set('Generating timeline…');
      }
    } catch (error) {
      // A refused start usually means a timeline already runs for this session: show that one.
      await this.jobs.refresh();
      if (isCurrentGeneration() && !this.activeJob()) {
        this.generationRunning.set(false); this.generationStatus.set(null); this.generationCancellationState.set('idle'); this.generationError.set(formatUnknownError(error, 'Unable to start timeline generation.'));
      }
      // The agent may have changed or gone since it was loaded: refresh so a retry pins the current one.
      if (mayReflectAgentChange(error)) void this.agents.load({ force: true }).catch(() => undefined);
    }
  }

  async cancelTimelineGeneration(): Promise<void> {
    const jobId = this.generationJobId();
    const sessionId = this.session?.session_id;
    const loadGeneration = this.timelineLoadGeneration;
    if (!jobId || !sessionId || this.generationCancellationState() !== 'idle') return;

    const isCurrentJob = (): boolean => (
      loadGeneration === this.timelineLoadGeneration
      && this.session?.session_id === sessionId
      && this.generationJobId() === jobId
    );
    this.generationCancellationState.set('requesting');
    this.generationError.set(null);
    this.generationStatus.set('Requesting timeline cancellation…');
    try {
      const response = await cancelInspectionSessionTimelineJob(sessionId, jobId);
      if (!isCurrentJob()) return;
      if (!response.success) throw new Error(response.message || 'Cancellation was not accepted.');
      this.generationCancellationState.set('requested');
      this.generationStatus.set('Stopping timeline generation…');
    } catch (error) {
      if (!isCurrentJob()) return;
      this.generationCancellationState.set('idle');
      this.generationStatus.set('Generating timeline…');
      this.generationError.set(formatUnknownError(error, 'Unable to stop timeline generation.'));
      void this.jobs.refresh();
    }
  }

  /** Shows the progress of a timeline that is still running. */
  private showRunning(job: JobSummary): void {
    this.generationRunning.set(true);
    this.generationJobId.set(job.job_id);
    this.generationProgress.set(Math.max(0, Math.min(100, Number(job.progress) || 0)));
    const message = job.result?.['progress_message'] ?? job.message;
    if (typeof message === 'string' && message) this.generationProgressMessage.set(message);
    if (job.stop_requested) this.generationCancellationState.set('requested');
    this.generationStatus.set(job.stop_requested ? 'Stopping timeline generation…' : 'Generating timeline…');
  }

  /** Shows the outcome of a timeline that reached its final state. */
  private showSettled(job: JobSummary): void {
    this.generationRunning.set(false);
    this.generationCancellationState.set('idle');
    this.generationJobId.set(null);
    this.generationError.set(null);
    if (job.status === 'completed') {
      this.generationProgress.set(100);
      this.generationStatus.set(job.result?.['generation_status'] === 'fallback'
        ? 'Timeline saved with fallback chronology. Check event timing against the source.'
        : 'Timeline generated and saved.');
      void this.loadTimelineHistory(this.session.session_id, this.timelineLoadGeneration);
    } else if (job.status === 'cancelled') {
      this.generationStatus.set('Timeline generation cancelled.');
    } else {
      this.generationStatus.set(null);
      this.generationError.set(job.status === 'interrupted'
        ? 'Timeline generation was interrupted because the application stopped.'
        : job.error || 'Timeline generation did not complete.');
    }
  }

  openTimeline(preview: InspectionSessionTimelinePreview): void { if (preview.timeline_id) void this.router.navigate(['/sessions', this.session.session_id, 'timetable', preview.timeline_id]); }
  requestTimelineDeletion(preview: InspectionSessionTimelinePreview): void { this.timelinePendingDeletion.set(preview); this.deleteError.set(null); }
  cancelTimelineDeletion(): void { if (this.deletingTimelineId() === null) { this.timelinePendingDeletion.set(null); this.deleteError.set(null); } }
  async confirmTimelineDeletion(): Promise<void> {
    const preview = this.timelinePendingDeletion(); if (!preview?.timeline_id) return;
    this.deletingTimelineId.set(preview.timeline_id); this.deleteError.set(null);
    try { await deleteInspectionSessionTimeline(this.session.session_id, preview.timeline_id); this.timelinePreviews.update((items) => items.filter((item) => item.timeline_id !== preview.timeline_id)); this.timelinePendingDeletion.set(null); }
    catch (error) { this.deleteError.set(formatUnknownError(error, 'Unable to delete timeline.')); }
    finally { this.deletingTimelineId.set(null); }
  }

  timelineRangeLabel(preview: InspectionSessionTimelinePreview): string { return preview.start_date && preview.end_date ? `${preview.start_date} – ${preview.end_date}` : preview.start_date || preview.end_date || 'No dated events'; }
  timelineProviderLabel(preview: InspectionSessionTimelinePreview): string { return preview.source_kind === 'cloud' ? preview.model_provider || 'Cloud provider not recorded' : 'Local'; }
  timelineModelLabel(preview: InspectionSessionTimelinePreview): string { return preview.source_model || 'Model not recorded'; }
  timelineQualityLabel(preview: InspectionSessionTimelinePreview): string { return preview.generation_status === 'fallback' ? 'Fallback chronology' : 'LLM generated'; }

}
