// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { CommonModule } from '@angular/common';
import { Component, Input, OnChanges, OnDestroy, OnInit, SimpleChanges, computed, inject, signal } from '@angular/core';
import { Router, RouterLink } from '@angular/router';

import { ModalShellComponent } from '../../../components/modal-shell/modal-shell.component';
import { ClinicalSessionDetail, InspectionSessionTimelinePreview } from '../../../core/models/inspection-types';
import { cancelInspectionSessionTimelineJob, deleteInspectionSessionTimeline, fetchInspectionSessionTimelineJobStatus, fetchInspectionSessionTimelineList, startInspectionSessionTimelineJob } from '../../../core/services/session-timeline-api';
import { JobPollingService } from '../../../core/services/job-polling.service';
import { AgentsStateService, mayReflectAgentChange } from '../../../core/state/agents-state.service';
import { formatUnknownError } from '../../../core/utils';

@Component({
  selector: 'app-clinical-session-timeline-workspace',
  standalone: true,
  imports: [CommonModule, ModalShellComponent, RouterLink],
  templateUrl: './clinical-session-timeline-workspace.component.html',
  styleUrl: './clinical-session-timeline-workspace.component.scss',
})
export class ClinicalSessionTimelineWorkspaceComponent implements OnInit, OnChanges, OnDestroy {
  private readonly router = inject(Router);
  private readonly jobPolling = inject(JobPollingService);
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
  private generationPollToken = 0;
  private timelineLoadGeneration = 0;

  readonly selectedConfigurationLabel = computed(() => this.modelName() || 'No Timeline model configured');
  readonly canGenerate = computed(() => Boolean(this.modelName()) && !this.generationRunning() && !this.agentLoading() && !this.agentError());
  readonly sortedTimelinePreviews = computed(() => [...this.timelinePreviews()].sort((a, b) => Date.parse(b.generated_at) - Date.parse(a.generated_at)));

  ngOnInit(): void { this.resetAndLoad(); }
  ngOnChanges(changes: SimpleChanges): void { if (changes['session'] && !changes['session'].firstChange) this.resetAndLoad(); }
  ngOnDestroy(): void { this.stopTimelinePolling(); }

  private resetAndLoad(): void {
    const loadGeneration = ++this.timelineLoadGeneration;
    const sessionId = this.session?.session_id;
    this.stopTimelinePolling();
    this.timelinePreviews.set([]); this.timelineListError.set(null); this.generationError.set(null); this.generationStatus.set(null);
    this.generationJobId.set(null); this.generationProgress.set(0); this.generationProgressMessage.set(null); this.generationRunning.set(false); this.generationCancellationState.set('idle');
    void this.loadDefaultAgent();
    void this.loadTimelineHistory(sessionId, loadGeneration);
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
      if (isCurrentGeneration()) {
        this.attachToTimelineJob(response.job_id, response.poll_interval, sessionId, loadGeneration);
      }
    } catch (error) {
      if (isCurrentGeneration()) {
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
      try {
        const job = await fetchInspectionSessionTimelineJobStatus(sessionId, jobId);
        if (!isCurrentJob()) return;
        if (this.applyTerminalTimelineJobStatus(job, sessionId, jobId, loadGeneration)) return;
      } catch {
        // Keep the original cancellation error; the polling loop remains active.
      }
      if (!isCurrentJob()) return;
      this.generationCancellationState.set('idle');
      this.generationStatus.set('Generating timeline…');
      this.generationError.set(formatUnknownError(error, 'Unable to stop timeline generation.'));
    }
  }

  private attachToTimelineJob(
    jobId: string,
    pollIntervalSeconds: number,
    sessionId: number,
    loadGeneration: number,
  ): void {
    this.stopTimelinePolling(); this.generationJobId.set(jobId); this.generationRunning.set(true); this.generationCancellationState.set('idle');
    this.generationStatus.set('Generating timeline…');
    void this.pollTimelineJob(jobId, pollIntervalSeconds, sessionId, loadGeneration);
  }
  private stopTimelinePolling(): void { this.generationPollToken += 1; }
  private async pollTimelineJob(
    jobId: string,
    pollIntervalSeconds: number,
    sessionId: number,
    loadGeneration: number,
  ): Promise<void> {
    const token = ++this.generationPollToken;
    const isCurrentGeneration = (): boolean => (
      token === this.generationPollToken
      && this.generationJobId() === jobId
      && loadGeneration === this.timelineLoadGeneration
      && this.session?.session_id === sessionId
    );
    const delayMs = Math.max(500, Math.round((Number.isFinite(pollIntervalSeconds) ? pollIntervalSeconds : 1) * 1000));
    let consecutiveErrors = 0;
    await this.jobPolling.run({
      intervalMs: delayMs,
      isCancelled: () => !isCurrentGeneration(),
      pollStep: async () => {
        try {
          const job = await fetchInspectionSessionTimelineJobStatus(sessionId, jobId);
          if (!isCurrentGeneration()) return false;
          consecutiveErrors = 0; this.generationProgress.set(Math.max(0, Math.min(100, Number(job.progress) || 0)));
          const message = job.result?.progress_message;
          if (typeof message === 'string' && message) this.generationProgressMessage.set(message);
          if (this.applyTerminalTimelineJobStatus(job, sessionId, jobId, loadGeneration)) return false;
        } catch (error) {
          if (!isCurrentGeneration()) return false;
          consecutiveErrors += 1;
          if (consecutiveErrors >= 5) { this.generationRunning.set(false); this.generationStatus.set(null); this.generationCancellationState.set('idle'); this.generationError.set(formatUnknownError(error, 'Unable to load timeline generation status.')); this.generationJobId.set(null); return false; }
        }
        return true;
      },
    });
  }

  private applyTerminalTimelineJobStatus(
    job: Awaited<ReturnType<typeof fetchInspectionSessionTimelineJobStatus>>,
    sessionId: number,
    jobId: string,
    loadGeneration: number,
  ): boolean {
    if (
      this.generationJobId() !== jobId
      || loadGeneration !== this.timelineLoadGeneration
      || this.session?.session_id !== sessionId
    ) return true;
    if (job.status === 'completed') {
      this.generationProgress.set(100);
      this.generationRunning.set(false);
      this.generationStatus.set(job.result?.generation_status === 'fallback'
        ? 'Timeline saved with fallback chronology. Check event timing against the source.'
        : 'Timeline generated and saved.');
      this.generationError.set(null);
      this.generationCancellationState.set('idle');
      this.generationJobId.set(null);
      void this.loadTimelineHistory(sessionId, loadGeneration);
      return true;
    }
    if (job.status === 'cancelled') {
      this.generationRunning.set(false);
      this.generationStatus.set('Timeline generation cancelled.');
      this.generationError.set(null);
      this.generationCancellationState.set('idle');
      this.generationJobId.set(null);
      return true;
    }
    if (job.status === 'failed') {
      this.generationRunning.set(false);
      this.generationStatus.set(null);
      this.generationError.set(job.error || 'Timeline generation did not complete.');
      this.generationCancellationState.set('idle');
      this.generationJobId.set(null);
      return true;
    }
    return false;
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
