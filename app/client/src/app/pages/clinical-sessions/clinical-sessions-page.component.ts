// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { CommonModule } from '@angular/common';
import { Component, DestroyRef, OnDestroy, OnInit, computed, effect, inject, signal, untracked } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { FormsModule } from '@angular/forms';
import { ActivatedRoute, ParamMap, Router, RouterLink } from '@angular/router';
import {
  LucideFileText,
  LucideFlaskConical,
  LucideHeartPulse,
  LucideImage,
  LucidePill,
  LucideTrash2,
} from '@lucide/angular';

import { ModalShellComponent } from '../../components/modal-shell/modal-shell.component';
import { HelpPopoverComponent } from '../../core/guidance/help-popover.component';

import {
  deleteInspectionSession,
  deleteSessionAttachment,
  fetchClinicalSessionDetail,
  fetchSessionAttachmentBlob,
  fetchSessionAttachments,
  manualEditClinicalSessionReport,
  updateClinicalSession,
  uploadSessionAttachment,
} from '../../core/services/clinical-sessions-api';
import { ApiHttpError } from '../../core/services/http-api';
import {
  cancelSessionRevisionJob,
  fetchRevisionArtifacts,
  fetchRevisionPipelineSteps,
  fetchSessionRevisionJobStatus,
  fetchSessionVersions,
  startSessionRevisionJob,
  updateRevisionClinicalReview,
} from '../../core/services/session-revision-api';
import {
  ClinicalSessionAttachment,
  ClinicalSessionDetail,
  InspectionSessionItem,
  InspectionSessionStatus,
} from '../../core/models/inspection-types';
import {
  RevisionArtifact,
  RevisionJobResult,
  RevisionPipelineStep,
  SessionVersionSummary,
} from '../../core/models/revision-types';
import { MarkdownRendererService } from '../../core/services/markdown-renderer.service';
import { JobMonitorService, isActiveJob } from '../../core/services/job-monitor.service';
import { UnsavedChangesService } from '../../core/services/unsaved-changes.service';
import { JobSummary } from '../../core/services/jobs-api';
import { AgentsStateService, mayReflectAgentChange } from '../../core/state/agents-state.service';
import { downloadBlob, formatUnknownError, isRecord, parsePositiveId } from '../../core/utils';
import {
  DEFAULT_CLINICAL_SESSION_METADATA_TEXT,
  normalizeClinicalSessionMetadata,
} from './clinical-session-metadata';
import { ClinicalSessionEditorToolbarComponent } from './components/clinical-session-editor-toolbar.component';
import { ClinicalSessionRevisionAuditComponent } from './components/clinical-session-revision-audit.component';
import { ClinicalSessionTimelineWorkspaceComponent } from './components/clinical-session-timeline-workspace.component';
import { ClinicalSessionsFiltersComponent } from './components/clinical-sessions-filters.component';
import { ClinicalSessionsStore } from './clinical-sessions-store';
import { formatRevisionAgentProvenance, formatRevisionFailure } from './clinical-session-revision-display';
import { applyMarkdownCommand } from './markdown-editor';
import {
  ClinicalSessionSection,
  EditorCommandEvent,
  EditorCommandName,
  EditorViewMode,
} from './clinical-sessions.types';
import {
  buildPersistedDrugEvidence,
  DetectedDrugEvidence,
  diseaseTemporalLabel as previewDiseaseTemporalLabel,
  LabTimelineRow,
  previewDetectedDiseases as extractDetectedDiseases,
  previewHepatotoxicityPattern as extractHepatotoxicityPattern,
  previewLabTimeline as extractLabTimeline,
  previewReport as extractReport,
  terminologyResolvedLabel,
} from './clinical-session-preview';
import { TerminologyCandidate } from '../../core/models/inspection-types';
import { decideTerminologyAlias } from '../../core/services/terminology-api';
import {
  sessionStatusLabel,
  sessionStatusTone,
} from '../../core/utils/session-status';
import { terminologyStatusLabel, terminologyStatusTone } from '../../core/utils/terminology-status';
import { MessageKey, locale, t } from '../../core/i18n/i18n';
import { TranslatePipe } from '../../core/i18n/translate.pipe';

function selectPersistedRevision(
  versions: SessionVersionSummary[],
  sessionId: number,
): SessionVersionSummary | undefined {
  const sessionVersions = versions
    .filter((version) => version.session_id === sessionId)
    .sort((left, right) => right.version_number - left.version_number);
  const currentSessionVersionId = sessionVersions[0]?.version_id ?? null;
  const candidates = versions
    .filter((version) => version.revision_kind === 'llm_assisted_revision')
    .filter((version) => (
      version.session_id === sessionId
      || (currentSessionVersionId !== null
        && version.source_version_id === currentSessionVersionId)
    ))
    .sort((left, right) => (
      Date.parse(right.updated_at) - Date.parse(left.updated_at)
      || right.version_number - left.version_number
      || right.version_id - left.version_id
    ));
  return candidates[0];
}

const DISCARD_EDITS_PROMPT: MessageKey = 'sessions.discardUnsavedReportOrMetadataEdits';
const ACTIVE_REFRESH_MS = 3000;
const REVISION_STOPPING_LABEL: MessageKey = 'sessions.stoppingRevisionStartRevisionBecomesAvailable';
const SECTIONS: readonly ClinicalSessionSection[] = ['preview', 'editor', 'metadata', 'revision', 'timeline'];

function parseSection(value: string | null): ClinicalSessionSection | null {
  return SECTIONS.find((section) => section === value) ?? null;
}

@Component({
  selector: 'app-clinical-sessions-page',
  standalone: true,
  imports: [
    CommonModule,
    FormsModule,
    RouterLink,
    ModalShellComponent,
    HelpPopoverComponent,
    ClinicalSessionsFiltersComponent,
    ClinicalSessionEditorToolbarComponent,
    ClinicalSessionRevisionAuditComponent,
    ClinicalSessionTimelineWorkspaceComponent,
    LucideFileText,
    LucideFlaskConical,
    LucideHeartPulse,
    LucideImage,
    LucidePill,
    LucideTrash2,
    TranslatePipe,
  ],
  providers: [ClinicalSessionsStore],
  templateUrl: './clinical-sessions-page.component.html',
  styleUrl: './clinical-sessions-page.component.scss',
})
export class ClinicalSessionsPageComponent implements OnInit, OnDestroy {
  readonly locale = locale;
  private readonly route = inject(ActivatedRoute);
  private readonly router = inject(Router);
  private readonly markdownRenderer = inject(MarkdownRendererService);
  private readonly jobs = inject(JobMonitorService);
  private readonly destroyRef = inject(DestroyRef);
  private readonly unsaved = inject(UnsavedChangesService);
  protected readonly agentsState = inject(AgentsStateService);

  readonly store = inject(ClinicalSessionsStore);
  readonly sessions = this.store.visible;
  readonly statusLabel = sessionStatusLabel;
  readonly statusTone = sessionStatusTone;
  readonly selectedIsInFlight = computed(() => {
    const status = this.selected()?.status;
    return status === 'draft' || status === 'queued' || status === 'running';
  });
  readonly selected = signal<ClinicalSessionDetail | null>(null);
  readonly loading = this.store.loading;
  readonly detailLoading = signal(false);
  readonly listError = signal<string | null>(null);
  readonly detailError = signal<string | null>(null);
  readonly editorText = signal('');
  /** What the open session holds on the server; the editors are dirty when they differ from it. */
  private readonly editorBaseline = signal('');
  private readonly metadataBaseline = signal(DEFAULT_CLINICAL_SESSION_METADATA_TEXT);
  readonly hasUnsavedEdits = computed(() => (
    this.selected() !== null
    && (this.editorText() !== this.editorBaseline() || this.metadataText() !== this.metadataBaseline())
  ));
  readonly manualSaving = signal(false);
  readonly metadataSaving = signal(false);
  readonly reviewPending = signal(false);
  readonly editorViewMode = signal<EditorViewMode>('source');
  readonly editorFontSize = signal(16);
  readonly linkDialogOpen = signal(false);
  readonly linkUrl = signal('');
  readonly renderedEditorHtml = computed(() => this.markdownRenderer.render(this.editorText()).html);
  private editorUndoStack: string[] = [];
  private editorRedoStack: string[] = [];
  readonly manualEditEditedBy = signal('');
  readonly metadataText = signal(DEFAULT_CLINICAL_SESSION_METADATA_TEXT);
  readonly metadataSaveStatus = signal('');
  readonly attachments = signal<ClinicalSessionAttachment[]>([]);
  readonly imageAttachments = computed(() => this.attachments().filter((item) => item.kind === 'image'));
  readonly documentAttachments = computed(() => this.attachments().filter((item) => item.kind !== 'image'));
  readonly activeSection = signal<ClinicalSessionSection>('preview');
  readonly saveStatus = signal('');
  readonly staleEditDetected = signal(false);
  readonly deletingSessionId = signal<number | null>(null);
  readonly detectedDrugEvidence = signal<DetectedDrugEvidence[]>([]);
  readonly terminologyDecisionPending = signal(false);
  readonly terminologyStatusLabel = terminologyStatusLabel;
  readonly terminologyStatusTone = terminologyStatusTone;
  readonly terminologyResolvedLabel = terminologyResolvedLabel;
  readonly detectedDiseases = signal<string[]>([]);
  readonly labTimeline = signal<LabTimelineRow[]>([]);
  readonly hepatotoxicityPattern = signal<string>('N/A');
  readonly revisionInstruction = signal('');
  readonly revisionStatus = signal('');
  readonly revisionRunning = signal(false);
  readonly revisionStopping = signal(false);
  readonly revisionJobId = signal<string | null>(null);
  readonly revisionVersionId = signal<number | null>(null);
  readonly revisionVersionStatus = signal<SessionVersionSummary['version_status'] | null>(null);
  readonly revisionSteps = signal<RevisionPipelineStep[]>([]);
  readonly revisionArtifacts = signal<RevisionArtifact[]>([]);
  readonly revisionDraftReport = signal('');
  readonly revisionDraftReportHtml = computed(() => this.markdownRenderer.render(this.revisionDraftReport()).html);
  readonly revisionReviewAvailable = computed(() => (
    this.revisionVersionId() !== null
    && !this.revisionRunning()
    && this.revisionVersionStatus() === 'llm_qa_passed'
  ));
  readonly revisionAgentId = signal<string | null>(null);
  readonly revisionAgents = computed(() => this.agentsState.selectableFor('revision'));
  readonly revisionAgent = computed(() => {
    const selected = this.revisionAgentId();
    return (
      this.revisionAgents().find((item) => item.id === selected)
      ?? this.agentsState.preferredFor('revision')
    );
  });
  readonly revisionAgentNotice = computed(() => this.agentsState.fallbackNotice('revision', this.revisionAgentId()));
  readonly revisionAgentSummary = computed(() => {
    const config = this.revisionAgent()?.revision.configuration.revision;
    if (!config) return '';
    const { planning } = config.models;
    return `${planning.provider} / ${planning.model}`;
  });
  readonly revisionAgentLoading = computed(() => this.agentsState.status() === 'loading');
  readonly revisionAgentError = computed(() => {
    const error = this.agentsState.error();
    return error ? formatUnknownError(error, t('sessions.unableToLoadRevisionAgents')) : null;
  });
  readonly revisionRunAgent = signal<string | null>(null);
  readonly revisionAuditVisible = computed(() => (
    this.revisionRunning()
    || this.revisionVersionId() !== null
    || this.revisionSteps().length > 0
    || this.revisionArtifacts().length > 0
  ));
  private revisionLoadGeneration = 0;
  /** The running revision of the open session, as the shared job store sees it. */
  private readonly activeRevisionJob = computed(() => {
    const session = this.selected();
    const job = session ? this.jobs.find('session_revision', { sessionId: session.session_id }) : null;
    return job && isActiveJob(job) ? job : null;
  });
  private detailLoadGeneration = 0;
  private requestedSessionId: number | null = null;
  private deepLinkPending = false;
  private refreshTimer: ReturnType<typeof globalThis.setTimeout> | null = null;

  constructor() {
    this.unsaved.track(() => this.hasUnsavedEdits());
    effect(() => {
      const job = this.activeRevisionJob();
      if (job) untracked(() => this.showRunningRevision(job));
    });
    this.jobs.settled$
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe((job) => {
        const session = this.selected();
        if (job.job_type === 'session_revision' && session && job.session_id === session.session_id) {
          void this.finishRevision(session.session_id, this.revisionLoadGeneration, job);
        }
      });
  }

  /** Route guard hook: typed report or metadata edits need an explicit confirmation to leave. */
  canLeave(): boolean {
    return !this.hasUnsavedEdits() || globalThis.confirm(t(DISCARD_EDITS_PROMPT));
  }

  ngOnInit(): void {
    this.deepLinkPending = parsePositiveId(this.route.snapshot.queryParamMap.get('session')) !== null;
    this.route.queryParamMap
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe((params) => this.applyQueryParams(params));
    void this.loadSessions();
    void this.loadRevisionAgents();
  }

  ngOnDestroy(): void {
    this.clearRefreshTimer();
    this.store.destroy();
  }

  private applyQueryParams(params: ParamMap): void {
    const sessionId = parsePositiveId(params.get('session'));
    const tab = parseSection(params.get('tab'));
    if (sessionId !== null && sessionId !== this.requestedSessionId) {
      void this.openSession(sessionId, tab ?? 'preview', false);
    } else if (tab !== null && sessionId === this.requestedSessionId) {
      this.activeSection.set(tab);
    }
  }

  private syncQueryParams(replaceUrl = false): void {
    // A load that finishes after the user left must not navigate back here.
    if (this.destroyRef.destroyed) return;
    void this.router.navigate([], {
      relativeTo: this.route,
      queryParams: {
        session: this.requestedSessionId,
        tab: this.requestedSessionId === null ? null : this.activeSection(),
      },
      queryParamsHandling: 'merge',
      replaceUrl,
    });
  }

  private scheduleRefresh(): void {
    this.clearRefreshTimer();
    // A request that finishes after the page is gone must not restart the refresh.
    if (this.destroyRef.destroyed || !this.store.hasActiveSessions()) return;
    this.refreshTimer = globalThis.setTimeout(() => {
      this.refreshTimer = null;
      void this.syncActiveSessions();
    }, ACTIVE_REFRESH_MS);
  }

  private clearRefreshTimer(): void {
    if (this.refreshTimer !== null) {
      globalThis.clearTimeout(this.refreshTimer);
      this.refreshTimer = null;
    }
  }

  /** Full reload of the 90-day cache; filters and selection are left untouched. */
  async loadSessions(quiet = false): Promise<void> {
    this.clearRefreshTimer();
    this.listError.set(null);
    await this.store.loadRecent(quiet);
    if (this.store.loaded()) {
      this.reopenSelectedWhenStatusChanged(this.store.visible());
      await this.ensureSelectedSessionVisible();
      this.deepLinkPending = false;
    }
    this.scheduleRefresh();
  }

  private async syncActiveSessions(): Promise<void> {
    const changed = await this.store.syncChanges();
    this.reopenSelectedWhenStatusChanged(changed);
    this.scheduleRefresh();
  }

  async openSession(
    sessionId: number,
    section: ClinicalSessionSection = 'preview',
    updateUrl = true,
  ): Promise<void> {
    const sameSession = this.selected()?.session_id === sessionId;
    if (!sameSession && this.hasUnsavedEdits() && !globalThis.confirm(t(DISCARD_EDITS_PROMPT))) {
      // Back/forward may already show the other session in the URL: put the open one back.
      if (!updateUrl) this.syncQueryParams(true);
      return;
    }
    // A refresh of the open session (e.g. its status changed) must not replace what the user typed.
    const keepDrafts = sameSession && this.hasUnsavedEdits();
    this.requestedSessionId = sessionId;
    const detailLoadGeneration = ++this.detailLoadGeneration;
    const revisionLoadGeneration = ++this.revisionLoadGeneration;
    this.revisionInstruction.set('');
    this.revisionStatus.set('');
    this.revisionRunning.set(false);
    this.revisionStopping.set(false);
    this.revisionJobId.set(null);
    this.revisionVersionId.set(null);
    this.revisionVersionStatus.set(null);
    this.revisionSteps.set([]);
    this.revisionArtifacts.set([]);
    this.revisionDraftReport.set('');
    this.detailLoading.set(true);
    this.detailError.set(null);
    try {
      const detail = await fetchClinicalSessionDetail(sessionId);
      if (!this.isCurrentDetailLoad(detailLoadGeneration)) return;
      this.selected.set(detail);
      const metadataJson = JSON.stringify(normalizeClinicalSessionMetadata(detail.metadata || {}), null, 2);
      this.metadataBaseline.set(metadataJson);
      this.editorBaseline.set(this.previewOfficialReport(detail));
      if (!keepDrafts) {
        this.editorText.set(this.editorBaseline());
        this.editorUndoStack = [];
        this.editorRedoStack = [];
        this.editorViewMode.set('source');
        this.staleEditDetected.set(false);
        this.manualEditEditedBy.set(this.defaultReviewerLabel(detail));
        this.metadataText.set(metadataJson);
      }
      this.activeSection.set(section);
      this.detectedDiseases.set(this.previewDetectedDiseases(detail));
      this.labTimeline.set(this.previewLabTimeline(detail));
      this.hepatotoxicityPattern.set(this.previewHepatotoxicityPattern(detail));
      void this.loadAttachments(detail.session_id, detailLoadGeneration);
      this.detectedDrugEvidence.set(buildPersistedDrugEvidence(detail));
      void this.loadPersistedRevision(detail.session_id, revisionLoadGeneration);
      if (updateUrl) this.syncQueryParams();
    } catch (error) {
      if (this.isCurrentDetailLoad(detailLoadGeneration)) {
        this.detailError.set(formatUnknownError(error, t('sessions.failedToOpenSession')));
      }
    } finally {
      if (this.isCurrentDetailLoad(detailLoadGeneration)) this.detailLoading.set(false);
    }
  }

  async deleteSession(session: InspectionSessionItem, event: Event): Promise<void> {
    event.stopPropagation();
    if (this.deletingSessionId() !== null) return;
    const patientLabel = session.patient_name || t('sessions.session', { sessionId: session.session_id });
    if (!globalThis.confirm(t('sessions.deleteThisCannotBeUndone', { patientLabel }))) return;
    this.deletingSessionId.set(session.session_id);
    this.listError.set(null);
    try {
      await deleteInspectionSession(session.session_id);
      this.store.remove(session.session_id);
      if (this.selected()?.session_id === session.session_id) {
        this.clearSelectedSession();
        await this.ensureSelectedSessionVisible();
      }
    } catch (error) {
      this.listError.set(
        error instanceof ApiHttpError && error.statusCode === 409
          ? t('sessions.errorThisSessionCannotBeDeleted')
          : formatUnknownError(error, t('sessions.failedToDeleteClinicalSession')),
      );
    } finally {
      this.deletingSessionId.set(null);
    }
  }

  /** The open session stays open when filters hide it; only an empty selection picks the first row. */
  private async ensureSelectedSessionVisible(): Promise<void> {
    if (this.selected() || (this.deepLinkPending && this.requestedSessionId !== null)) return;
    const nextSession = this.sessions()[0];
    if (nextSession) {
      await this.openSession(nextSession.session_id);
      return;
    }
    this.clearSelectedSession();
    if (this.route.snapshot.queryParamMap.has('session')) this.syncQueryParams(true);
  }

  /** Lifecycle changes (e.g. running to completed) alter what the open session can show. */
  private reopenSelectedWhenStatusChanged(items: InspectionSessionItem[]): void {
    const selected = this.selected();
    const current = selected && items.find((item) => item.session_id === selected.session_id);
    if (selected && current && current.status !== selected.status) {
      void this.openSession(selected.session_id, this.activeSection(), false);
    }
  }

  private clearSelectedSession(): void {
    this.requestedSessionId = null;
    this.detailLoadGeneration += 1;
    this.revisionLoadGeneration += 1;
    this.selected.set(null);
    this.editorText.set('');
    this.editorBaseline.set('');
    this.metadataBaseline.set(DEFAULT_CLINICAL_SESSION_METADATA_TEXT);
    this.manualEditEditedBy.set('');
    this.metadataText.set(DEFAULT_CLINICAL_SESSION_METADATA_TEXT);
    this.attachments.set([]);
    this.detectedDrugEvidence.set([]);
    this.detectedDiseases.set([]);
    this.labTimeline.set([]);
    this.hepatotoxicityPattern.set('N/A');
    this.revisionInstruction.set('');
    this.revisionStatus.set('');
    this.revisionRunning.set(false);
    this.revisionStopping.set(false);
    this.revisionJobId.set(null);
    this.revisionVersionId.set(null);
    this.revisionVersionStatus.set(null);
    this.revisionSteps.set([]);
    this.revisionArtifacts.set([]);
    this.revisionDraftReport.set('');
    this.detailError.set(null);
  }

  updateEditorText(value: string): void {
    if (value === this.editorText()) return;
    this.editorUndoStack.push(this.editorText());
    this.editorRedoStack = [];
    this.editorText.set(value);
  }

  setEditorViewMode(mode: EditorViewMode): void {
    if (this.editorViewMode() === mode) return;
    this.editorViewMode.set(mode);
  }

  setEditorFontSize(delta: number): void {
    const next = Math.min(22, Math.max(12, this.editorFontSize() + delta));
    this.editorFontSize.set(next);
  }

  handleEditorCommand(event: EditorCommandEvent): void {
    this.runEditorCommand(event.command, event.value);
  }

  runEditorCommand(command: EditorCommandName, value?: string): void {
    if (command === 'undo') {
      const previous = this.editorUndoStack.pop();
      if (previous !== undefined) {
        this.editorRedoStack.push(this.editorText());
        this.editorText.set(previous);
      }
      return;
    }
    if (command === 'redo') {
      const next = this.editorRedoStack.pop();
      if (next !== undefined) {
        this.editorUndoStack.push(this.editorText());
        this.editorText.set(next);
      }
      return;
    }
    const element = document.querySelector<HTMLTextAreaElement>('.clinical-session-editor-source');
    if (!element) return;
    const edit = applyMarkdownCommand(this.editorText(), element.selectionStart, element.selectionEnd, command, value);
    if (edit.text === this.editorText()) return;
    this.editorUndoStack.push(this.editorText());
    this.editorRedoStack = [];
    this.editorText.set(edit.text);
    requestAnimationFrame(() => {
      element.focus();
      element.setSelectionRange(edit.selectionStart, edit.selectionEnd);
    });
  }

  onEditorKeydown(event: KeyboardEvent): void {
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 's') {
      event.preventDefault();
      void this.saveManualReportEdit();
      return;
    }
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'y') {
      event.preventDefault();
      this.runEditorCommand('redo');
      return;
    }
    if ((event.ctrlKey || event.metaKey) && event.shiftKey && event.key.toLowerCase() === 'z') {
      event.preventDefault();
      this.runEditorCommand('redo');
    }
  }

  insertLink(): void {
    this.linkUrl.set('https://');
    this.linkDialogOpen.set(true);
  }

  updateLinkUrl(value: string): void {
    this.linkUrl.set(value);
  }

  closeLinkDialog(): void {
    this.linkDialogOpen.set(false);
    this.linkUrl.set('');
  }

  confirmLink(): void {
    const url = this.linkUrl().trim();
    if (!url) return;
    this.runEditorCommand('createLink', url);
    this.closeLinkDialog();
  }

  private defaultReviewerLabel(detail: ClinicalSessionDetail): string {
    const reviewerValue = detail.metadata?.['reviewer'];
    const reviewer = typeof reviewerValue === 'string' ? reviewerValue.trim() : '';
    if (reviewer) return reviewer;
    const manualMetadata = isRecord(detail.metadata?.['manual_metadata'])
      ? detail.metadata['manual_metadata']
      : null;
    const manualReviewer = manualMetadata?.['reviewer'];
    return typeof manualReviewer === 'string' ? manualReviewer.trim() : '';
  }

  updateMetadataText(value: string): void {
    this.metadataText.set(value);
  }

  updateRevisionInstruction(value: string): void {
    this.revisionInstruction.set(value);
  }

  selectRevisionAgent(agentId: string): void {
    this.revisionAgentId.set(agentId || null);
  }

  async loadRevisionAgents(): Promise<void> {
    try {
      // Agents change in the Agents workspace; never launch from a stale cache.
      await this.agentsState.load({ force: true });
    } catch {
      // The shared agents resource exposes the visible error state.
    }
  }

  async startRevision(): Promise<void> {
    const detail = this.selected();
    if (!detail || this.revisionRunning()) return;
    const revisionLoadGeneration = ++this.revisionLoadGeneration;
    this.revisionVersionId.set(null);
    this.revisionVersionStatus.set(null);
    this.revisionSteps.set([]);
    this.revisionArtifacts.set([]);
    this.revisionDraftReport.set('');
    this.revisionRunning.set(true);
    const agent = this.revisionAgent();
    this.revisionRunAgent.set(agent ? t('sessions.revision', { value: this.agentsState.displayName(agent), revision: agent.current_revision }) : null);
    this.revisionStatus.set(t('sessions.startingRevisionAgent'));
    try {
      const started = await startSessionRevisionJob(detail.session_id, {
        revision_instruction: this.revisionInstruction().trim() || null,
        agent_id: agent?.id ?? null,
        // Pin the revision shown to the user; the server rejects a newer one.
        agent_revision: agent?.current_revision ?? null,
      });
      // The store keeps following the job even after the user moves to another session.
      this.jobs.track(started, { sessionId: detail.session_id, resourceKey: `revision:${detail.session_id}` });
      if (this.isCurrentRevisionLoad(revisionLoadGeneration, detail.session_id)) this.revisionJobId.set(started.job_id);
    } catch (error) {
      await this.jobs.refresh();
      if (this.isCurrentRevisionLoad(revisionLoadGeneration, detail.session_id) && !this.activeRevisionJob()) {
        this.revisionStatus.set(formatUnknownError(error, t('sessions.failedToStartRevisionAgent')));
        this.revisionRunning.set(false);
        this.revisionStopping.set(false);
      }
      // The agent may have changed or gone since it was loaded: refresh so a retry pins the current one.
      if (mayReflectAgentChange(error)) void this.loadRevisionAgents();
    }
  }

  async cancelRevision(): Promise<void> {
    const jobId = this.revisionJobId();
    const detail = this.selected();
    const revisionLoadGeneration = this.revisionLoadGeneration;
    if (!jobId || this.revisionStopping()) return;
    // Cancellation is cooperative: the running poll keeps the revision busy until the
    // worker reaches a terminal state and releases its slot for a new run.
    this.revisionStopping.set(true);
    this.revisionStatus.set(t(REVISION_STOPPING_LABEL));
    try {
      await cancelSessionRevisionJob(jobId);
      await this.jobs.refresh();
    } catch (error) {
      if (this.isCurrentRevisionLoad(revisionLoadGeneration, detail?.session_id)) {
        this.revisionStopping.set(false);
        this.revisionStatus.set(formatUnknownError(error, t('sessions.failedToCancelRevision')));
      }
    }
  }

  async recordRevisionReview(status: 'approved' | 'rejected'): Promise<void> {
    const detail = this.selected();
    const versionId = this.revisionVersionId();
    if (!detail || versionId === null || this.reviewPending()) return;
    const revisionLoadGeneration = this.revisionLoadGeneration;
    this.reviewPending.set(true);
    try {
      await updateRevisionClinicalReview(detail.session_id, versionId, {
        clinical_review_status: status === 'approved' ? 'approved_by_human' : 'rejected_by_human',
        reviewed_by: this.manualEditEditedBy().trim() || null,
        reviewer_note: this.revisionInstruction().trim() || null,
      });
      if (this.isCurrentRevisionLoad(revisionLoadGeneration, detail.session_id)) this.revisionStatus.set(t(status === 'approved' ? 'sessions.draftApprovedByHumanReviewer' : 'sessions.draftRejectedByHumanReviewer'));
    } catch (error) {
      if (this.isCurrentRevisionLoad(revisionLoadGeneration, detail.session_id)) {
        this.revisionStatus.set(formatUnknownError(error, t('sessions.failedToRecordClinicalReview')));
      }
    } finally {
      this.reviewPending.set(false);
    }
  }
  /** Shows the progress of a revision that is still running. */
  private showRunningRevision(job: JobSummary): void {
    const result = (job.result ?? {}) as RevisionJobResult;
    this.revisionRunning.set(true);
    this.revisionJobId.set(job.job_id);
    if (job.stop_requested) this.revisionStopping.set(true);
    this.revisionStatus.set(
      this.revisionStopping() ? t(REVISION_STOPPING_LABEL) : this.revisionJobStatusLabel(job.status, result),
    );
    if (typeof result.revision_version_id === 'number') this.revisionVersionId.set(result.revision_version_id);
    if (this.isRevisionVersionStatus(result.revision_status)) this.revisionVersionStatus.set(result.revision_status);
  }

  /** Shows the outcome of a revision that reached its final state, then loads what it produced. */
  private async finishRevision(
    sessionId: number,
    revisionLoadGeneration: number,
    job: Pick<JobSummary, 'status' | 'error' | 'result'>,
  ): Promise<void> {
    if (!this.isCurrentRevisionLoad(revisionLoadGeneration, sessionId)) return;
    const result = (job.result ?? {}) as RevisionJobResult;
    const interrupted = job.status === 'interrupted';
    const failed = job.status === 'failed' || interrupted;
    const error = interrupted ? t('sessions.theApplicationStoppedBeforeTheRevision') : job.error;
    this.revisionRunning.set(false);
    this.revisionStopping.set(false);
    this.revisionJobId.set(null);
    this.revisionStatus.set(failed
      ? formatRevisionFailure(this.revisionSteps(), error)
      : this.revisionJobStatusLabel(job.status, result));
    if (typeof result.revision_version_id === 'number') this.revisionVersionId.set(result.revision_version_id);
    if (this.isRevisionVersionStatus(result.revision_status)) this.revisionVersionStatus.set(result.revision_status);
    if (job.status === 'cancelled') this.revisionVersionStatus.set('cancelled');
    const pipelineRunId = typeof result.pipeline_run_id === 'string' ? result.pipeline_run_id : null;
    const versionId = this.revisionVersionId();
    try {
      if (pipelineRunId) {
        const steps = (await fetchRevisionPipelineSteps(pipelineRunId)).items;
        if (!this.isCurrentRevisionLoad(revisionLoadGeneration, sessionId)) return;
        this.revisionSteps.set(steps);
        if (failed) this.revisionStatus.set(formatRevisionFailure(steps, error));
      }
      if (versionId) {
        const artifacts = (await fetchRevisionArtifacts(sessionId, versionId)).items;
        if (!this.isCurrentRevisionLoad(revisionLoadGeneration, sessionId)) return;
        this.revisionArtifacts.set(artifacts);
        this.applyRevisionDraftArtifact(artifacts);
      }
    } catch (loadError) {
      if (!failed && this.isCurrentRevisionLoad(revisionLoadGeneration, sessionId)) {
        this.revisionStatus.set(formatUnknownError(loadError, t('sessions.unableToLoadTheRevisionResult')));
      }
    }
  }

  private revisionJobStatusLabel(
    jobStatus: string,
    result: RevisionJobResult | null | undefined,
  ): string {
    if (result?.revision_status === 'qa_failed') return t('sessions.revisionCompletedWithQaIssues');
    if (result?.revision_status === 'requires_human_review') return t('sessions.revisionRequiresHumanReview');
    if (jobStatus === 'cancelled') return t('sessions.revisionCancelled');
    if (jobStatus === 'pending') return t('sessions.revisionQueued');
    if (jobStatus === 'completed') return t('sessions.revisionCompleted');
    switch (result?.revision_phase) {
      case 'planning':
        return t('sessions.planningRevision');
      case 'tool_selection':
        return t('sessions.selectingRevisionEvidence');
      case 'editing':
        return t('sessions.generatingRevisionDraft');
      case 'quality_review':
        return result.repair_attempt
          ? t('sessions.reviewingRepairedDraftAttempt', { repairAttempt: result.repair_attempt })
          : t('sessions.reviewingRevisionDraft');
      case 'repairing':
        return t('sessions.repairingRevisionDraftAttempt', { repairAttempt: result.repair_attempt || 1 });
      case 'finalizing':
        return t('sessions.finalizingRevisionAudit');
      default:
        return t('sessions.revisionAgentIsWorking');
    }
  }

  private isSessionOpen(sessionId: number): boolean {
    return this.selected()?.session_id === sessionId;
  }

  private isCurrentDetailLoad(generation: number): boolean {
    return generation === this.detailLoadGeneration;
  }

  /** True while the revision state still belongs to the load that started the work. */
  private isCurrentRevisionLoad(generation: number, sessionId?: number): boolean {
    return (
      generation === this.revisionLoadGeneration
      && (sessionId === undefined || this.selected()?.session_id === sessionId)
    );
  }

  private async loadPersistedRevision(sessionId: number, revisionLoadGeneration: number): Promise<void> {
    try {
      const latest = selectPersistedRevision(
        (await fetchSessionVersions(sessionId)).items,
        sessionId,
      );
      if (!latest || !this.isCurrentRevisionLoad(revisionLoadGeneration, sessionId)) return;
      this.revisionVersionId.set(latest.version_id);
      this.revisionVersionStatus.set(latest.version_status);
      const configuration = latest.model_configuration || {};
      this.revisionRunAgent.set(formatRevisionAgentProvenance(configuration));
      const pipelineRunId = latest.pipeline_run_id;
      if (pipelineRunId) {
        const steps = (await fetchRevisionPipelineSteps(pipelineRunId)).items;
        if (!this.isCurrentRevisionLoad(revisionLoadGeneration, sessionId)) return;
        this.revisionSteps.set(steps);
      }
      const artifacts = (await fetchRevisionArtifacts(sessionId, latest.version_id)).items;
      if (!this.isCurrentRevisionLoad(revisionLoadGeneration, sessionId)) return;
      this.revisionArtifacts.set(artifacts);
      this.applyRevisionDraftArtifact(artifacts);
      const jobId = typeof configuration['job_id'] === 'string' ? configuration['job_id'] : null;
      if (jobId && ['draft_revision', 'pending_qa'].includes(latest.version_status)) {
        await this.jobs.refresh();
        if (!this.isCurrentRevisionLoad(revisionLoadGeneration, sessionId)) return;
        // A running job is shown by the job store; one that is gone is settled from its saved run.
        if (!this.activeRevisionJob()) {
          const saved = await fetchSessionRevisionJobStatus(jobId);
          await this.finishRevision(sessionId, revisionLoadGeneration, saved);
        }
        return;
      }
      if (!this.isCurrentRevisionLoad(revisionLoadGeneration, sessionId)) return;
      this.revisionStatus.set(
        this.revisionVersionStatusLabel(latest.version_status),
      );
    } catch (error) {
      if (this.isCurrentRevisionLoad(revisionLoadGeneration, sessionId)) {
        this.revisionRunning.set(false);
        this.revisionStopping.set(false);
        this.revisionStatus.set(formatUnknownError(error, t('sessions.unableToRestoreTheSavedRevision')));
      }
    }
  }

  private isRevisionVersionStatus(value: unknown): value is SessionVersionSummary['version_status'] {
    return [
      'current',
      'superseded',
      'draft_revision',
      'pending_qa',
      'cancelled',
      'qa_failed',
      'requires_human_review',
      'llm_qa_passed',
      'human_approved',
      'human_rejected',
    ].includes(value as SessionVersionSummary['version_status']);
  }

  private revisionVersionStatusLabel(status: SessionVersionSummary['version_status']): string {
    switch (status) {
      case 'cancelled':
        return t('sessions.revisionCancelled');
      case 'qa_failed':
        return t('sessions.revisionCompletedWithQaIssues');
      case 'requires_human_review':
        return t('sessions.revisionRequiresHumanReview');
      case 'llm_qa_passed':
        return t('sessions.revisionDraftLoadedFromPersistedSession');
      case 'human_approved':
        return t('sessions.draftApprovedByHumanReviewer');
      case 'human_rejected':
        return t('sessions.draftRejectedByHumanReviewer');
      default:
        return t('sessions.revisionDraftLoadedFromPersistedSession');
    }
  }

  private applyRevisionDraftArtifact(artifacts: RevisionArtifact[]): void {
    const artifact = artifacts.find((candidate) => candidate.artifact_key === 'revision_agent_draft_report_repair')
      || artifacts.find((candidate) => candidate.artifact_key === 'revision_agent_draft_report');
    const payload = artifact?.payload;
    const report = payload && typeof payload['revised_report_text'] === 'string'
      ? payload['revised_report_text']
      : '';
    if (report.trim()) this.revisionDraftReport.set(report);
  }

  sectionHelpTitle(): string {
    return {
      preview: t('sessions.previewHelp'),
      editor: t('sessions.textEditorHelp'),
      metadata: t('sessions.metadataHelp'),
      revision: t('sessions.revisionHelp'),
      timeline: t('sessions.timelineHelp'),
    }[this.activeSection()];
  }

  sectionHelpBody(): string {
    return {
      preview: t('sessions.readThePersistedReportAndIts'),
      editor: t('sessions.editTheSessionTextOrReport'),
      metadata: t('sessions.attachSourceImagesOrDocumentsThen'),
      revision: t('sessions.revisionCreatesAnAuditableDraftUsing'),
      timeline: t('sessions.timelineGenerationBuildsADatedChronology'),
    }[this.activeSection()];
  }

  setSection(section: ClinicalSessionSection): void {
    this.activeSection.set(section);
    this.syncQueryParams(true);
  }

  async saveManualReportEdit(): Promise<void> {
    const detail = this.selected();
    if (!detail || this.manualSaving()) return;
    const sessionId = detail.session_id;
    // The user may open another session while the request runs; only that one's view is updated.
    this.manualSaving.set(true);
    this.saveStatus.set(t('sessions.savingManualReportEdit'));
    const persistedEditorValue = this.editorText();
    try {
      const response = await manualEditClinicalSessionReport(detail.session_id, {
        report_text: persistedEditorValue,
        expected_version: detail.version,
        edited_fields: ['report_text'],
        edited_by: this.manualEditEditedBy().trim() || null,
      });
      this.store.patch(response.session.session_id, { version: response.session.version });
      if (!this.isSessionOpen(sessionId)) return;
      this.selected.set(response.session);
      // Text typed while saving stays in the editor and keeps it dirty.
      this.editorBaseline.set(persistedEditorValue);
      const revisionLoadGeneration = ++this.revisionLoadGeneration;
      this.revisionInstruction.set('');
      this.revisionStatus.set('');
      this.revisionRunning.set(false);
      this.revisionStopping.set(false);
      this.revisionJobId.set(null);
      this.revisionVersionId.set(null);
      this.revisionVersionStatus.set(null);
      this.revisionSteps.set([]);
      this.revisionArtifacts.set([]);
      this.revisionDraftReport.set('');
      void this.loadPersistedRevision(response.session.session_id, revisionLoadGeneration);
      this.staleEditDetected.set(false);
      this.saveStatus.set(t('sessions.manualReportEditSaved'));
    } catch (error) {
      if (!this.isSessionOpen(sessionId)) return;
      if (error instanceof ApiHttpError && error.statusCode === 409) {
        this.staleEditDetected.set(true);
        this.saveStatus.set(
          t('sessions.errorTheReportChangedSinceYou'),
        );
        return;
      }
      this.saveStatus.set(formatUnknownError(error, t('sessions.failedToSaveManualReportEdit')));
    } finally {
      this.manualSaving.set(false);
    }
  }

  /** Refetch the latest session without discarding the unsaved editor draft. */
  async reloadLatestSession(): Promise<void> {
    const detail = this.selected();
    if (!detail) return;
    try {
      const latest = await fetchClinicalSessionDetail(detail.session_id);
      if (this.selected()?.session_id !== detail.session_id) return;
      this.selected.set(latest);
      this.store.patch(latest.session_id, { version: latest.version });
      this.staleEditDetected.set(false);
      this.saveStatus.set(t('sessions.latestReportLoadedYourDraftWas'));
    } catch (error) {
      if (this.selected()?.session_id !== detail.session_id) return;
      this.saveStatus.set(formatUnknownError(error, t('sessions.failedToReloadTheLatestReport')));
    }
  }

  async saveMetadata(): Promise<void> {
    const detail = this.selected();
    if (!detail || this.metadataSaving()) return;
    let metadata: Record<string, unknown>;
    try {
      const parsed: unknown = JSON.parse(this.metadataText());
      if (!isRecord(parsed)) {
        this.metadataSaveStatus.set(t('sessions.errorMetadataMustBeAJson'));
        return;
      }
      metadata = parsed;
    } catch {
      this.metadataSaveStatus.set(t('sessions.errorMetadataMustBeValidJson'));
      return;
    }
    const sessionId = detail.session_id;
    const savedText = this.metadataText();
    this.metadataSaving.set(true);
    this.metadataSaveStatus.set(t('sessions.savingMetadata'));
    try {
      const updated = await updateClinicalSession(sessionId, { metadata });
      if (!this.isSessionOpen(sessionId)) return;
      this.selected.set(updated);
      this.metadataBaseline.set(savedText);
      this.metadataSaveStatus.set(t('sessions.metadataSaved'));
    } catch (error) {
      if (this.isSessionOpen(sessionId)) this.metadataSaveStatus.set(formatUnknownError(error, t('sessions.failedToSaveMetadata')));
    } finally {
      this.metadataSaving.set(false);
    }
  }

  inFlightPreviewNote(status: InspectionSessionStatus): string {
    return status === 'draft'
      ? t('sessions.thisSessionIsADraftEdit')
      : t('sessions.theAnalysisHasNotFinishedOpen');
  }

  previewReport(detail: ClinicalSessionDetail): string {
    return extractReport(detail);
  }

  previewOfficialReport(detail: ClinicalSessionDetail): string {
    return this.previewReport(detail);
  }

  previewReportHtml(detail: ClinicalSessionDetail): string {
    return this.markdownRenderer.render(this.previewOfficialReport(detail)).html;
  }

  previewDetectedDiseases(detail: ClinicalSessionDetail): string[] {
    return extractDetectedDiseases(detail);
  }

  previewLabTimeline(detail: ClinicalSessionDetail): LabTimelineRow[] {
    return extractLabTimeline(detail);
  }

  previewHepatotoxicityPattern(detail: ClinicalSessionDetail): string {
    return extractHepatotoxicityPattern(detail);
  }

  diseaseTemporalLabel(disease: string): string {
    return previewDiseaseTemporalLabel(disease);
  }

  async confirmDrugIdentity(drugName: string, candidate: TerminologyCandidate): Promise<void> {
    const confirmed = globalThis.confirm(
      t('sessions.confirmAsFutureAssessmentsWillUse', { drugName, candidate: candidate.name }),
    );
    if (!confirmed) return;
    const sessionId = this.selected()?.session_id;
    this.terminologyDecisionPending.set(true);
    try {
      await decideTerminologyAlias('confirm', drugName, candidate.drug_id);
      // The identity is saved for future assessments; the rows shown belong to the session that was open.
      if (this.selected()?.session_id !== sessionId) return;
      this.detailError.set(null);
      this.detectedDrugEvidence.update((rows) => rows.map((row) => (
        row.name === drugName && row.terminology
          ? {
            ...row,
            terminology: {
              ...row.terminology,
              status: 'verified',
              accepted: true,
              method: 'confirmed_local',
              drug_id: candidate.drug_id,
              preferred_name: candidate.name,
              ingredients: [{
                drug_id: candidate.drug_id,
                name: candidate.name,
                concept_type: candidate.concept_type,
                parent_drug_id: null,
                parent_name: null,
              }],
              candidates: [],
            },
          }
          : row
      )));
    } catch (error) {
      if (this.selected()?.session_id === sessionId) {
        this.detailError.set(error instanceof Error ? error.message : t('sessions.failedToConfirmTheDrugIdentity'));
      }
    } finally {
      this.terminologyDecisionPending.set(false);
    }
  }

  async downloadAttachment(item: ClinicalSessionAttachment): Promise<void> {
    try {
      const blob = await fetchSessionAttachmentBlob(item.session_id, item.attachment_id);
      downloadBlob(blob, item.file_name);
    } catch (error) {
      this.metadataSaveStatus.set(formatUnknownError(error, t('sessions.failedToDownloadAttachment')));
    }
  }

  private async loadAttachments(sessionId: number, generation: number): Promise<void> {
    try {
      const items = await fetchSessionAttachments(sessionId);
      if (generation === this.detailLoadGeneration) this.attachments.set(items);
    } catch (error) {
      if (generation === this.detailLoadGeneration) {
        this.metadataSaveStatus.set(formatUnknownError(error, t('sessions.failedToLoadAttachments')));
      }
    }
  }

  async onMetadataFilesSelected(event: Event): Promise<void> {
    const input = event.target as HTMLInputElement | null;
    const files = Array.from(input?.files || []);
    const detail = this.selected();
    if (input) input.value = '';
    if (!files.length || !detail) return;
    const generation = this.detailLoadGeneration;
    this.metadataSaveStatus.set(t('sessions.uploadingFileS', { count: files.length }));
    try {
      for (const file of files) {
        await uploadSessionAttachment(detail.session_id, file);
      }
      if (!this.isCurrentDetailLoad(generation)) return;
      await this.loadAttachments(detail.session_id, generation);
      if (this.isCurrentDetailLoad(generation)) this.metadataSaveStatus.set(t('sessions.attachmentsSaved'));
    } catch (error) {
      if (this.isCurrentDetailLoad(generation)) this.metadataSaveStatus.set(formatUnknownError(error, t('sessions.failedToUploadAttachment')));
    }
  }

  async removeAttachment(item: ClinicalSessionAttachment): Promise<void> {
    try {
      await deleteSessionAttachment(item.session_id, item.attachment_id);
      if (this.selected()?.session_id !== item.session_id) return;
      this.attachments.update((items) => items.filter((entry) => entry.attachment_id !== item.attachment_id));
    } catch (error) {
      if (this.selected()?.session_id === item.session_id) {
        this.metadataSaveStatus.set(formatUnknownError(error, t('sessions.failedToRemoveAttachment')));
      }
    }
  }
}


